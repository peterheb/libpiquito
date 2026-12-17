/* The thread pool (pool.h).
 *
 * Workers wait for items to claim: spinning for a while, because a
 * layer of the encoder is a dozen jobs back to back and a wakeup through
 * the condition variable costs tens of microseconds each time, then parked
 * on it, so that an idle pool between recordings costs nothing. The last
 * worker may also be lent one long call, which runs beside the jobs while
 * they run on the others (pk_pool_aside). Built without pthreads
 * (-DPK_NO_THREADS) the pool is the calling thread alone.
 */
#include "pool.h"

#include <stdlib.h>

#ifdef PK_NO_THREADS

struct pk_pool {
    int n;
    void (*aside)(void *);      /* pk_pool_aside's, for pk_pool_join to run */
    void *arg;
};

pk_pool *pk_pool_new(int threads) {
    (void)threads;
    pk_pool *p = calloc(1, sizeof *p);
    if (p)
        p->n = 1;
    return p;
}
void pk_pool_free(pk_pool *p) { free(p); }
int pk_pool_threads(const pk_pool *p) { return p->n; }
void pk_pool_run(pk_pool *p, pk_job_fn fn, void *arg, int items) {
    (void)p;
    for (int i = 0; i < items; i++)
        fn(arg, i, 0);
}
void pk_pool_set_active(pk_pool *p, int k) { (void)p; (void)k; }
int pk_pool_active(const pk_pool *p) { return p->n; }
void pk_pool_aside(pk_pool *p, void (*fn)(void *), void *arg) {
    p->aside = fn;
    p->arg = arg;
}
void pk_pool_join(pk_pool *p) {
    void (*fn)(void *) = p->aside;
    p->aside = NULL;
    if (fn)
        fn(p->arg);
}

struct pk_lock {
    int unused;
};
pk_lock *pk_lock_new(void) { return calloc(1, sizeof(pk_lock)); }
void pk_lock_take(pk_lock *l) { (void)l; }
void pk_lock_give(pk_lock *l) { (void)l; }
void pk_lock_wait(pk_lock *l) { (void)l; }
void pk_lock_wake(pk_lock *l) { (void)l; }
void pk_lock_free(pk_lock *l) { free(l); }

#else

#include "os.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>

/* Polls before parking, meant to outlast the gaps between a layer's
 * jobs. A poll includes the core's relax hint. The same count can last
 * microseconds on one core and hundreds on another (tests/spinbench,
 * backend/neon-dp/CLIMB.md, 2026-12-12). */
#define PK_SPIN 20000

static inline void relax(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

/* The caller waits for the last item. A slow worker can miss a
 * whole job. On an M5 Ultra this pool took Parakeet v2 on test.wav
 * from 158 to 119 ms (backend/neon-dp/CLIMB.md, 2026-12-12).
 * A worker can cross a job boundary between looking and claiming.
 * Its first claim has to check both the work left and the width
 * allowed to take it, in the same word. */
#define PK_WIDTH_BITS 16
#define PK_ITEM ((int64_t)1 << PK_WIDTH_BITS)

struct pk_pool {
    int n, started;               /* n stays fixed even if a thread fails to start */
    pthread_t *th;
    pthread_mutex_t mu;
    pthread_cond_t cv;             /* a job, for the active workers asleep */
    pthread_cond_t idle;           /* the inactive sleep here (pk_pool_set_active) */
    _Atomic int64_t left;         /* unclaimed items * PK_ITEM + width */
    _Atomic int busy;             /* unfinished items, including those still to claim */
    _Atomic int active;           /* threads a job runs on, the caller one of them */
    int quit;                     /* with mu held */
    int items;
    pk_job_fn fn;
    void *arg;
    /* pk_pool_aside's fn and arg, for the last thread; aside is 1 from the
     * call until fn has returned. A pool of one thread keeps them for
     * pk_pool_join to run. */
    void (*aside_fn)(void *);
    void *aside_arg;
    _Atomic int aside;
#ifdef PK_WIN_PAGES
    int share;                  /* the caller's width when lending within a lane */
#endif
};

typedef struct { pk_pool *p; int id; } pk_worker;

static int can_take(int64_t left, int id) {
    return left >= PK_ITEM && id < (left & (PK_ITEM - 1));
}

/* Touch fn, arg and items only after a successful claim. Even if two
 * jobs have the same width and count, the acquire reads the job we
 * actually joined. Until we give back our completed items the caller
 * cannot change jobs, so later claims need only a fetch and subtract.
 * One final fetch per worker can take the count below zero. */
static int take(pk_pool *p, int id) {
    int64_t left = atomic_load_explicit(&p->left, memory_order_relaxed);
    do {
        if (!can_take(left, id))
            return 0;
    } while (!atomic_compare_exchange_weak_explicit(&p->left, &left, left - PK_ITEM,
                                                     memory_order_acquire, memory_order_relaxed));
    int n = 0;
    do {
        p->fn(p->arg, p->items - (int)(left >> PK_WIDTH_BITS), id);
        n++;
        left = atomic_fetch_sub_explicit(&p->left, PK_ITEM, memory_order_relaxed);
    } while (left >= PK_ITEM);
    /* One release per worker. All the subtractions are in the release
     * sequence the caller acquires when it sees zero. */
    atomic_fetch_sub_explicit(&p->busy, n, memory_order_release);
    return 1;
}

/* pk_pool_aside's fn, out for the last thread */
static int aside(pk_pool *p, int id) {
    return id == p->n - 1 && atomic_load_explicit(&p->aside, memory_order_acquire);
}

static void *worker(void *v) {
    pk_worker *w = v;
    pk_pool *p = w->p;
    int id = w->id;
    free(w);
    pk_os_unthrottle();
    int spins = 0;
    for (;;) {
        /* An inactive worker parks at once unless lent out. */
        if (take(p, id)) {
            spins = 0;
        } else if (aside(p, id)) {
            p->aside_fn(p->aside_arg);
            atomic_store_explicit(&p->aside, 0, memory_order_release);
            spins = 0;
        } else if (spins < PK_SPIN && id < atomic_load_explicit(&p->active, memory_order_relaxed)) {
            relax();
            spins++;
        } else {
            pthread_mutex_lock(&p->mu);
            /* Recheck in the outer loop on every wake. Even if the
             * last item is gone, an active worker can poll for the
             * next job. Returning straight to sleep cost 1.50 s
             * against 0.81 s on a GB10 in a 2B command with five
             * streams (backend/neon-dp/CLIMB.md, 2026-12-12). */
            if (!p->quit && !aside(p, id)
                && !can_take(atomic_load_explicit(&p->left, memory_order_relaxed), id)) {
                const int idle = id >= atomic_load_explicit(&p->active, memory_order_relaxed);
                pthread_cond_wait(idle ? &p->idle : &p->cv, &p->mu);
            }
            const int stop = p->quit;
            pthread_mutex_unlock(&p->mu);
            if (stop)
                return NULL;
            spins = 0;
        }
    }
}

pk_pool *pk_pool_new(int threads) {
    pk_pool *p = calloc(1, sizeof *p);
    if (!p)
        return NULL;
    p->n = threads < 1 ? 1 : threads >= 1 << PK_WIDTH_BITS ? (1 << PK_WIDTH_BITS) - 1 : threads;
    atomic_init(&p->left, 0);
    atomic_init(&p->busy, 0);
    atomic_init(&p->aside, 0);
    atomic_init(&p->active, p->n);
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv, NULL);
    pthread_cond_init(&p->idle, NULL);
    p->th = calloc((size_t)p->n, sizeof *p->th);
    if (!p->th) {
        pk_pool_free(p);
        return NULL;
    }
    for (int i = 1; i < p->n; i++) {
        pk_worker *w = malloc(sizeof *w);
        if (!w || (w->p = p, w->id = i, pthread_create(&p->th[i], NULL, worker, w))) {
            free(w);
            pk_pool_free(p);
            return NULL;
        }
        p->started++;
    }
    return p;
}

void pk_pool_free(pk_pool *p) {
    if (!p)
        return;
    pthread_mutex_lock(&p->mu);
    p->quit = 1;
    atomic_store_explicit(&p->active, 0, memory_order_relaxed);  /* end any polling */
    pthread_cond_broadcast(&p->cv);
    pthread_cond_broadcast(&p->idle);
    pthread_mutex_unlock(&p->mu);
    for (int i = 1; i <= p->started; i++)
        pthread_join(p->th[i], NULL);
    pthread_cond_destroy(&p->idle);
    pthread_cond_destroy(&p->cv);
    pthread_mutex_destroy(&p->mu);
    free(p->th);
    free(p);
}

int pk_pool_threads(const pk_pool *p) { return p->n; }

void pk_pool_set_active(pk_pool *p, int k) {
    k = k < 1 ? 1 : k > p->n ? p->n : k;
    pthread_mutex_lock(&p->mu);
    int was = atomic_load_explicit(&p->active, memory_order_relaxed);
    atomic_store_explicit(&p->active, k, memory_order_relaxed);
    if (k > was)
        pthread_cond_broadcast(&p->idle);
    pthread_mutex_unlock(&p->mu);
}

int pk_pool_active(const pk_pool *p) { return atomic_load_explicit(&p->active, memory_order_relaxed); }

void pk_pool_run(pk_pool *p, pk_job_fn fn, void *arg, int items) {
    int k = atomic_load_explicit(&p->active, memory_order_relaxed);
#ifdef PK_WIN_PAGES
    /* A lane can use fewer than n workers. Keep one of its share
     * for the reader only while it runs. Withholding it for a whole
     * chunk lost 8% to no reader on a Ryzen AI 9 365 (Cohere 2B,
     * backend/avx2/CLIMB.md, 2026-12-12). */
    if (p->share && k == p->share && atomic_load_explicit(&p->aside, memory_order_acquire))
        k--;
#endif
    if (k == p->n && atomic_load_explicit(&p->aside, memory_order_acquire))
        k = p->n - 1;                  /* the last thread is out on pk_pool_aside's fn */
    if (k == 1 || items <= 1) {
        for (int i = 0; i < items; i++)
            fn(arg, i, 0);
        return;
    }
    p->fn = fn;
    p->arg = arg;
    p->items = items;
    atomic_store_explicit(&p->busy, items, memory_order_relaxed);
    /* A worker can miss this broadcast on the way to sleep and help
     * with the next job. The caller can do every item itself. Waking
     * the last worker for a borrowed call, changing the active set
     * and shutting down still take the lock. */
    atomic_store_explicit(&p->left, items * PK_ITEM + k, memory_order_release);
    pthread_cond_broadcast(&p->cv);
    take(p, 0);
    while (atomic_load_explicit(&p->busy, memory_order_acquire) > 0)
        relax();
}

void pk_pool_aside(pk_pool *p, void (*fn)(void *), void *arg) {
    p->aside_fn = fn;
    p->aside_arg = arg;
    if (p->n == 1)
        return;
    pthread_mutex_lock(&p->mu);
    atomic_store_explicit(&p->aside, 1, memory_order_release);
    pthread_cond_broadcast(&p->cv);
    pthread_cond_broadcast(&p->idle);
    pthread_mutex_unlock(&p->mu);
}

#ifdef PK_WIN_PAGES
void pk_pool_aside_active(pk_pool *p, void (*fn)(void *), void *arg) {
    const int k = pk_pool_active(p);
    p->share = k > 1 && k < p->n ? k : 0;
    pk_pool_aside(p, fn, arg);
}
#endif

void pk_pool_join(pk_pool *p) {
#ifdef PK_WIN_PAGES
    p->share = 0;
#endif
    if (p->n == 1) {
        void (*fn)(void *) = p->aside_fn;
        p->aside_fn = NULL;
        if (fn)
            fn(p->aside_arg);
        return;
    }
    while (atomic_load_explicit(&p->aside, memory_order_acquire))
        relax();
}

struct pk_lock {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
};

pk_lock *pk_lock_new(void) {
    pk_lock *l = malloc(sizeof *l);
    if (!l)
        return NULL;
    if (pthread_mutex_init(&l->mu, NULL)) {
        free(l);
        return NULL;
    }
    if (pthread_cond_init(&l->cv, NULL)) {
        pthread_mutex_destroy(&l->mu);
        free(l);
        return NULL;
    }
    return l;
}

void pk_lock_take(pk_lock *l) { pthread_mutex_lock(&l->mu); }
void pk_lock_give(pk_lock *l) { pthread_mutex_unlock(&l->mu); }
void pk_lock_wait(pk_lock *l) { pthread_cond_wait(&l->cv, &l->mu); }
void pk_lock_wake(pk_lock *l) { pthread_cond_broadcast(&l->cv); }

void pk_lock_free(pk_lock *l) {
    if (!l)
        return;
    pthread_cond_destroy(&l->cv);
    pthread_mutex_destroy(&l->mu);
    free(l);
}

#endif
