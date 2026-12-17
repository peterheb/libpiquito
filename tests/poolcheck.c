/* A job's items must each run once, within its width, and be finished
 * when the call returns. Reuse widths and counts and change them between
 * calls, including while the last worker is lent out and as it returns.
 * Free each job at once so a late access shows up under ASan. */
#include "pool.h"

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    _Atomic int visits;
    int value;
} item;

typedef struct {
    int n, width, tag;
    item out[];
} job;

static void write_item(void *arg, int i, int thread) {
    job *j = arg;
    if (i < 0 || i >= j->n || thread < 0 || thread >= j->width
        || atomic_fetch_add_explicit(&j->out[i].visits, 1, memory_order_relaxed)) {
        fprintf(stderr, "poolcheck: job %d, item %d of %d, worker %d of %d\n",
                j->tag, i, j->n, thread, j->width);
        abort();
    }
    j->out[i].value = j->tag + i;
}

static int run(pk_pool *p, int n, int width, int tag) {
    job *j = malloc(sizeof *j + (size_t)n * sizeof *j->out);
    if (!j)
        return -1;
    j->n = n;
    j->width = width;
    j->tag = tag;
    for (int i = 0; i < n; i++) {
        atomic_init(&j->out[i].visits, 0);
        j->out[i].value = -1;
    }
    pk_pool_run(p, write_item, j, n);
    int rc = 0;
    for (int i = 0; i < n; i++)
        if (atomic_load_explicit(&j->out[i].visits, memory_order_relaxed) != 1
            || j->out[i].value != tag + i)
            rc = -1;
    free(j);
    return rc;
}

typedef struct {
    pk_lock *lock;
    int count;
    int ping, pong;
} side;

static void borrowed(void *arg) {
    side *s = arg;
    pk_lock_take(s->lock);
    s->count++;
    pk_lock_give(s->lock);
}

static void handoff(void *arg) {
    side *s = arg;
    pk_lock_take(s->lock);
    for (int i = 1; i <= 32; i++) {
        while (s->ping < i)
            pk_lock_wait(s->lock);
        s->pong = i;
        pk_lock_wake(s->lock);
    }
    pk_lock_give(s->lock);
}

static int check(int threads) {
    pk_pool *p = pk_pool_new(threads);
    side s = { pk_lock_new(), 0, 0, 0 };
    if (!p || !s.lock) {
        pk_pool_free(p);
        pk_lock_free(s.lock);
        return -1;
    }
    const int n = pk_pool_threads(p);  /* one with PK_NO_THREADS */
    int tag = 0, rc = 0;
    for (int i = 0; i < 100 && !rc; i++) {
        /* Lend even an inactive thread. It cannot rejoin until the
         * lock is free. A pool of one runs borrowed at the join. */
        pk_pool_set_active(p, 1);
        pk_lock_take(s.lock);
        pk_pool_aside(p, borrowed, &s);
        pk_pool_set_active(p, n);
        rc = run(p, 19, n > 1 ? n - 1 : 1, tag++);
        pk_lock_give(s.lock);
        if (!rc)
            rc = run(p, 19, n, tag++);
        pk_pool_join(p);
        if (s.count != i + 1)
            rc = -1;
        for (int k = 1; k <= n && !rc; k++) {
            pk_pool_set_active(p, k);
            if (pk_pool_active(p) != k || run(p, i % 4, k, tag++)
                || run(p, 19, k, tag++) || run(p, 19, k, tag++))
                rc = -1;
        }
    }
#ifdef PK_WIN_PAGES
    if (!rc && n > 2) {
        /* A smaller lane lends one of its own slots. The last
         * worker cannot return until after the first job. */
        const int before = s.count;
        pk_pool_set_active(p, n - 1);
        pk_lock_take(s.lock);
        pk_pool_aside_active(p, borrowed, &s);
        rc = run(p, 137, n - 2, tag++);
        pk_lock_give(s.lock);
        pk_pool_join(p);
        if (s.count != before + 1 || pk_pool_active(p) != n - 1 || run(p, 137, n - 1, tag++))
            rc = -1;
        pk_pool_set_active(p, n);
    }
#endif
    if (!rc && n > 1) {
        pk_pool_aside(p, handoff, &s);
        pk_lock_take(s.lock);
        for (int i = 1; i <= 32; i++) {
            s.ping = i;
            pk_lock_wake(s.lock);
            while (s.pong < i)
                pk_lock_wait(s.lock);
        }
        pk_lock_give(s.lock);
        pk_pool_join(p);
        if (s.pong != 32)
            rc = -1;
    }
    if (!rc)
        rc = run(p, 65537, n, tag);   /* more items than fit in 16 bits */
    pk_lock_free(s.lock);
    pk_pool_free(p);
    return rc;
}

int main(void) {
    if (check(1) || check(2) || check(7)) {
        fprintf(stderr, "poolcheck: FAIL on a job or the borrowed worker\n");
        return 1;
    }
    puts("poolcheck: each item once, within its width, including beside a borrowed worker");
    return 0;
}
