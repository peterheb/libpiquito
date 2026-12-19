/* A pool of threads that run one job at a time over a range of items.
 *
 * A job is fn(arg, item, thread) for every item in [0, items), and the
 * items are dealt one at a time from a shared counter, so a fast core takes
 * more of them than a slow one (an i9-12900HK's P-cores and E-cores, or a
 * Pi whose other cores are busy) and none waits for a share it was given
 * in advance. The thread that calls pk_pool_run is one of the workers, and
 * it returns when every item is done. Any subset of the workers may
 * do the job. An item must be able to finish without waiting for another
 * worker. `thread` is in [0, threads), for indexing per-thread scratch.
 *
 * An item's result must not depend on which thread ran it, and nothing in
 * libpiquito's does: every output element is computed whole by one item, so a
 * transcript is the same bits at one thread and at twenty.
 */
#ifndef PK_POOL_H
#define PK_POOL_H

#ifdef _WIN32
#include "os.h"
#endif

typedef void (*pk_job_fn)(void *arg, int item, int thread);
typedef struct pk_pool pk_pool;

/* threads in all, the caller included; NULL if a thread cannot start */
pk_pool *pk_pool_new(int threads);
void     pk_pool_free(pk_pool *p);
int      pk_pool_threads(const pk_pool *p);
void     pk_pool_run(pk_pool *p, pk_job_fn fn, void *arg, int items);

/* Jobs run on the first k threads, the caller one of them, until this is
 * called again (k is held to [1, threads]); the others sleep, neither woken
 * by a job nor waited for. For a run of jobs too small for every thread:
 * pk_decode's products. Called between jobs, by the thread that runs them.
 * pk_pool_active says how many a job runs on. */
void     pk_pool_set_active(pk_pool *p, int k);
int      pk_pool_active(const pk_pool *p);

/* fn(arg) on the pool's last thread, beside the jobs, which run on the
 * threads before it until fn returns: the decoder's search over one chunk
 * while the encoder takes the next (core/asr.c). fn must run no jobs.
 * pk_pool_join returns once fn has, at once if none is out. Both are
 * called by the thread that runs the jobs, between them, and pk_pool_free
 * after the join. A pool of one thread runs fn in pk_pool_join. */
void     pk_pool_aside(pk_pool *p, void (*fn)(void *), void *arg);
void     pk_pool_join(pk_pool *p);

#ifdef PK_WIN_PAGES
/* As above, but the borrowed worker counts against the current
 * share of the pool. Jobs get it back as soon as fn returns. */
void pk_pool_aside_active(pk_pool *p, void (*fn)(void *), void *arg);
#endif

/* A lock for what several threads take turns at: a recording's reads in a
 * run of lanes (core/transcribe.c). NULL if memory runs out; with no
 * threads (PK_NO_THREADS), a lock that does nothing. pk_lock_wait sleeps
 * until another thread calls pk_lock_wake (releasing the lock while asleep
 * and retaking it before returning), for producer-consumer handoff. */
typedef struct pk_lock pk_lock;

pk_lock *pk_lock_new(void);
void     pk_lock_take(pk_lock *l);
void     pk_lock_give(pk_lock *l);
void     pk_lock_wait(pk_lock *l);
void     pk_lock_wake(pk_lock *l);
void     pk_lock_free(pk_lock *l);

#endif /* PK_POOL_H */
