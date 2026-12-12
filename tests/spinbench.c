/* How long a pool worker spins before it parks. Time the empty polls
 * of a worker other than the last (which also checks for borrowed work),
 * with core/pool.c's test, limit and relax hint. */
#include "pool.c"
#include "os.h"

#include <stdio.h>

static int cmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* the two words a worker polls, where another thread could write them, as
 * the pool's are: words no other code can reach, a compiler may read once */
static struct { _Atomic int64_t left; _Atomic int active; } *volatile shared;

int main(void) {
    shared = calloc(1, sizeof *shared);
    if (!shared)
        return 1;
    atomic_init(&shared->left, 0);
    atomic_init(&shared->active, 3);
    double us[200];
    for (int rep = 0; rep < 200; rep++) {
        const int id = 1;
        int spins = 0;
        double t0 = pk_os_now();
        while (!can_take(atomic_load_explicit(&shared->left, memory_order_relaxed), id)
               && spins < PK_SPIN && id < atomic_load_explicit(&shared->active, memory_order_relaxed)) {
            relax();
            spins++;
        }
        us[rep] = (pk_os_now() - t0) * 1e6;
    }
    qsort(us, 200, sizeof *us, cmp);
    printf("PK_SPIN, %d polls: best %.1f us, median %.1f us (%.2f ns a poll)\n", PK_SPIN, us[0], us[100],
           us[0] * 1e3 / PK_SPIN);
    free(shared);
    return 0;
}
