/* core/os.h on POSIX (Linux, macOS, the BSDs), on Windows 10 and later,
 * and the plain-C fallback.
 *
 * The cores: the physical cores of every kind that the process may run on,
 * from Linux's sysfs topology and CPU mask, macOS's sysctl or Windows'
 * processor records and affinity (pk_os_cores says why).
 * The paths: UTF-8, and on Windows widened to UTF-16 in one place
 * (widen) for every file the library opens.
 */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE /* sched_getaffinity and cpu_set_t, before any header */
#endif
#include "os.h"

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdatomic.h>
#include <fcntl.h>
#include <io.h>
#include <wchar.h>
#endif
#if !defined(PK_NO_MMAP) && defined(_WIN32)
#define PK_WINDOWS 1
#elif !defined(PK_NO_MMAP) && (defined(__unix__) || defined(__APPLE__))
#define PK_POSIX 1
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <pthread.h>
#include <sys/sysctl.h>
#endif
#endif
#ifdef __linux__
#include <sched.h>
#ifndef PK_NO_THREADS
#include <pthread.h>
#endif
#endif
#if defined(__linux__) && defined(__aarch64__)
#include <sys/prctl.h>
#ifndef PR_SVE_SET_VL /* Linux 4.15's */
#define PR_SVE_SET_VL 50
#define PR_SVE_GET_VL 51
#endif
#ifndef PR_SVE_VL_LEN_MASK
#define PR_SVE_VL_LEN_MASK 0xffff
#endif
#endif

/* --------------------------------------------------------------- paths --- */

#ifdef _WIN32

/* Windows' longest path in UTF-16 units with its NUL: 32767 behind "\\?\",
 * the W functions' own limit. */
#define PK_OS_PATH_MAX 32768

/* UTF-8 to the UTF-16 that Windows' W functions take, in *out for the
 * caller to free: 0, or EILSEQ for bytes that are not UTF-8 (never the
 * code page's guess at them), ENAMETOOLONG or ENOMEM. The buffer is the
 * input's length at most, and never past PK_OS_PATH_MAX. */
static int widen(const char *s, wchar_t **out) {
    *out = NULL;
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, NULL, 0);
    if (n <= 0)
        return GetLastError() == ERROR_NO_UNICODE_TRANSLATION ? EILSEQ : EINVAL;
    if (n > PK_OS_PATH_MAX)
        return ENAMETOOLONG;
    wchar_t *w = malloc((size_t)n * sizeof *w);
    if (!w)
        return ENOMEM;
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, w, n) != n) {
        free(w);
        return EILSEQ;
    }
    *out = w;
    return 0;
}

FILE *pk_os_fopen(const char *path, const char *mode) {
    wchar_t *wpath, *wmode;
    int e = widen(path, &wpath);
    if (!e && (e = widen(mode, &wmode)) != 0)
        free(wpath);
    if (e) {
        errno = e;
        return NULL;
    }
    FILE *f = _wfopen(wpath, wmode);
    e = errno;
    free(wpath);
    free(wmode);
    errno = e;
    return f;
}

int pk_os_rename(const char *from, const char *to) {
    wchar_t *wfrom, *wto;
    int e = widen(from, &wfrom);
    if (!e && (e = widen(to, &wto)) != 0)
        free(wfrom);
    if (e) {
        errno = e;
        return -1;
    }
    const DWORD why = MoveFileExW(wfrom, wto, MOVEFILE_REPLACE_EXISTING) ? 0 : GetLastError();
    free(wfrom);
    free(wto);
    if (why) {
        errno = why == ERROR_FILE_NOT_FOUND || why == ERROR_PATH_NOT_FOUND ? ENOENT : EACCES;
        return -1;
    }
    return 0;
}

int pk_os_remove(const char *path) {
    wchar_t *w;
    int e = widen(path, &w);
    if (e) {
        errno = e;
        return -1;
    }
    const int r = _wremove(w);
    e = errno;
    free(w);
    errno = e;
    return r;
}

#else /* a path is the bytes the system takes, and those are the UTF-8 */

FILE *pk_os_fopen(const char *path, const char *mode) { return fopen(path, mode); }
int pk_os_rename(const char *from, const char *to) { return rename(from, to); }
int pk_os_remove(const char *path) { return remove(path); }

#endif

int64_t pk_os_file_size(FILE *f) {
#ifdef _WIN32
    struct _stat64 st;
    if (_fstat64(_fileno(f), &st) || (st.st_mode & _S_IFMT) != _S_IFREG)
        return -1;
#else
    struct stat st;
    if (fstat(fileno(f), &st) || !S_ISREG(st.st_mode))
        return -1;
#endif
    return (int64_t)st.st_size;
}

int pk_os_seek(FILE *f, int64_t off) {
    if (off < 0)
        return -1;
#ifdef _WIN32
    return _fseeki64(f, off, SEEK_SET) ? -1 : 0;
#else
    if ((int64_t)(off_t)off != off)
        return -1;
    return fseeko(f, (off_t)off, SEEK_SET) ? -1 : 0;
#endif
}

int64_t pk_os_tell(FILE *f) {
#ifdef _WIN32
    return _ftelli64(f);
#else
    return (int64_t)ftello(f);
#endif
}

/* ------------------------------------------------------ files and cores --- */

#ifdef PK_POSIX

const unsigned char *pk_map_file(const char *path, size_t *size, char *why, size_t whylen) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        snprintf(why, whylen, "%s", strerror(errno));
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) < 0 || st.st_size <= 0 || (uintmax_t)st.st_size > SIZE_MAX) {
        close(fd);
        snprintf(why, whylen, "%s", st.st_size <= 0 ? "empty file" : "cannot tell its size");
        return NULL;
    }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) {
        snprintf(why, whylen, "mmap: %s", strerror(errno));
        return NULL;
    }
    *size = (size_t)st.st_size;
    return p;
}

void pk_unmap(const unsigned char *p, size_t size) {
    if (p)
        munmap((void *)p, size);
}

/* the name unlinked once the file is open, so nothing is left behind */
FILE *pk_os_temp(void) {
    const char *dirs[] = { getenv("TMPDIR"), "/var/tmp", "/tmp" };
    for (size_t i = 0; i < sizeof dirs / sizeof *dirs; i++) {
        char path[4096];
        if (!dirs[i] || !dirs[i][0] || snprintf(path, sizeof path, "%s/piquito-XXXXXX", dirs[i]) >= (int)sizeof path)
            continue;
        const int fd = mkstemp(path);
        if (fd < 0)
            continue;
        unlink(path);
        FILE *f = fdopen(fd, "w+b");
        if (f)
            return f;
        close(fd);
    }
    return NULL;
}

#ifdef __linux__
static long sysfs_long(long cpu, const char *what) {
    char path[128];
    long v = -1;
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%ld/%s", cpu, what);
    FILE *f = fopen(path, "r");
    if (f) {
        if (fscanf(f, "%ld", &v) != 1)
            v = -1;
        fclose(f);
    }
    return v;
}

/* The core cpu is a hardware thread of, named by its first thread (the first
 * number in thread_siblings_list), so that each physical core counts once
 * whatever its IDs say. Distinct (package, core_id) pairs did that where a
 * core_id is its package's own, as on x86, but Linux numbers a device tree's
 * cores from 0 within each cluster, all in package 0 without a socket node
 * (drivers/base/arch_topology.c, parse_cluster): Android 17 on a Snapdragon
 * X Elite, three clusters of four, gave 4 cores of 12, and test.wav took
 * 1.03 s on them against 0.68 s once counted (backend/neon-dp/CLIMB.md,
 * 2026-10-25). An offline CPU has no topology to read: -1. */
static long core_of(long cpu) {
    return sysfs_long(cpu, "topology/thread_siblings_list");
}

/* The physical cores the process may run on, each once, as one of its CPUs
 * in cpu[] (at most max), and how many: a core with a thread in the
 * process's CPU mask, which taskset, systemd's CPUAffinity= and a
 * container's cpuset narrow, as Windows counts its affinity mask (cores(),
 * below). Every core if the system will not say. */
static int allowed_cores(long *cpu, int max) {
    cpu_set_t mask;
    int known = sched_getaffinity(0, sizeof mask, &mask) == 0;
    long ncpu = sysconf(_SC_NPROCESSORS_CONF);
    if (ncpu > 4096)
        ncpu = 4096;
    unsigned char seen[4096 / 8] = {0};         /* the cores counted, by name */
    int n = 0;
    for (long c = 0; c < ncpu && n < max; c++) {
        if (known && (c >= CPU_SETSIZE || !CPU_ISSET(c, &mask)))
            continue;
        long core = core_of(c);
        if (core < 0 || core >= 4096 || seen[core / 8] >> core % 8 & 1)
            continue;
        seen[core / 8] |= (unsigned char)(1u << core % 8);
        cpu[n++] = c;
    }
    return n;
}

/* The n cores' speeds as the system gives them: cpu_capacity, and the
 * cpufreq maximum where there is none or it is every core's the same. An
 * i9-12900HK under Linux 7.0 says 1024 for each of its twenty CPUs, P and
 * E alike, and 5.0, 4.9 and 3.8 GHz for their maxima (2026-12-08); under
 * the kernels before it had no cpu_capacity at all. 0, or -1 where a core
 * says neither. */
static int core_speeds(const long *cpu, int n, long *speed) {
    int said = 1, differ = 0;
    for (int i = 0; i < n; i++) {
        said &= (speed[i] = sysfs_long(cpu[i], "cpu_capacity")) >= 0;
        differ |= speed[i] != speed[0];
    }
    if (said && differ)
        return 0;
    long freq[1024];
    for (int i = 0; i < n && i < 1024; i++)
        if ((freq[i] = sysfs_long(cpu[i], "cpufreq/cpuinfo_max_freq")) < 0)
            return said ? 0 : -1;           /* one kind, by the capacity it says, or nothing said */
    memcpy(speed, freq, (size_t)(n < 1024 ? n : 1024) * sizeof *speed);
    return 0;
}

/* Of allowed_cores's, the fastest kind's (pk_os_fast_cores says which):
 * their CPUs into fast, and how many, of the *cores in all. 0 where a core
 * does not say its speed. */
static int fast_cpus(cpu_set_t *fast, int *cores) {
    long cpu[1024], speed[1024], top = 0;
    int n = *cores = allowed_cores(cpu, 1024);
    if (core_speeds(cpu, n, speed))
        return 0;
    for (int i = 0; i < n; i++)
        top = speed[i] > top ? speed[i] : top;
    int k = 0;
    CPU_ZERO(fast);
    for (int i = 0; i < n; i++)
        if (speed[i] * 10 >= top * 9) {
            k++;
            if (cpu[i] < CPU_SETSIZE)
                CPU_SET(cpu[i], fast);
        }
    return k;
}

/* The CPU time the process may have, as a count of CPUs: the least cgroup
 * v2 cpu.max of its cgroup and those above it, each "QUOTA PERIOD" in
 * microseconds ("max PERIOD" where nothing is set), to the nearest CPU and
 * at least 1; 0 where none limits it. Docker's --cpus, a Kubernetes
 * container's CPU limit and systemd's CPUQuota= each write one. It limits
 * time, not cores: the mask (allowed_cores) still has every core in it,
 * and threads past the quota spend it sooner and then all wait out the
 * period. A vast.ai container on two Xeon Platinum 8568Y+ had 96 cores in
 * its mask and cpu.max 2304000 100000 (23.04 CPUs): AliceBench on Ultra's
 * CPU took 42.26 s at 96 threads, 25.65 s at 23 (backend/avx2/CLIMB.md,
 * 2026-12-14). The nearest CPU, not the next or the last: on the
 * 12900HK's six P-cores, wonderland_ch_12 on Ultra took 17.6 s at 3
 * threads and 18.0 s at 4 under 3.2 CPUs, 17.6 and 16.4 s under 3.5, and
 * 17.5 and 15.1 s under 3.8 (the same record). cgroup v1's
 * cpu.cfs_quota_us is not read. */
static int quota_cpus(void) {
    char path[4096] = "/sys/fs/cgroup", line[4000];
    const size_t root = strlen(path);
    FILE *f = fopen("/proc/self/cgroup", "r");
    if (!f)
        return 0;
    int found = 0;
    while (!found && fgets(line, sizeof line, f))
        found = !strncmp(line, "0::/", 4);      /* cgroup v2's line: 0::/its/path */
    fclose(f);
    if (!found)
        return 0;
    line[strcspn(line, "\n")] = '\0';
    if (strcmp(line + 3, "/"))                  /* "/" in a container's own namespace */
        snprintf(path + root, sizeof path - root, "%s", line + 3);
    double least = 0;
    for (;;) {                                  /* its cgroup, then each above it */
        const size_t len = strlen(path);
        long long quota, period;
        snprintf(path + len, sizeof path - len, "/cpu.max");
        FILE *m = fopen(path, "r");
        path[len] = '\0';
        if (m) {
            if (fscanf(m, "%lld %lld", &quota, &period) == 2 && quota > 0 && period > 0 &&
                (least == 0 || (double)quota / (double)period < least))
                least = (double)quota / (double)period;
            fclose(m);
        }
        char *up = strrchr(path + root, '/');
        if (!up)
            break;
        *up = '\0';
    }
    if (least == 0 || least > 4096)
        return 0;
    return least < 1.5 ? 1 : (int)(least + 0.5);
}

/* n threads, or the CPUs' worth of time the process may have if less */
static int within_quota(int n) {
    const int q = quota_cpus();
    return q > 0 && q < n ? q : n;
}
#endif

/* One thread a physical core, of every kind. On a chip with two kinds of
 * core (Intel's P and E, ARM's big and LITTLE, Apple's performance and
 * efficiency) the slow kind can be most of its speed, and that is where the
 * pool starts; a transcriber then times whether the fast kind alone runs
 * the encoder faster (pk_os_fast_cores, and encoder.c's layers), as on a
 * GB10, whose ten X925s beat its twenty cores by a third. The
 * minute whole (`piquito-c bench --max-chunk 60`), 2026-10-20: an Intel Core 3
 * 304 (1 P + 4 E) 5.02 s on its P-core, 1.39 s on all five; an i9-12900HK
 * (6 P + 8 E) 0.960 s on its P-cores, 0.906 s on all 14, though 8, 16 and
 * 18 threads take 1.10 to 1.15 s there; an M4 Pro (8 + 4) 0.498 s on its
 * performance cores, 0.488 s on all 12 (backend/avx2/CLIMB.md,
 * backend/neon-dp/CLIMB.md). The fast kind alone measured better on the
 * tree of two days before (CLIMB.md, "Threads"). A second thread on a core
 * (SMT) measured nothing (the 12900HK on 20: 0.91 to 0.93 s), so siblings
 * count once. Only the cores the process may run on count: under systemd's
 * CPUAffinity=10 13-19 on a GB10, every core counted gave piquito-server 20
 * threads for those 8 (spark-a80d, 2026-11-04). On Linux, no more of them
 * than the CPU time a cgroup gives the process (quota_cpus says why). */
int pk_os_cores(void) {
#ifdef __APPLE__
    int phys = 0;
    size_t len = sizeof phys;
    if (sysctlbyname("hw.physicalcpu", &phys, &len, NULL, 0) == 0 && phys > 0)
        return phys;
#endif
#ifdef __linux__
    long cpu[1024];
    int cores = allowed_cores(cpu, 1024);
    if (cores > 0)
        return within_quota(cores);
    /* no topology to read: the mask's CPUs, siblings and all */
    cpu_set_t mask;
    if (sched_getaffinity(0, sizeof mask, &mask) == 0 && CPU_COUNT(&mask) > 0)
        return within_quota(CPU_COUNT(&mask));
#endif
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n < 1 ? 1 : (int)n;
}

#ifdef __APPLE__
static unsigned char g_cluster[256]; /* a CPU's cluster, by its number */

static void clusters_read(void) {
    int levels = 1, cpu = 0, cluster = 0;
    size_t len = sizeof levels;
    if (sysctlbyname("hw.nperflevels", &levels, &len, NULL, 0) != 0)
        return;
    for (int l = levels - 1; l >= 0; l--) {
        char name[48];
        int count = 0, per = 0;
        snprintf(name, sizeof name, "hw.perflevel%d.logicalcpu", l);
        len = sizeof count;
        if (sysctlbyname(name, &count, &len, NULL, 0) != 0 || count < 1)
            continue;
        snprintf(name, sizeof name, "hw.perflevel%d.cpusperl2", l);
        len = sizeof per;
        if (sysctlbyname(name, &per, &len, NULL, 0) != 0 || per < 1)
            per = count;
        for (int i = 0; i < count && cpu < (int)sizeof g_cluster; i++)
            g_cluster[cpu++] = (unsigned char)(cluster + i / per);
        cluster += (count + per - 1) / per;
    }
}
#endif

int pk_os_cluster(void) {
#ifdef __APPLE__
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    size_t cpu = 0;
    pthread_once(&once, clusters_read);
    if (pthread_cpu_number_np(&cpu) != 0 || cpu >= sizeof g_cluster)
        return 0;
    return g_cluster[cpu];
#else
    return 0;
#endif
}

int pk_os_fast_cores(void) {
#ifdef __APPLE__
    int perf = 0;
    size_t len = sizeof perf;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &perf, &len, NULL, 0) == 0 && perf > 0)
        return perf;
#endif
#ifdef __linux__
    cpu_set_t fast;
    int cores, n = fast_cpus(&fast, &cores);
    if (n > 0)
        return within_quota(n);
#endif
    return pk_os_cores();
}

int pk_os_cores_but_slowest(void) {
#ifdef __APPLE__
    int levels = 0, n = 0;
    size_t len = sizeof levels;
    if (sysctlbyname("hw.nperflevels", &levels, &len, NULL, 0) != 0)
        levels = 0;
    for (int l = 0; l < levels - 1; l++) {       /* the last level is the slowest kind */
        char name[48];
        int count = 0;
        snprintf(name, sizeof name, "hw.perflevel%d.physicalcpu", l);
        len = sizeof count;
        if (sysctlbyname(name, &count, &len, NULL, 0) != 0 || count < 1)
            return pk_os_cores();
        n += count;
    }
    if (n > 0)
        return n;
#endif
#ifdef __linux__
    long cpu[1024], speed[1024], low = 0;
    int n = allowed_cores(cpu, 1024), k = 0;
    if (core_speeds(cpu, n, speed))
        return pk_os_cores();
    for (int i = 0; i < n; i++)
        low = i == 0 || speed[i] < low ? speed[i] : low;
    for (int i = 0; i < n; i++)
        k += speed[i] * 10 > low * 11;
    if (k > 0)
        return within_quota(k);
#endif
    return pk_os_cores();
}

uint64_t pk_os_memory(void) {
#ifdef __APPLE__
    uint64_t mem = 0;
    size_t len = sizeof mem;
    return sysctlbyname("hw.memsize", &mem, &len, NULL, 0) == 0 ? mem : 0;
#elif defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
    const long pages = sysconf(_SC_PHYS_PAGES), sz = sysconf(_SC_PAGESIZE);
    return pages > 0 && sz > 0 ? (uint64_t)pages * (uint64_t)sz : 0;
#else
    return 0;
#endif
}

#if defined(__linux__) && !defined(PK_NO_THREADS)
typedef struct {
    int (*fn)(void *, int, int);
    void *arg;
    int cpu[PK_OS_ON_FAST], n, go, answer;
    pthread_mutex_t m;
    pthread_cond_t c;
} on_fast;

typedef struct {
    on_fast *o;
    int i;
} on_fast_arg;

/* held to its core, then let go with the others once all are made */
static void *on_fast_main(void *p) {
    const on_fast_arg *a = p;
    on_fast *o = a->o;
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(o->cpu[a->i], &one);
    sched_setaffinity(0, sizeof one, &one);
    pthread_mutex_lock(&o->m);
    while (!o->go)
        pthread_cond_wait(&o->c, &o->m);
    pthread_mutex_unlock(&o->m);
    const int answer = o->fn(o->arg, a->i, o->n);
    if (a->i == 0)
        o->answer = answer;
    return NULL;
}
#endif

/* Threads of its own: the caller's, held to the fast cores and let go,
 * would keep a mask of its own, the cores it had at that moment, which
 * Linux 6.2 and later keep through the process's later cpusets, as Android
 * moves an app between them. */
int pk_os_on_fast_cores(int (*fn)(void *, int, int), void *arg) {
#if defined(__linux__) && !defined(PK_NO_THREADS)
    on_fast o = { .fn = fn, .arg = arg, .m = PTHREAD_MUTEX_INITIALIZER,
                  .c = PTHREAD_COND_INITIALIZER };
    on_fast_arg a[PK_OS_ON_FAST];
    pthread_t t[PK_OS_ON_FAST];
    cpu_set_t fast;
    long all[PK_OS_ON_FAST];
    int cores, want = 0, made = 0;
    if (fast_cpus(&fast, &cores) > 0)
        for (int c = 0; c < CPU_SETSIZE && want < PK_OS_ON_FAST; c++)
            if (CPU_ISSET(c, &fast))
                o.cpu[want++] = c;
    if (!want)                              /* no speeds in sysfs: every core, one kind */
        for (int n = allowed_cores(all, PK_OS_ON_FAST); want < n; want++)
            o.cpu[want] = (int)all[want];
    want = within_quota(want);              /* as many as a transcription would have */
    for (; made < want; made++) {
        a[made] = (on_fast_arg){ &o, made };
        if (pthread_create(&t[made], NULL, on_fast_main, &a[made]))
            break;
    }
    pthread_mutex_lock(&o.m);
    o.n = made, o.go = 1;
    pthread_cond_broadcast(&o.c);
    pthread_mutex_unlock(&o.m);
    for (int i = 0; i < made; i++)
        pthread_join(t[i], NULL);
    pthread_cond_destroy(&o.c);
    pthread_mutex_destroy(&o.m);
    if (made)
        return o.answer;
#endif
    return fn(arg, 0, 1);
}

double pk_os_now(void) {
    struct timespec ts;
#ifdef __APPLE__
    /* macOS's CLOCK_MONOTONIC steps by a microsecond, and neon-i8mm's
     * probe times 4 on an M4 (backend/neon-dp/CLIMB.md, 2026-11-07); this
     * steps by 41.7 ns, and like Linux's CLOCK_MONOTONIC stops in sleep */
    clock_gettime(CLOCK_UPTIME_RAW, &ts);
#else
    clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

void pk_os_stdio(void) {}

#if defined(__linux__) && defined(__aarch64__)
/* SVE at 128 bits where the thread's length is longer. The library's one
 * SVE loop, neon-sve's int8 product, was written and measured at 128 (the
 * GB10's). A Neoverse V1 (Graviton3) runs it 4.8% faster so than at its
 * default 256 at 16 threads, and 1.8 to 1.9% on one, to the same bits
 * (backend/neon-dp/CLIMB.md, 2026-11-07). Linux sets the length a thread
 * at a time, so the rest of a host's process keeps its own. */
pk_os_throttle pk_os_unthrottle(void) {
    static const char *const sve[] = { "sve", NULL };
    pk_os_throttle was = { 0, 0, 0 };
    if (!pk_os_cpu_lacks(sve)) {
        const int vl = prctl(PR_SVE_GET_VL, 0, 0, 0, 0);
        if (vl > 0 && (vl & PR_SVE_VL_LEN_MASK) > 16 && prctl(PR_SVE_SET_VL, 16, 0, 0, 0) >= 0)
            was.sve = vl;
    }
    return was;
}

void pk_os_rethrottle(pk_os_throttle was) {
    if (was.sve)
        prctl(PR_SVE_SET_VL, (unsigned long)was.sve, 0, 0, 0);
}
#else
pk_os_throttle pk_os_unthrottle(void) { return (pk_os_throttle){ 0, 0, 0 }; }
void pk_os_rethrottle(pk_os_throttle was) { (void)was; }
#endif

#elif defined(PK_WINDOWS)

/* A view keeps its file open by itself, so both handles close here. */
const unsigned char *pk_map_file(const char *path, size_t *size, char *why, size_t whylen) {
    wchar_t *wpath;
    int bad = widen(path, &wpath);
    if (bad) {
        snprintf(why, whylen, "%s", bad == EILSEQ ? "not a UTF-8 path" : strerror(bad));
        return NULL;
    }
    HANDLE f = CreateFileW(wpath, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, NULL);
    free(wpath);
    if (f == INVALID_HANDLE_VALUE) {
        DWORD e = GetLastError();
        snprintf(why, whylen, "%s", e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND
                                        ? "No such file or directory" : "cannot open it");
        return NULL;
    }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(f, &sz) || sz.QuadPart <= 0 || (uint64_t)sz.QuadPart > SIZE_MAX) {
        CloseHandle(f);
        snprintf(why, whylen, "%s", "empty file or cannot tell its size");
        return NULL;
    }
    HANDLE m = CreateFileMappingW(f, NULL, PAGE_READONLY, 0, 0, NULL);
    void *p = m ? MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0) : NULL;
    DWORD e = GetLastError();
    if (m)
        CloseHandle(m);
    CloseHandle(f);
    if (!p) {
        snprintf(why, whylen, "cannot map it (error %lu)", (unsigned long)e);
        return NULL;
    }
    *size = (size_t)sz.QuadPart;
    return p;
}

void pk_unmap(const unsigned char *p, size_t size) {
    (void)size;
    if (p)
        UnmapViewOfFile(p);
}

#ifdef PK_WIN_PAGES
/* Leave at least the size of the mapping available for other work.
 * This hint never locks pages in memory and never copies the file. */
int pk_os_pages(pk_pages *r, size_t n) {
    MEMORYSTATUSEX mem = { .dwLength = sizeof mem };
    if (!n || !GlobalMemoryStatusEx(&mem) || n > mem.ullAvailPhys / 2)
        return 0;
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    if (!si.dwPageSize)
        return 0;
    r->step = si.dwPageSize;
    r->n = n;
    atomic_init(&r->stop, 0);
    return 1;
}

void pk_os_read_pages(void *arg) {
    const pk_pages *r = arg;
    const volatile unsigned char *p = r->map;
    for (size_t i = 0; !atomic_load_explicit(&r->stop, memory_order_relaxed); i += r->step) {
        (void)p[i];
        if (r->n - i <= r->step)
            break;
    }
}
#endif

/* D: deleted when its last handle closes, which the process's end does too */
FILE *pk_os_temp(void) {
    wchar_t dir[MAX_PATH + 1], name[MAX_PATH];
    const DWORD n = GetTempPathW(MAX_PATH + 1, dir);
    if (n == 0 || n > MAX_PATH || !GetTempFileNameW(dir, L"pkt", 0, name))
        return NULL;
    FILE *f = _wfopen(name, L"w+bD");
    if (!f)
        DeleteFileW(name);
    return f;
}

/* As on POSIX, the physical cores (pk_os_cores there says why): one
 * processor record a core, counted where the process may run (`start
 * /affinity`), in processor group 0, which holds every machine with up to
 * 64 logical processors. */
/* the cores the process may run on: every one (which 0), those of the
 * highest EfficiencyClass (1), or of every class but the lowest (2). A
 * chip of one kind has one class, and its every core is all three. */
static int cores(int which, DWORD_PTR *mask, int max) {
    DWORD_PTR pmask = ~(DWORD_PTR)0, smask;
    GetProcessAffinityMask(GetCurrentProcess(), &pmask, &smask);
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len);
    char *buf = len ? malloc(len) : NULL;
    int n = 0, top = -1, low = 256;
    for (int pass = 0; pass < 2; pass++) {
        if (!buf || !GetLogicalProcessorInformationEx(RelationProcessorCore,
                          (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *)(void *)buf, &len))
            break;
        for (DWORD at = 0; at < len;) {
            const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *r = (const void *)(buf + at);
            at += r->Size;
            const DWORD_PTR m = (DWORD_PTR)r->Processor.GroupMask[0].Mask & pmask;
            if (!m || (mask && r->Processor.GroupMask[0].Group != 0))
                continue;
            const int kind = r->Processor.EfficiencyClass;
            if (pass == 0) {
                top = kind > top ? kind : top;
                low = kind < low ? kind : low;
            } else if (which == 0 || top == low || (which == 1 ? kind == top : kind > low)) {
                if (mask && n < max)
                    mask[n] = m;
                n++;
            }
        }
    }
    free(buf);
    return n > 0 ? n : 1;
}

int pk_os_cores(void) { return cores(0, NULL, 0); }
int pk_os_fast_cores(void) { return cores(1, NULL, 0); }
int pk_os_cores_but_slowest(void) { return cores(2, NULL, 0); }

uint64_t pk_os_memory(void) {
    MEMORYSTATUSEX st;
    st.dwLength = sizeof st;
    return GlobalMemoryStatusEx(&st) ? (uint64_t)st.ullTotalPhys : 0;
}

typedef struct {
    int (*fn)(void *, int, int);
    void *arg;
    int n, answer;
} on_fast;

typedef struct {
    on_fast *o;
    int i;
} on_fast_arg;

/* out of EcoQoS for the probe as the library's other threads are
 * (pk_os_unthrottle), or its clock is the efficient cores' */
static DWORD WINAPI on_fast_main(LPVOID p) {
    const on_fast_arg *a = p;
    pk_os_throttle was = pk_os_unthrottle();
    const int answer = a->o->fn(a->o->arg, a->i, a->o->n);
    if (a->i == 0)
        a->o->answer = answer;
    pk_os_rethrottle(was);
    return 0;
}

/* a thread on each of the highest EfficiencyClass's cores, made suspended,
 * so that each runs nothing before its mask is set, and let go once all
 * are made */
int pk_os_on_fast_cores(int (*fn)(void *, int, int), void *arg) {
    on_fast o = { fn, arg, 0, 0 };
    on_fast_arg a[PK_OS_ON_FAST];
    HANDLE t[PK_OS_ON_FAST];
    DWORD_PTR mask[PK_OS_ON_FAST];
    int want = cores(1, mask, PK_OS_ON_FAST), made = 0;
    want = want < PK_OS_ON_FAST ? want : PK_OS_ON_FAST;
    for (; made < want; made++) {
        a[made] = (on_fast_arg){ &o, made };
        t[made] = CreateThread(NULL, 0, on_fast_main, &a[made], CREATE_SUSPENDED, NULL);
        if (!t[made])
            break;
        SetThreadAffinityMask(t[made], mask[made]);
    }
    if (!made)
        return fn(arg, 0, 1);
    o.n = made;
    for (int i = 0; i < made; i++)
        ResumeThread(t[i]);
    WaitForMultipleObjects((DWORD)made, t, TRUE, INFINITE);
    for (int i = 0; i < made; i++)
        CloseHandle(t[i]);
    return o.answer;
}

/* Windows gives EcoQoS, by its own heuristics, to a process with no
 * window - one run over ssh, a service - and on battery to one whose
 * window is minimised, and confines its threads to the cores it calls
 * efficient, on a Snapdragon X Elite 4 of its 12 identical cores.
 * `piquito-c bench` over ssh there had its 8 threads on those 4 a few
 * seconds in, the screen off or on: 8.9 to 11.4 s for ten minutes of
 * audio, against 5.8 to 6.4 s with them opted out. The Piquito app never
 * packed on AC, focused or minimised, but minimised on battery took 4.7
 * times as long as focused, and within 8% of it with its process opted
 * out; the threads' opt-out alone was not measured on battery
 * (backend/neon-dp/CLIMB.md, 2026-10-27). pinfer's pool went the way of
 * piquito-c's (its core/SCHED.md), and a Snapdragon 7c, whose classes name
 * its A76s, ran the same over ssh with the opt-out and without. The
 * library's threads opt out one at a time, each worker for good and the
 * caller's for the call that runs on it, which leaves the rest of a host's
 * process as it was. A thread's state is two masks, both 0 - the system's
 * to decide - until something sets them, and that is what a thread whose
 * Windows cannot say is put back to. A Windows older than 10 1709, without
 * ThreadPowerThrottling, refuses every call, and nothing changes. */
pk_os_throttle pk_os_unthrottle(void) {
    HANDLE t = GetCurrentThread();
    THREAD_POWER_THROTTLING_STATE s = { THREAD_POWER_THROTTLING_CURRENT_VERSION, 0, 0 };
    pk_os_throttle was = { 0, 0, 0 };
    if (GetThreadInformation(t, ThreadPowerThrottling, &s, sizeof s))
        was = (pk_os_throttle){ s.ControlMask, s.StateMask, 0 };
    s.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
    s.StateMask = 0;
    SetThreadInformation(t, ThreadPowerThrottling, &s, sizeof s);
    return was;
}

void pk_os_rethrottle(pk_os_throttle was) {
    THREAD_POWER_THROTTLING_STATE s = { THREAD_POWER_THROTTLING_CURRENT_VERSION, was.control, was.state };
    SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &s, sizeof s);
}

double pk_os_now(void) {
    static LARGE_INTEGER hz;
    LARGE_INTEGER t;
    if (!hz.QuadPart)
        QueryPerformanceFrequency(&hz);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)hz.QuadPart;
}

/* The bytes as written: no \r added before each \n on a pipe or a file,
 * where the C runtime's text mode would add one and a transcript compared
 * with tests/data's would differ; and UTF-8 to the console, which shows
 * v3's accents and Cyrillic in place of the code page's guesses. The
 * console keeps its code page past the process, so the one it had comes
 * back at exit, for the programs run in it next. */
static UINT console_cp;

static void console_restore(void) { SetConsoleOutputCP(console_cp); }

void pk_os_stdio(void) {
    _setmode(_fileno(stdout), _O_BINARY);
    _setmode(_fileno(stdin), _O_BINARY);
    console_cp = GetConsoleOutputCP();          /* 0 with no console */
    if (console_cp && console_cp != CP_UTF8 && SetConsoleOutputCP(CP_UTF8))
        atexit(console_restore);
}

#else /* the plain-C fallback: read the file, one core, the C11 clock */

const unsigned char *pk_map_file(const char *path, size_t *size, char *why, size_t whylen) {
    FILE *f = pk_os_fopen(path, "rb");
    if (!f) {
        snprintf(why, whylen, "%s", strerror(errno));
        return NULL;
    }
    long n = -1;
    if (fseek(f, 0, SEEK_END) == 0)
        n = ftell(f);
    if (n <= 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        snprintf(why, whylen, "cannot tell its size");
        return NULL;
    }
    /* 64 bytes in front: the aligned start, and room to find the block */
    unsigned char *raw = malloc((size_t)n + 64);
    if (!raw) {
        fclose(f);
        snprintf(why, whylen, "out of memory");
        return NULL;
    }
    unsigned char *p = raw + 64 - ((uintptr_t)raw & 63);
    p[-1] = (unsigned char)(p - raw);
    size_t got = fread(p, 1, (size_t)n, f);
    fclose(f);
    if (got != (size_t)n) {
        free(raw);
        snprintf(why, whylen, "read %zu of %ld bytes", got, n);
        return NULL;
    }
    *size = (size_t)n;
    return p;
}

void pk_unmap(const unsigned char *p, size_t size) {
    (void)size;
    if (p)
        free((void *)(p - p[-1]));
}

FILE *pk_os_temp(void) { return tmpfile(); }

int pk_os_cores(void) { return 1; }
int pk_os_fast_cores(void) { return 1; }
int pk_os_cores_but_slowest(void) { return 1; }
uint64_t pk_os_memory(void) { return 0; }
int pk_os_on_fast_cores(int (*fn)(void *, int, int), void *arg) { return fn(arg, 0, 1); }

double pk_os_now(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

void pk_os_stdio(void) {}
pk_os_throttle pk_os_unthrottle(void) { return (pk_os_throttle){ 0, 0, 0 }; }
void pk_os_rethrottle(pk_os_throttle was) { (void)was; }

#endif

/* -------------------------------------------------------- CPU features --- */

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>

#if defined(__linux__) && defined(__x86_64__)
#include <sys/syscall.h>
#include <unistd.h>

/* Linux keeps AMX's tile data off until a process asks for it
 * (ARCH_REQ_XCOMP_PERM for XFEATURE_XTILEDATA, 18), once, for all its
 * threads; asked before the pool starts, by the backend's choice. A
 * refusal is a no, and the next backend runs. */
static int amx_permitted(void) {
    static int answer = -1;
    if (answer < 0)
        answer = syscall(SYS_arch_prctl, 0x1023, 18) == 0;
    return answer;
}
#else
/* elsewhere XCR0's tile bits are the answer: Windows Server 2022 and 2025
 * hand a thread the tile data on its first use, unasked, and ran amx-int8
 * to ref's bits on a Sapphire Rapids (backend/avx2/CLIMB.md, 2026-10-24) */
static int amx_permitted(void) { return 1; }
#endif

/* CPUID's bits for each feature, and the register state the operating
 * system must have switched on (XCR0) for its instructions to run: YMM's
 * for AVX2's, and the mask and ZMM registers too for any EVEX instruction,
 * the 256-bit ones included, and the tile state for AMX's. A name not here
 * is a feature this file cannot vouch for, so the answer is no: the backend
 * that needs it is passed over for the next, where a yes would let it die
 * on its first instruction. */
static int cpu_has(const char *f) {
    unsigned a, b, c, d, xcr0 = 0;
    if (!__get_cpuid(1, &a, &b, &c, &d))
        return 0;
    const int fma = (c >> 12) & 1, osxsave = (c >> 27) & 1;
    if (osxsave) {
        unsigned lo, hi;
        __asm__ __volatile__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        xcr0 = lo;
    }
    const int ymm = (xcr0 & 0x6) == 0x6, zmm = (xcr0 & 0xe6) == 0xe6;
    const int tiles = (xcr0 & 0x60000) == 0x60000;
    unsigned b7 = 0, c7 = 0, d7 = 0, a71 = 0;
    if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) {
        b7 = b;
        c7 = c;
        d7 = d;
        if (a >= 1 && __get_cpuid_count(7, 1, &a, &b, &c, &d))
            a71 = a;
    }
    if (!strcmp(f, "fma"))
        return fma && ymm;
    if (!strcmp(f, "avx2"))
        return ((b7 >> 5) & 1) && ymm;
    if (!strcmp(f, "avxvnni"))
        return ((a71 >> 4) & 1) && ymm;
    if (!strcmp(f, "avx512f"))
        return ((b7 >> 16) & 1) && zmm;
    if (!strcmp(f, "avx512vnni"))
        return ((c7 >> 11) & 1) && zmm;
    if (!strcmp(f, "avx512vl"))
        return ((b7 >> 31) & 1) && zmm;
    if (!strcmp(f, "amx_tile"))
        return ((d7 >> 24) & 1) && tiles && amx_permitted();
    if (!strcmp(f, "amx_int8"))
        return ((d7 >> 25) & 1) && tiles && amx_permitted();
    return 0;
}

#elif defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
/* the kernel's bits (arch/arm64/include/uapi/asm/hwcap.h), for a C library
 * whose headers are older than the feature */
#ifndef AT_HWCAP2
#define AT_HWCAP2 26
#endif
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1 << 20)
#endif
#ifndef HWCAP_SVE
#define HWCAP_SVE (1 << 22)
#endif
#ifndef HWCAP2_SVEI8MM
#define HWCAP2_SVEI8MM (1 << 9)
#endif
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1 << 13)
#endif

static int cpu_has(const char *f) {
    if (!strcmp(f, "asimddp"))
        return (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
    if (!strcmp(f, "sve"))
        return (getauxval(AT_HWCAP) & HWCAP_SVE) != 0;
    if (!strcmp(f, "i8mm"))
        return (getauxval(AT_HWCAP2) & HWCAP2_I8MM) != 0;
    if (!strcmp(f, "svei8mm"))
        return (getauxval(AT_HWCAP2) & HWCAP2_SVEI8MM) != 0;
    return 0;
}

#elif (defined(__aarch64__) || defined(_M_ARM64)) && defined(PK_WINDOWS)
/* winnt.h's numbers (IsProcessorFeaturePresent on Microsoft Learn), for
 * headers older than the feature */
#ifndef PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE
#define PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE 43
#endif
#ifndef PF_ARM_SVE_INSTRUCTIONS_AVAILABLE
#define PF_ARM_SVE_INSTRUCTIONS_AVAILABLE 46
#endif
#ifndef PF_ARM_SVE_I8MM_INSTRUCTIONS_AVAILABLE
#define PF_ARM_SVE_I8MM_INSTRUCTIONS_AVAILABLE 57
#endif
#ifndef PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE
#define PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE 66
#endif

static int cpu_has(const char *f) {
    if (!strcmp(f, "asimddp"))
        return IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE) != 0;
    if (!strcmp(f, "sve"))
        return IsProcessorFeaturePresent(PF_ARM_SVE_INSTRUCTIONS_AVAILABLE) != 0;
    if (!strcmp(f, "i8mm"))
        return IsProcessorFeaturePresent(PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE) != 0;
    if (!strcmp(f, "svei8mm"))
        return IsProcessorFeaturePresent(PF_ARM_SVE_I8MM_INSTRUCTIONS_AVAILABLE) != 0;
    return 0;
}

#elif defined(__aarch64__) && defined(__APPLE__)

/* Every Mac's chip has the dot product, but not every iPhone's and iPad's:
 * Apple's clang defines __ARM_FEATURE_DOTPROD for -mcpu=apple-a13 and not
 * for apple-a12, and iPadOS 26 still runs on A12 iPads. The system names
 * each feature it has in hw.optional.arm (1 on the M4 Pro); one that does
 * not name it gets neon. I8MM (1 on the M4) puts neon-i8mm to its probe,
 * which keeps the M4 on neon-dp (backend/neon-dp/CLIMB.md, 2026-11-07).
 * "sme2" is SME2 with a streaming vector of 64 bytes, the length
 * backend/neon's SMOPA product is written for (the M4's, and the most the
 * system says a thread may have). */
static int cpu_has(const char *f) {
    const char *name = !strcmp(f, "asimddp") ? "hw.optional.arm.FEAT_DotProd"
                       : !strcmp(f, "i8mm")  ? "hw.optional.arm.FEAT_I8MM"
                       : !strcmp(f, "sme2")  ? "hw.optional.arm.FEAT_SME2"
                                             : NULL;
    int has = 0, svl = 0;
    size_t len = sizeof has, svl_len = sizeof svl;
    if (!name || sysctlbyname(name, &has, &len, NULL, 0) != 0 || !has)
        return 0;
    if (!strcmp(f, "sme2"))
        return sysctlbyname("hw.optional.arm.sme_max_svl_b", &svl, &svl_len, NULL, 0) == 0 && svl == 64;
    return 1;
}

#else /* elsewhere no feature can be asked for, and ref and neon need none */

static int cpu_has(const char *f) {
    (void)f;
    return 0;
}

#endif

const char *pk_os_cpu_lacks(const char *const *needs) {
    for (; *needs; needs++)
        if (!cpu_has(*needs))
            return *needs;
    return NULL;
}
