# backend/avx2 and avx2-vnni: the climb

Dated records. Append; do not rewrite old rows; rejected hypotheses stay.

# 2026-10-20: the board, the baseline, and what limits it

## The board

|              |                                                                                                                                                                                       |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| CPU          | Intel Core i9-12900HK (Alder Lake-H): 6 P-cores (Golden Cove, 2 threads each, CPUs 0-11, 4.9-5.0 GHz, 1.25 MB L2 each) + 8 E-cores (Gracemont, CPUs 12-19, 3.8 GHz, 2 MB L2 per four) |
| L3           | 24 MB, shared                                                                                                                                                                         |
| power        | PL1 = PL2 = 45 W (`/sys/class/powercap/intel-rapl:0`), governor powersave (HWP)                                                                                                       |
| OS, compiler | Ubuntu, kernel 7.0, gcc 15.2.0                                                                                                                                                        |
| flags        | avx2: `-O3 -mavx2 -mfma -std=c11 -ffp-contract=off`; avx2-vnni adds `-mavxvnni`                                                                                                       |
| bench        | `./pkito bench -t N --max-chunk 60 test.wav` (Silero's 60 s test.wav whole: T = 750 encoder frames), best of 5 per run; the spread is over 5 runs                                     |

## Baseline (main at b07c50d)

`x86bench.sh`: 5 runs of `pkito bench`, each best of 5.

| build     | threads | min   | median | max   |
| --------- | ------- | ----- | ------ | ----- |
| avx2-vnni | 1       | 5.460 | 5.512  | 5.597 |
| avx2-vnni | 6       | 1.652 | 1.656  | 1.658 |
| avx2      | 1       | 7.706 | 7.709  | 7.712 |
| avx2      | 6       | 2.259 | 2.260  | 2.261 |

So the spread is 0.4% at 6 threads and 2.5% at one (one core's turbo wanders
between 4.5 and 5.0 GHz). Profile (`make PROFILE=1`), avx2-vnni, one thread:
feed-forward 50.0%, q k v pos 15.5%, float attention 15.3%, conv pw1/pw2 9.3%,
attention out 3.4%, subsampling 2.1%, decoder 1.8%, the rest under 1.2% each.
At 6 threads every stage is ~3.3x faster than at one.

## What limits it

**Power, then instructions.** turbostat (PkgWatt, Bzy_MHz over the bench):

| threads | package | busy MHz | bench   |
| ------- | ------- | -------- | ------- |
| 1       | 44.1 W  | 4537     | 5.51 s  |
| 6       | 45.0 W  | 3081     | 1.655 s |
| 12      | 44.6 W  | 2734     | 1.862 s |

The package is at its 45 W limit with one thread already. Six threads run at
3.08 GHz, and more threads (hyperthreads, E-cores) only spread the same 45 W
thinner. perf stat (cpu_core cycles and instructions over the whole bench,
five runs):

| threads | core GHz | core instructions | atom instructions | IPC  |
| ------- | -------- | ----------------- | ----------------- | ---- |
| 1       | 4.94     | 727e9             | 0.15e9            | 5.30 |
| 6       | 3.07     | 729e9             | 0.06e9            | 4.88 |
| 12      |          | 916e9             | 355e9             |      |
| 20      |          | 834e9             | 551e9             |      |

At 12 and 20 threads the instruction count grows 74-90%: the pool's workers
spin between jobs, and on a power-capped chip a spinning core's watts are
taken from the working ones. On this board time is energy, and energy is
instructions: **the int8 product's instructions per MAC is the lever**, at
one thread and at six.

**The int8 product alone** (`tests/q8bench`, one thread, taskset to a P-core,
T = 750, blocks of 32):

| build     | 4096x1024    | 1024x4096 | 1024x1024 | decoder 2560x640, T 1 |
| --------- | ------------ | --------- | --------- | --------------------- |
| avx2-vnni | 113.4 GMAC/s | 112.2     | 113.6     | 19.3                  |
| avx2      | 73.3         | 73.7      | 73.4      | 47.6                  |

At ~4.9 GHz that is 23 MAC/cycle for VNNI against a peak of 64 (two
VPDPBUSD a cycle, 32 MACs each) and 15 for VPMADDUBSW, at IPC 5.05 and 4.55:
the core issues near its width and most of what it issues is not a multiply.
The VNNI inner loop gcc emits, per group of 4 inputs of an 8-row, 4-column
tile (perf annotate, objdump):

    vpbroadcastd x4   activations          (load port)
    vpxor x4          +128 on each         (ALU)
    vpdpbusd x4       the 128 MACs         (ALU p0/p1)
    vmovdqu x1        weights              (load port)
    vmovdqa x8        accumulators copied in and out of the loop (!)
    mov/lea/shl/add/cmp/jb x7

28 instructions for 128 MACs. The eight register copies are gcc keeping the
tile's accumulator array live across the k loop; the four XORs are the
activation offset applied per broadcast, where one XOR of the weight vector
would serve every column. And the decoder's T = 1 product runs at a sixth of
the encoder's rate on VNNI, a third of avx2's: a call of more than 64 rows
takes each half panel's block sums of the weights in a pass of its own, which
at one column is as much work as the product.

## H1, before the edit: VNNI with the offset on the weights

Put the +128 on the weights instead (XOR the weight vector once a group, for
every column of the tile) and take 128 x the block's sum of the _activations_
back off, which depends on the column and the block but not on the row: one
sum a column a block, taken once a call over T x n bytes, not over the
weights. That removes the weight-sum pass (the decoder at T = 1) and the
per-broadcast XOR. Write the tile with its accumulators unrolled so gcc keeps
them in registers, 16 rows (a whole panel, two vectors) by 3 columns: per
group 2 weight loads, 2 XORs, 3 broadcasts, 6 VPDPBUSD, 13 instructions for
192 MACs, in 15 of the 16 ymm registers. The bits cannot move (the integer
sums are exact either way). Predict q8bench 113 -> ~200 GMAC/s on the encoder
shapes, the decoder 19 -> 60+, and bench at 6 threads 1.656 -> ~1.25 s.

**H1, amended before measuring.** The column sums are taken per call, and a
call is a 64-row slice of the product (core/encoder.c's pk_gemm), so each
slice takes all T columns' sums again: at T 750 and 4096 inputs about 768K
instructions, ~15% of a slice's product, most of it the horizontal add of
each block's sum. The two offsets cost differently with the shape: the
weights' block sums are 1/T of the product, the activations' 1/rows. So two
paths: at T >= 16, the activations offset - XORed once a column block into a
thread-local copy, 192 KB, so that the inner loop has no XOR at all - and the
weights' block sums taken a panel at a time (1/cb of the product, 2% at 4096
inputs); below 16 columns (the decoder), the weights offset as H1 states,
with the column sums. Both on the 16-row, 3-column tile: per group 2 weight
loads, 3 broadcasts and 6 VPDPBUSD (11 instructions for 192 MACs) at T >= 16.

**H1, measured.** tests/kcheck: ref's bits on avx2 and avx2-vnni. q8bench,
one P-core, VNNI: 113.4 -> 142.4 GMAC/s on 4096x1024 (139.5 on 1024x4096,
142.5 on 1024x1024); the decoder's T = 1 product 19.3 -> 63.1 GMAC/s. Short
of the ~200 predicted, and objdump says why: gcc still copies all twelve
accumulators in and out of the inner loop (12 VMOVDQA a group) and spends 9
scalar instructions a group on the two addresses - 32 instructions for 192
MACs, 6 MAC an instruction, at IPC ~5 the 30 MAC/cycle measured.

## H2, before the edit: unroll the block

The k loop's trip count is a runtime qb, and gcc does not coalesce the
accumulators across a loop it cannot unroll. With blocks of 32 (every encoder
product), make the block's eight groups straight-line code at constant
offsets from one weight pointer and three activation pointers: no copies,
no per-group address arithmetic, 11 instructions a group. The decoder's
qb = n keeps the loop. Predict q8bench ~142 -> ~200 GMAC/s.

**H2, measured.** tests/kcheck: ref's bits (avx2-vnni; avx2 untouched).
q8bench, one P-core: 142.4 -> 228.8 GMAC/s on 4096x1024, 213.1 on 1024x4096,
228.7 on 1024x1024: about 47 MAC/cycle at ~4.85 GHz, 73% of VPDPBUSD's 64.
The decoder's qb = n path keeps its loop: 64.3. Kept. The engine:

| build     | threads | min   | median | max   | was (median) |
| --------- | ------- | ----- | ------ | ----- | ------------ |
| avx2-vnni | 1       | 3.359 | 3.419  | 3.447 | 5.512        |
| avx2-vnni | 6       | 1.056 | 1.057  | 1.062 | 1.656        |

-36% at six threads. The profile at six moves the float attention to 24.1%
of the run (257.6 ms), behind the feed-forward's 42.1% (449.3 ms).

## H3, before the edit: the VPMADDUBSW path, unrolled, |w| hoisted

The avx2 tile takes, per column and group, |x| (VPSIGNB x, x) and w sign(x)
(VPSIGNB w, x), then VPMADDUBSW, VPMADDWD and VPADDD: five ALU ops for 32
MACs, three of them a second VPSIGNB's worth of waste. Turn it around: |w|
(VPABSB) once a weight vector, for every column, and x sign(w) (VPSIGNB x, w)
a column - four ALU ops a column a group, one shared - and unroll the block
of 32 as H2 did (gcc is copying the accumulators here too). Golden Cove
issues VPSIGNB, VPMADDUBSW and VPMADDWD on ports 0 and 1 only, so a group's
ceiling is about 1.6 cycles a column, 20 MAC/cycle, from 15. Predict q8bench
avx2 73 -> ~90 GMAC/s, bench at six threads 2.26 -> ~1.9 s.

**H3, measured.** tests/kcheck: ref's bits, avx2 and avx2-vnni. q8bench, one
P-core, avx2: 73.3 -> 89.9 GMAC/s on 4096x1024 (90.2, 90.0 on the other two),
the decoder's T = 1 product 47.6 -> 52.1: 18.6 MAC/cycle against the ~20
that ports 0 and 1 allow it. As predicted. Kept. The engine:

| build | threads | min   | median | max   | was (median) |
| ----- | ------- | ----- | ------ | ----- | ------------ |
| avx2  | 1       | 6.544 | 6.640  | 6.711 | 7.709        |
| avx2  | 6       | 1.994 | 1.997  | 2.002 | 2.260        |

(A side effect worth writing down: with |w| as the unsigned factor a weight
of -128 multiplies correctly, VPABSB leaving it 0x80 = 128 unsigned, where
the old form's VPSIGNB w, x wrapped it. No converted file has one.)

## Threads (avx2-vnni after H3)

`pkito bench -t N`, best of 5, one run each; scheduler's placement unless
taskset is given:

| threads | where                                             | s         |
| ------- | ------------------------------------------------- | --------- |
| 4       |                                                   | 1.241     |
| 5       |                                                   | 1.188     |
| **6**   |                                                   | **1.062** |
| 6       | taskset one a P-core (0,2,4,6,8,10)               | 1.062     |
| 7       |                                                   | 1.206     |
| 8       |                                                   | 1.192     |
| 10      |                                                   | 1.223     |
| 12      |                                                   | 1.183     |
| 12      | taskset P-cores and their siblings (0-11)         | 1.110     |
| 14      | (the default: pk_os_cores(), every physical core) | 1.194     |
| 14      | taskset one a core, P and E                       | 1.191     |
| 20      |                                                   | 1.199     |
| 8       | taskset E-cores only (12-19)                      | 2.010     |

Six threads, one a P-core, is the best by 11-15%, and the default (14) is
12% slower than it. A seventh thread lands on an E-core or a sibling: it
takes power from the six (the package is at 45 W already), and an E-core's
item is two to three times a P-core's, so whenever it holds the last item of
a job - six hundred jobs a run - five P-cores wait for it. The M4 Pro said
the same with less to lose (`neon-dp`, 8 performance threads 0.512 s, 12
with the efficiency cores 0.523 s). **The default should be the physical
cores of the fastest kind**: on Linux the cores whose cpufreq maximum is
within 10% of the fastest's (6 here; every core on a Pi, whose cores are one
kind), on macOS hw.perflevel0.physicalcpu. H4.

**Slice size** (core/encoder.c's pk_gemm, rows a pool item), six threads,
three runs each: 32 rows 1.087-1.089 s, **64 rows 1.057-1.059**, 128 rows
1.146-1.148, 256 rows 1.166-1.169. Each call copies its column blocks'
activations (the XOR, H1) and takes its panels' weight sums - 3-5% of a
64-row slice in q8bench's sliced mode - so smaller is dearer; larger leaves
too few items for six threads (1024 rows in 128s is 8 items: a second round
of two). 64 stays.

## H4: the default thread count, the fastest kind of core (core/os.c)

pk_os_cores() counts the physical cores whose cpufreq maximum is within 10%
of the fastest's (sysfs; every core where cpufreq says nothing), and on macOS
hw.perflevel0.physicalcpu before hw.physicalcpu. Here it now answers 6 (the
P-cores at 4.9 and 5.0 GHz; the E-cores' 3.8 is 76% of the fastest), the M4
Pro 8 (its performance cores; 12 before). `pkito bench` with no -t, three
runs: 1.057, 1.062, 1.056 s, against 1.194 at the old default of 14: -11%.
A Pi's cores are one kind, so it keeps all four.

## The float attention and what is left (after H4, six threads)

Profile: feed-forward 42.2%, float attention 24.2%, q k v pos 13.3%, conv
pw1/pw2 7.9%, attention out 2.9%, subsampling 2.3%, mel 2.1% (serial),
decoder 1.7% (serial), quantize 1.6%, the rest under 1%. turbostat: 45.08 W,
busy 3042 MHz - the clock did not rise; the cap binds as before and the work
a cycle is what moved. The attention's float products alone (a throwaway
f32 bench, one P-core): scores 752 x 128 x 16 66.7 GMAC/s, positions 65.8,
context 128 x 750 x 16 67.9 - 13.8 MAC/cycle against the 16 that two FMA
ports allow, 87%. The int8 tile is at 47 against the ~51 that its per-block
float work allows (8 VPDPBUSD, a VCVTDQ2PS and a VFMADD an accumulator a
block on ports 0 and 1), 92%. Both are near what their arithmetic allows;
past here the gain is in how the work is spread.

## H5, before the edit: split each product by columns as well as rows

pk_gemm deals a product out in 64-row slices: 16 of them for every
1024-row matrix (q, k, v, o, pw2, both ff downs, pos - 60% of the int8 work
at T 750), which six threads take in 2.67 rounds, the last a third idle:
~11% of those jobs, ~5% of the run. Cut each slice's columns into chunks too,
enough that a job has at least four items a thread (and a chunk at least 48
columns): 16 x 3 = 48 items, 8 rounds, none short. Each call then copies
(H1's XOR) only its own columns, so the copying does not grow; the panels'
weight sums are taken once a call instead of once a slice, about 0.4% more.
Bit-exact by construction: every output is still one call's, with ref's
arithmetic. On four or eight threads 16 slices were already whole rounds,
so they should not move. Predict six threads 1.057 -> ~1.01 s.

**H5, measured.** The rule as written ("four items a thread") would have
chosen 32 items, which six threads also take with a third of the last round
idle; what matters is how full the last round is. So pk_gemm picks the
number of column chunks, 1 to 8 (chunks of whole 12-column tiles, at least
48 columns), whose last round is least idle: 16 slices x 3 chunks on six
threads, and 1 chunk wherever the slices are whole rounds already (four and
eight threads at 1024 rows, any count at 4096). `--json` output (text and
every token's time) identical at 1 and 6 threads and to main's build.

| build     | threads | min   | median | max   | was (median) |
| --------- | ------- | ----- | ------ | ----- | ------------ |
| avx2-vnni | 6       | 1.015 | 1.017  | 1.021 | 1.057        |
| avx2      | 6       | 1.890 | 1.891  | 1.937 | 1.997        |

and avx2-vnni at 1, 4 and 8 threads unchanged (3.39-3.41, 1.244-1.247,
1.200-1.203 s); at 5, 1.188 -> 1.113-1.117. Kept.

## H6 (rejected): the weights offset at every T

Would drop the activations' copy (H1) for an XOR of the two weight vectors a
group, which Golden Cove can issue on port 5, idle in this tile, and the
columns' sums. q8bench, one P-core, sliced as pk_gemm calls it: 205.1,
191.3, 204.7 GMAC/s against the copy's 221.2, 212.1, 221.3; whole matrices
223.2, 207.7, 222.4 against 229.5, 213.5, 229.3. The column sums' horizontal
adds cost more than the copy does. Rejected; the copy stays for T >= 16.

## (rejected on paper) VPMADDWD on sign-extended int16 for avx2

VPMADDWD multiplies 16-bit pairs with no saturation, so the activations
could be widened once a call and the weights a group (VPMOVSXBW, port 5) and
the sign trick dropped. Per group of four inputs and four columns that is 8
VPMADDWD (ports 0, 1), 2 VPMOVSXBW (5) and 8 VPADDD (0, 1, 5): 18 ALU uops on
three ports, 6 cycles, the same ~21 MAC/cycle as the VPMADDUBSW form's 17
uops (12 of them on ports 0 and 1). No gain to measure; not written.

## Where this climb ends (H1-H5 kept)

tests/kcheck: ref's bits on avx2 and avx2-vnni. `--json` output (text and
token times, test.wav whole) and the default 30 s chunked text are main's,
byte for byte, from both builds. pkito bench, test.wav whole, 5 runs:

| build     | threads | before (median)    | after (min / median / max) |
| --------- | ------- | ------------------ | -------------------------- |
| avx2-vnni | 1       | 5.512              | 3.375 / 3.420 / 3.470      |
| avx2-vnni | 6       | 1.656              | 1.014 / 1.018 / 1.021      |
| avx2-vnni | default | 1.194 (14 threads) | 1.018 (6: H4)              |
| avx2      | 1       | 7.709              | 6.762 / 6.766 / 6.798      |
| avx2      | 6       | 2.260              | 1.891 / 1.896 / 1.938      |

The int8 product alone (q8bench, one P-core at ~4.85 GHz, encoder shapes):
avx2-vnni 113 -> 229 GMAC/s (23 -> 47 MAC/cycle, 92% of what its per-block
float work allows), avx2 73 -> 90 (15 -> 18.6, ~93% of its ports' 20). The
profile at six threads, avx2-vnni: feed-forward 42.3%, float attention 25.2%
(its products at 87% of the FMA ports' rate), q k v pos 12.6%, conv 7.5%,
attention out 2.8%, subsampling 2.4%, mel 2.2% and decoder 1.8% (both on one
thread), quantize 1.7%.

Left for core/, measured but not changed here: the mel (22 ms of 1018 at six
threads) runs on the calling thread while five wait, and could be split by
frames; the attention's repack is one item a head, 8 items for 6 threads.
Each would be 1-2%.

## 2026-10-20 - threads again, on today's tree; and a Core 3 304 on Windows

The finding above, that the P-cores alone beat every core, no longer
holds. `./pkito bench --max-chunk 60` (the minute whole), tree 78c27e1,
avx2-vnni, the same 12900HK, two passes over the counts in turn (each
count's best of five):

| threads | 6     | 8     | 10    | 12    | 14    | 16    | 18    | 20    |
| ------- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| pass 1  | 0.965 | 1.147 | 0.925 | 0.958 | 0.910 | 1.119 | 1.103 | 0.926 |
| pass 2  | 0.959 | 1.140 | 0.923 | 0.958 | 0.906 | 1.115 | 1.101 | 0.913 |

(10 and 12 are from three passes on b05af83, whose other counts were
within 10 ms of these.) Every core, 14, is the fastest; 8, 16 and 18 are the
slowest by 20%, the same in every pass. A new machine makes the case
plainer: an Intel Core 3 304 (Wildcat Lake: one Cougar Cove P-core, four
Darkmont E-cores, gcc's -march=native is pantherlake, AVX-VNNI and
AVX-VNNI-INT8), Windows 11, built with MSYS2's UCRT64 gcc 16.2:

| threads   | 1 (P)        | 2     | 3     | 4            | 5 (every core) |
| --------- | ------------ | ----- | ----- | ------------ | -------------- |
| best of 5 | 5.019, 5.193 | 3.159 | 2.090 | 1.801, 1.877 | 1.387, 1.409   |

The rule that chose the fast kind alone gave the 304 one thread, at a
quarter of its speed. core/os.c now takes one thread a physical core of
every kind: the 12900HK's default 14 runs the minute in 0.909-0.921 s
whole and 0.828-0.829 s in 30 s chunks (from 0.960 and 0.861 on 6), the
304's default 5 in 1.392-1.405 s and 1.290-1.312 s. check-c passes on
both, Windows included (every kernel ref's bits, both transcripts byte for
byte).

Not adopted, measured on the 304: workers pinned one a core (pinfer's
pool, core/pool.c and core/SCHED.md there, pins worker k to the k-th
fastest core and deals each a share of what is left by its measured
speed). A scratch build here pinned the calling thread to the P-core (cpu
0, EfficiencyClass 1) and worker k to cpu k, the E-cores, with
SetThreadAffinityMask; three interleaved passes, five threads: the minute
whole 1.408, 1.394, 1.393 s pinned against 1.419, 1.438, 1.401 unpinned;
30 s chunks 1.289, 1.436, 1.296 against 1.299, 1.306, 1.303. About 1%,
inside the spread, so the pool keeps its plain counter.

## 2026-10-20 - a Ryzen 9 9950X: the EVEX VPDPBUSD runs, and both encodings agree

Measured by another session on Peter's Ryzen 9 9950X (Zen 5, 16 cores, 32
threads, AVX-VNNI and AVX512-VNNI both), Linux under WSL2, gcc 15.2, tree
719ff08, with no other load (1-minute load under 2). WSL2 shows the real
topology, so the default is 16 threads. check-c passed on all three builds:
every kernel ref's bits (kcheck, 1525 cases), both transcripts of test.wav
byte for byte. The second build is AVX512-VNNI's EVEX VPDPBUSD at 256
bits (`BFLAGS="-mavx2 -mfma -mavx512vnni -mavx512vl"`; every one of
kernels.o's 219 VPDPBUSDs 62-prefixed), the encoding that had not run
before.

| build                                  | default (16) whole | -t 1  | -t 8  | -t 32 | 30 s chunks | q8bench, 1 thread (ff up / down / att q) |
| -------------------------------------- | ------------------ | ----- | ----- | ----- | ----------- | ---------------------------------------- |
| avx2-vnni, VEX (the Makefile's choice) | 0.328 s            | 2.656 | 0.380 | 0.355 | 0.310       | 257.4 / 252.0 / 260.5 GMAC/s             |
| avx2-vnni, EVEX                        | 0.332              | 2.628 | 0.379 | 0.319 | 0.303       | 260.0 / 256.3 / 265.2                    |
| avx2                                   | 0.615              | 4.817 | 0.681 | 0.551 | 0.604       | 117.9 / 118.1 / 119.3                    |

The two encodings are level within 1-2%, inside the spread (a recheck of
the VEX build's default gave 0.334 and 0.333; -t 32 wanders 0.350-0.374).
VNNI over avx2 is 1.85x end to end and 2.2x in the product alone.

The same machine under native Windows, cross-built with Ubuntu's mingw-w64
gcc 13 (msvcrt, winpthreads, static): check-c passed with every line the
same; 16 threads 0.298-0.303 s whole and 0.294 s in 30 s chunks, about 10%
faster than under WSL2. That toolchain's msvcrt printf did not know %zu (46
-Wformat warnings), so the Makefile's Windows branch now defines
\_\_USE_MINGW_ANSI_STDIO; under MSYS2's UCRT64 the output is the same bytes
with it (check-c on the Core 3 304).

## 2026-10-20 - one binary for the family: the backend picked at run time

A build now holds avx2-vnni, avx512-vnni and avx2 (and ref), each compiled
with its own instruction set, the rest of the tree with x86-64's baseline,
and backend/kernels.c runs the first the CPU can (CLAUDE.md, 4). The core
lost -mavx2 -mfma and nothing measured: the 12900HK picks avx2-vnni and
runs the minute whole in 0.909-0.912 s and in 30 s chunks in 0.829-0.830
(0.909-0.921 and 0.828-0.829 before), and `PKITO_KERNELS=avx2` 1.676 s
(1.682 as a build of its own); the Core 3 304, Windows, 1.393-1.402 and
1.307-1.313 (1.392-1.405, 1.290-1.312). kcheck tests every backend the CPU
can run and skips the rest with a line: avx512-vnni on both.

## 2026-10-20 - 74b5f78's portable builds on a Zen 4 and a Zen 5

Measured by another session on Peter's machines, idle, the v2 model,
best of five; the binaries built here (sha256 checked): pkito.exe on the
Core 3 304 with MSYS2's UCRT64 gcc 16.2, the Linux one on the 12900HK with
gcc 15.2.

A Ryzen 7 PRO 8840HS (Zen 4: AVX512-VNNI, no AVX-VNNI), Windows 11, 8
threads, the exe with no PKITO_KERNELS: it runs avx512-vnni, the minute
whole 0.607 s and in 30 s chunks 0.537 s, and writes test.wav's v3
transcript byte for byte. `PKITO_KERNELS=avx2-vnni` is refused, exit 1;
`PKITO_KERNELS=avx2` 1.196 and 1.120 s. The AVX-VNNI build of 719ff08 died
there on its first VPDPBUSD.

A Ryzen 9 9950X (Zen 5, both encodings), 16 threads, whole and in chunks:

|                        | avx2-vnni (picked) | avx512-vnni  | avx2         |
| ---------------------- | ------------------ | ------------ | ------------ |
| Windows, the exe       | 0.283, 0.235 s     | 0.282, 0.241 | 0.524, 0.498 |
| WSL2, the Linux binary | 0.323, 0.296       | 0.322, 0.283 | 0.595, 0.552 |

Both write the v3 transcript byte for byte; built from source there,
check-c passes with all three backends in kcheck. The two encodings stay
level. The UCRT64 gcc 16.2 exe beats 719ff08's cross-built gcc 13 one by
about 20% natively (0.235 against 0.291 s in chunks).

## 2026-10-20 - pkito is now pktito

The project took its intended name, pktito (a little parakeet): the
binary, library, header, converter and PKTITO_KERNELS. The records above
keep the name they were written under.

## 2026-10-21 - a non-finite quantizer block is zero

The check neon-dp/CLIMB.md describes, in this backend's k_quantize: an
unordered compare and an OR beside each max of the block's maximum, and a
zero block when either finds a NaN or an infinity. kcheck's non-finite
case and the rest, 1,663 cases, are ref's bits on avx2 and avx2-vnni (the
12900HK).

On the 12900HK, avx2-vnni, 14 threads, test.wav's minute whole, best of
five, main and the check in five interleaved rounds: 0.829 to 0.835 s
before, 0.831 to 0.834 s with it, inside the spread. A PROFILE=1 build
puts the quantize stage at 43.8 to 44.0 ms a run before and 44.8 to 44.9 ms
with the check, three rounds each: about 1 ms, 0.1% of the run.

## 2026-10-22 - the resampler as a kernel, eight blocks a vector (hypothesis)

core/resample.c's dot products ran in core, at x86's baseline: since
ec448c8 each fused multiply-add of them is pk_fmaf_soft, one chain an
output, about 34 taps a phase from 44.1 kHz and 38 from 48. `pktito bench`
on test.wav resampled, its resample line (new, best of five), three
rounds on the 12900HK: 76.6 to 76.7 ms at 44.1 kHz, 85.5 to 85.6 ms at 48
(glibc's fmaf, before ec448c8, about 36 ms at 44.1).

As a kernel, pk_k_resample, a vector holds eight consecutive blocks at
the same phase: the tap broadcast to the eight, and their inputs, orig
floats apart, one VGATHERDPS. Each lane's FMAs are the scalar chain's,
so the bits are ref's. The gather, about one in five cycles on Golden
Cove, bounds a step of eight taps: 34 taps for each of 120,000 groups of
eight outputs a minute, about 20 M cycles, 4 to 5 ms at 44.1 kHz. A
refill's blocks that make no eight run one at a time on the FMA
instruction, and the history buffer grows to about 32 blocks a refill so
that they are few. Kept if kcheck's resample cases are ref's bits and
the line falls past its spread.

Result, kept: kcheck's 114 resample cases (1,777 in all) are ref's bits on
avx2 and avx2-vnni, and check-c passes, on the 12900HK. The resample line,
three rounds: 4.4 to 4.5 ms at 44.1 kHz (76.6 to 76.7 before), 4.1 to 4.3
ms at 48 (85.5 to 85.6), 17 and 20 times, inside the gather's 4 to 5 ms;
the transcription's 0.83 s as it was. On the M4, the VAD's probabilities
and both transcripts of test.wav at 44.1 and 48 kHz are the bytes of the
tree before, under neon-dp and under ref.

## 2026-10-22 - the E-cores' share (a measurement)

The 12900HK as above, Ubuntu 26.04, kernel 7.0.0-38, GCC 15.2. Tree
57d6ccb. `./pktito bench` on test.wav in its default 30 s chunks (three),
best of five, load 0.00; backend avx2-vnni.

| threads                                     | on                               | best          | real time  |
| ------------------------------------------- | -------------------------------- | ------------- | ---------- |
| 14, the default (a core of every kind each) | any                              | 0.836-0.839 s | 71.5-71.8x |
| 20                                          | any                              | 0.912 s       | 65.8x      |
| 12                                          | any                              | 0.888 s       | 67.5x      |
| 8                                           | any                              | 1.050 s       | 57.2x      |
| 6                                           | any                              | 0.867 s       | 69.2x      |
| 12                                          | the P-cores, CPUs 0-11 (taskset) | 0.860 s       | 69.8x      |
| 6                                           | the P-cores                      | 0.864 s       | 69.5x      |
| 8                                           | the E-cores, CPUs 12-19          | 1.772 s       | 33.9x      |

The default is still the fastest here, but by 3% over the P-cores alone,
where the eight E-cores alone do half their work (33.9x against 69.5x): a
share in proportion to each core's speed would make up to 103x. The GB10
loses far more to the same dealing (backend/neon-dp/CLIMB.md, the same
date).

## 2026-10-24 - avx512-vnni's int8 product in zmm (hypothesis)

The avx512-vnni build is avx2-vnni with VPDPBUSD in its EVEX encoding at
256 bits: the tile is AVX2's, 16 rows in two ymm by up to three columns,
sized for 16 registers (15 in use). AVX-512 has twice the width and twice
the registers, and nothing uses either.

A panel of 16 rows is exactly one zmm of int32 sums, and a group of four
inputs for those rows exactly the 64 weight bytes one zmm load takes. So
in zmm a group is one load and, for each column, one VPDPBUSD with the
column's four activation bytes as an embedded {1to16} broadcast, where
the ymm tile takes two loads and two VPDPBUSDs a column. With 32
registers the tile can hold NC columns at two zmm each (the block's
integer sums and the float chain) beside the weight vector: NC up to 8,
so the weights a load brings are used by up to eight columns, not three.

What it should do, by core:

- Zen 5 (the 9950X here; c8a's EPYC 9R45) executes 512-bit VPDPBUSD at
  full width. The ymm tile ran 257-265 GMAC/s on one 9950X core (above,
  2026-10-20), about 46 MAC a cycle against 64 for two ymm VPDPBUSD a
  cycle; zmm doubles the ceiling. The int8 product is about three
  quarters of a run (the 12900HK profile above: feed-forward, q k v pos,
  conv pw, attention out), so q8bench up to 1.7x and `pktito bench` 20
  to 35% faster.
- Zen 4 (c7a's EPYC 9R14, the 8840HS) splits a zmm operation into two
  256-bit halves: the same MACs a cycle, fewer instructions and loads.
  Level, or a few percent.
- Sapphire and Granite Rapids (c7i, c8i): 512-bit integer multiplies on
  two ports where they have the second FMA unit, with a lower clock under
  heavy 512-bit work. Unknown; measured, not guessed.
- Ice Lake (c6i): the largest 512-bit clock penalty of these. Unknown.

Bits: every lane's int32 sums are exact integers over the same blocks,
and each block goes into its lane's float chain by the same fused
multiply-add, scale, bias and add as ref's: kcheck must be ref's bits.
The avx512-vnni backend's needs gain avx512f (CPUID 7.0 EBX bit 16 with
the ZMM state; core/os.c answers 1 for a name it doesn't know, so it has
to learn this one).

Kept if kcheck and check-c pass and q8bench and `pktito bench` move past
their spread on the 9950X. If they do, it is measured on c8a, c7a, c8i,
c7i and c6i (AliceBench, the c8a.xlarge-class sizes), and avx512-vnni goes
ahead of avx2-vnni in backend/kernels.c's order only if no CPU with both
runs slower on it.

## 2026-10-24 - the int8 product on AMX (hypothesis)

Sapphire Rapids and Granite Rapids (c7i, c8i) have AMX: eight tile
registers of up to 16 rows of 64 bytes, and TDPBSSD, which multiplies a
tile of signed bytes by another into a tile of exact int32 sums. The
AliceBench sweep (2026-10-23) put these Xeons at about 14x a core against
Zen 5's 19x, on VPDPBUSD at about 60 MAC a cycle a core.

The file's layout is already AMX's. TDPBSSD's B operand is K/4 rows of 64
bytes, each four inputs for 16 outputs: a panel's group. So a block of 32
inputs of one panel, 512 contiguous bytes, is a B tile of 8 rows as it
lies in the file. A is 16 columns' 32 bytes of the block, rows n apart in
the activations, and C is 16 columns by the panel's 16 rows. Signed by
signed, so no +128 offset and no correction.

Bits: each block's C is its exact integer sums. Stored to L1 and read back
a column at a time, each goes into that column's float chain by the same
convert and fused multiply-add as the zmm tile's: ref's chain, lane for
lane. Columns past the last whole 16, and products of fewer than 16
columns (the decoder), take the zmm tile.

What it should do: a block of one panel by 16 columns is 8,192 MACs. If
TDPBSSD at K = 32 takes 16 cycles (a row of A a cycle), that is 512 MAC a
cycle against the zmm tile's 60. The float side is then the limit: 16
loads, 16 converts and 16 FMAs a block, about 16 cycles on two ports,
level with the tile. So the product 3 to 4x on one core, and `pktito
bench` 50 to 100% faster on c7i and c8i, if the store, reload and
convert overlap the next block's TDPBSSD (two C tiles, alternating).

Built as a fourth variant of this file, backend/amx-int8: the avx512-vnni
build with -mamx-tile -mamx-int8, needing avx512f, avx512vnni, avx512vl,
amx_tile and amx_int8. core/os.c learns the last two (CPUID 7.0 EDX bits
24 and 25, XCR0 bits 17 and 18) and, on Linux, asks once a process for
the tile data (ARCH_REQ_XCOMP_PERM): refused, the answer is no and
avx512-vnni runs. Each thread loads the tile configuration once.

Kept if kcheck and check-c are ref's bits on a c7i and the bench moves past
its spread there and on a c8i; it goes first in the order only where it
wins.

## 2026-10-24 - avx512-vnni's int8 product in zmm (result: kept)

The zmm tile as the hypothesis above has it: a panel one register, a
group one load and one VPDPBUSD a column, up to PK_Q8_NC columns (8) a
tile. kcheck, 1777 cases, ref's bits on avx2, avx2-vnni and avx512-vnni,
and check-c passes, on the 9950X (gcc 15.2); test.wav's v2 and v3 through
avx512-vnni are ref's, there and natively on Windows (MSYS2 gcc 16.2).

Measured on EC2, us-east-1, each instance fresh, Ubuntu 24.04, binaries
built here: main (a331da1) against this tree, interleaved, three rounds
of `pktito bench` on test.wav (best of five each, the default threads),
then q8bench on one thread. Every transcript of every build and backend,
38 files, ref's bytes. avx512-vnni's medians:

| instance    | CPU                          | threads | main   | zmm    |      | zmm over avx2-vnni |
| ----------- | ---------------------------- | ------- | ------ | ------ | ---- | ------------------ |
| c8a.xlarge  | EPYC 9R45, Zen 5             | 4       | 82.5x  | 119.1x | +44% | +47%               |
| c8a.4xlarge | EPYC 9R45, Zen 5             | 16      | 226.1x | 287.8x | +27% | +29%               |
| c7i.xlarge  | Xeon 8488C, Sapphire Rapids  | 2       | 25.7x  | 32.8x  | +28% | +28%               |
| c8i.xlarge  | Xeon 6975P-C, Granite Rapids | 2       | 29.6x  | 35.4x  | +20% | +20%               |
| c8i.4xlarge | Xeon 6975P-C, Granite Rapids | 8       | 108.6x | 126.2x | +16% | +18%               |
| c7a.xlarge  | EPYC 9R14, Zen 4             | 4       | 63.6x  | 67.6x  | +6%  | (none)             |
| c6i.xlarge  | Xeon 8375C, Ice Lake         | 2       | 24.1x  | 23.6x  | -2%  | (none)             |

q8bench, feed-forward up, one thread, GMAC/s, main and zmm: Zen 5 224 and
394, Sapphire Rapids 152 and 212, Granite Rapids 167 and 227, Zen 4 178
and 195, Ice Lake 137 and 131. The ranges: within 1% but on the 16-thread
c8a (main 221-232, zmm 278-290) and c8i.4xlarge (zmm 121-131).

The tile's width, swept on four of them (the same method; PK_Q8_NC 4, 6, 8
and 12, medians):

|            | main | 4     | 6     | 8     | 12    |
| ---------- | ---- | ----- | ----- | ----- | ----- |
| c8a.xlarge | 82.1 | 116.1 | 116.8 | 118.4 | 108.5 |
| c7a.xlarge | 63.6 | 67.3  | 67.0  | 67.9  | 55.3  |
| c8i.xlarge | 29.7 | 34.3  | 35.1  | 35.2  | 33.6  |
| c6i.xlarge | 23.4 | 21.5  | 22.0  | 22.2  | 19.7  |

Eight is best or level everywhere; twelve spills. Ice Lake is the one
loss, and not the tile's: its product is faster in zmm at eight columns
on one thread (164 GMAC/s against main's 137), and the whole run on two
threads slower by 2 to 6% (this sweep's spread there is the widest, 22.1
to 27.8), which is its clock under 512-bit work slowing the rest of the
run. No narrower tile removes it; a ymm product chosen for Ice Lake by
model would be the model list CLAUDE.md, 4, rules out. Kept, with Ice
Lake's 2 to 6% as its cost; Ice Lake has no other VNNI to fall back to.

## 2026-10-24 - the int8 product on AMX (result: kept, first in the order)

As the hypothesis above has it, two C tiles in turn: block b's TDPBSSD
runs while block b-1's sums go to L1 and into the float chains, 16 columns
at a time with every panel of pk_gemm's slice under them. kcheck, 1777
cases, ref's bits on amx-int8, and check-c passes, on a c7i (Xeon 8488C,
gcc 13.3 on Ubuntu 24.04); every transcript below is ref's bytes, through
either backend.

The loop's shape, on a c7i.large (one core, two threads), `pktito bench`
on test.wav: avx512-vnni's zmm 19.1 to 19.7x; two C tiles 27.6 to 27.7x;
four C tiles in turn, to wait out more of TDPBSSD's latency, 27.1 to
27.3x, the two interleaved in one sitting (an earlier sitting had four
tiles at 30.4 to 30.9x and two at 28.3x, which the interleaved rounds did
not reproduce; the box was slower by about 3% across the board by then);
panels outer, 26.6 to 27.5x; the columns cut into blocks of 64, 28.0 to
28.9x. Two tiles, columns outer: the simplest, and level or ahead.

Measured on EC2, us-east-1, each instance fresh, Ubuntu 24.04, one binary
built here holding both backends: three interleaved rounds of `pktito
bench` on test.wav (best of five each, the default threads), then
q8bench on one thread, the 1024 x 1024 attention product at T 750, whole
and in pk_gemm's 64-row slices:

| instance    | CPU                          | threads | avx512-vnni | amx-int8 |      | q8bench, whole | in slices  |
| ----------- | ---------------------------- | ------- | ----------- | -------- | ---- | -------------- | ---------- |
| c7i.xlarge  | Xeon 8488C, Sapphire Rapids  | 2       | 37.7x       | 46.8x    | +24% | 250 to 429     | 236 to 343 |
| c8i.xlarge  | Xeon 6975P-C, Granite Rapids | 2       | 35.2x       | 44.0x    | +25% | 223 to 351     | 207 to 296 |
| c8i.4xlarge | Xeon 6975P-C, Granite Rapids | 8       | 135.6x      | 168.9x   | +25% | 253 to 448     | 226 to 370 |

(medians; every round within 1% of its median; q8bench in GMAC/s.)

Short of the hypothesis: the product 1.5 to 1.7x, not 3 to 4x, and the
run 25%, not 50 to 100%. 429 GMAC/s at about 3 GHz is some 57 cycles a
block of 8,192 MACs, where the hypothesis counted 16 for TDPBSSD and 16
for the float side overlapping it. Where the other 25 go - A's 16 rows
loaded n bytes apart, C's kilobyte stored and read back, the chain's
dependence through f - is the next climb's question, not answered here.
Kept: 24 to 25% on both Xeons with AMX, past a spread under 1%, and the
order puts amx-int8 first. Not measured on Windows, which builds it
(MSYS2's gcc has -mamx-int8) and has no such CPU here: amx_permitted
asks only Linux, and on Windows the tiles' XCR0 bits are the whole check,
which a Windows Xeon should confirm before the order is trusted there.

## 2026-10-24 - the zmm product on the 9950X (a measurement)

The Ryzen 9 9950X under Windows 11, MSYS2's gcc 16.2, main (a331da1)
against f0232d2, three interleaved rounds of `pktito bench` on test.wav,
16 threads, run twice (the second after another job's build had shared
the first); medians of the second, seconds whole and in 30 s chunks:

|             | main         | f0232d2             |
| ----------- | ------------ | ------------------- |
| avx512-vnni | 0.288, 0.274 | 0.228, 0.217 (+26%) |
| avx2-vnni   | 0.287, 0.283 | 0.292, 0.274        |
| avx2        | 0.546, 0.541 | 0.534, 0.529        |

The first run agreed within 3%. avx2-vnni and avx2 are the same code in
both and move within their spread (200 to 224x across rounds); the zmm
product is the one change, ref's bits from every build and backend.

## 2026-10-24 - amx-int8 on Windows (a measurement)

The AMX result above left Windows unmeasured: amx_permitted asks only
Linux, and elsewhere XCR0's tile bits decide. EC2 c7i.large (Xeon 8488C,
one core, two threads), fresh, Windows Server 2025 (10.0.26100) and 2022
(10.0.20348), the engine at ae34ec1 built on the 9950X with MSYS2's gcc
16.2 (UCRT and KERNEL32 only), run from user data: kcheck, 1770 cases,
ref's bits on amx-int8, avx512-vnni, avx2-vnni and avx2, on both; pktito
picks amx-int8 itself, and test.wav's v2 through it, forced to amx-int8
and forced to avx512-vnni, is ref's bytes. Windows hands a thread the
tile data on its first use without being asked, as XCR0 says it will.

`pktito bench` on test.wav, one thread (Windows counts the one core), two
interleaved rounds: Server 2025, amx-int8 21.1x and 21.1x against
avx512-vnni's 17.7x and 17.8x; Server 2022, 21.2x and 21.2x against
17.5x and 17.6x: 19 to 21% on both. q8bench, three repetitions in 64-row
slices, Server 2022: feed-forward up 212 to 275 GMAC/s, down 191 to 265,
attention q 214 to 268. On Server 2025 the same run put ff up at 159 to
273 and the other two level (155 to 162, 181 to 176); not repeated, and
its bench, the longer measure, moved as 2022's did.

## 2026-10-24 - the program is pktito-c (a note)

The command-line program the Makefile builds, `./pktito` in the rows
above, is `./pktito-c` from here on, so that it is not taken for the
app, pktito; the same program, the same output. The rows above keep the
name they were measured under.

## 2026-10-24 - AMX: where a block's 57 cycles go, and a pipelined loop (hypothesis)

The amx-int8 result above left 25 of some 57 cycles a block unexplained.
Measured on the c7i.large (Xeon 8488C), with standalone loops of one
instruction kind under `perf stat` (cycles, exe.amx_busy,
uops_dispatched.port\_\*), all data in L1:

- TDPBSSD takes 16 cycles at K = 64, 32 or 16 alike (exe.amx_busy 16.0 an
  instruction), and 16 back to back on one C tile: a block of 32 inputs
  is half the unit's peak, 512 MAC a cycle, and the dependence through C
  costs nothing. At M = 8 or 12 rows it takes 8 or 12.
- TILELOADD of A (16 rows of 32 bytes, n apart) takes 9.5 cycles alone,
  of B (8 rows of 64) 6.8, the two together 20 a block.
- TILESTORED of C takes 17 cycles and 43 uops: 16 store-address, 16
  store-data and 19 on port 5.
- Beside a TDPBSSD, 32 zmm FMAs or converts take 32 cycles, not 16: the
  unit leaves one 512-bit FP port. 32 ymm FMAs and 32 zmm integer adds take
  16, as without it. In the kernel's loop every convert and FMA is
  dispatched to port 0 (32 a block); port 5 is the tile store's.

So a block's convert and FMA, 32 on port 0, set a floor near 36 cycles
(32 and the tile instructions' 4 there), and the loop as it stands runs
57: it stores each block's C right after its TDPBSSD, so the store waits
out the product and the next block's tile loads wait behind the store
(a TDPBSSD and a store of its own C, 29 cycles a pair; of the C before it,
19). The block loop alone, data in L1, one panel: 57.5 cycles a block;
with B from L2 (four panels in turn) 61.8; the feed-forward's down shape
(n 4096) 70.0.

The change: a software pipeline over the blocks. Step b loads block b's A
and B into one of two tile pairs (0 and 1, 4 and 5), multiplies into one
of two C tiles, stores block b-1's C (its product issued a step before),
and runs block b-3's chains from a ring of four buffers. The same loop in
the standalone test: 45.7, 48.9 and 62.0 cycles a block (chains two blocks
behind: 49.0, 53.3, 65.5; four: 45.3, 48.8, 66.4). Predicted: q8bench in
slices of 64 on the c7i.large from 391 to about 480 GMAC/s on the
attention's shape and from 344 to about 380 on the feed-forward's down;
`pktito bench`, whose int8 products are 64% of a run there (PROFILE=1,
26.5x on one thread), 10 to 12% faster. The bits are untouched: each
block's sums go into the chains in block order, as now.

## 2026-10-24 - AMX's pipelined loop (result: kept)

The pipeline as the hypothesis above has it, chains three blocks behind,
with two things the first build showed. gcc 15 keeps an array of the 16
chains on the stack, a load and a store more a column a block; it did so
with main's loop too, which gcc 13 keeps in registers: so the chains are
16 named variables. And with nb a variable the 16 scales' offsets m nb
take as many registers, some of them moved through xmm; so the steady
state is four steps a turn (every tile and buffer a constant), and nb a
constant for the encoder's 32 and 128, a variable for other multiples of 4. Blocks that are no multiple of 4 (none of the model's) take the zmm
tile.

kcheck, 1777 cases, ref's bits on amx-int8, avx512-vnni, avx2-vnni and
avx2 and check-c passes, on the c7i.large (gcc 13.3) and, without AMX, on
the 9950X (gcc 15.2); test.wav's v2 and v3 through amx-int8 are ref's
bytes from both compilers' builds.

On the c7i.large, one sitting, main (ae34ec1) and this tree each built
there with gcc 13.3 and here with gcc 15.2, three interleaved rounds of
q8bench in slices of 64 (GMAC/s: feed-forward up, down, attention) and
then of `pktito bench` on test.wav (one thread, best of five):

|              | q8bench, medians               | bench                    |
| ------------ | ------------------------------ | ------------------------ |
| main, gcc 13 | 363, 348, 381                  | 24.8, 26.0, 25.8x        |
| this, gcc 13 | 443, 420, 459 (+22, +21, +20%) | 28.9, 28.9, 28.5x (+12%) |
| main, gcc 15 | 306, 297, 299                  | 22.8, 22.9, 22.7x        |
| this, gcc 15 | 471, 429, 458 (+54, +44, +53%) | 28.3, 28.5, 28.6x (+25%) |

The rounds' ranges: main gcc 13 q8bench 359-384, 347-353, 369-387; this
gcc 13 429-449, 405-430, 421-478; the bench ranges as listed. Past the
spread everywhere. The prediction was the attention's shape to about 480
and the down to about 380, and the run 10 to 12%: the attention's shape
fell short (459), the down did better (420), and the run moved 12%. The
EC2 rows of the entry before were gcc 15 builds, the spilling loop.

nb a variable for every shape against the constants, the same sitting,
gcc 13: q8bench 375-414, 376-388, 386-416 against 445-470, 417-424,
448-464; bench 26.7 to 26.9x against 28.5 to 28.8x. Kept, the constants
with it.

The floor is still the port: 32 converts and FMAs a block on port 0
beside the tile store's 19 uops on port 5, near 36 cycles a block on L1
data, where the loop now runs 46 (49 with B from L2, 62 on the down
shape, whose 16 rows of A, 4096 bytes apart, fall in one L1 set).

## 2026-10-24 - AMX: the down shape's A copied off one L1 set (hypothesis)

At n = 4096 (the feed-forward's down product, a third of the encoder's
int8 MACs) a tile's 16 rows of A are 4096 bytes apart: all in one set of
the 12-way L1, which each TILELOADD thrashes, so every row comes from L2
on both blocks that share its line. The pipelined loop alone, data as in
q8bench's slices (four panels of B in turn): 61.9 cycles a block at a
stride of 4096, 53.5 at 4160.

The change: for n = 4096, each group of 16 columns' activations copied
first into a thread's buffer 4160 bytes a row (66.5 KB), and the panels'
tiles loaded from there. The copy is 1024 loads and stores a group, about
4% of the four panels' work in a 64-row slice. Predicted: q8bench's down
shape 9 to 10% faster on the c7i.large, `pktito bench` 2 to 3%. The copy
moves bytes and nothing else; the bits are untouched.

## 2026-10-24 - AMX: the down shape's A copied off one L1 set (result: rejected)

As the hypothesis above has it, the 16 columns' activations copied to a
4160-byte stride before each group's panels, for n = 4096 alone. kcheck
ref's bits on amx-int8 and test.wav v2 and v3 ref's bytes, on the
c7i.large (gcc 13.3). Against the pipelined loop (49acfe4), one sitting,
three interleaved rounds: q8bench in slices, the down shape, 375 to 378
GMAC/s against 439 to 448 (the other two shapes level); `pktito bench`
29.0 to 29.1x against 29.9 to 30.0x. Slower, not 9 to 10% faster.

The standalone loop's A was in L2; in a slice of the real product it is
not. The activations of a minute at n = 4096 are 3 MB, past the 2 MB L2,
so every 64-row slice reads each group's 64 KB from L3 again, and the
copy does that as a phase of its own (about 5,300 cycles a group, 5 a
line), where the tile loads of the uncopied loop take it while the TMUL
and the chains run. Rejected; a copy would have to be pipelined with the
group before it to pay, for at most the 7 to 10% between the down shape
and the up.

## 2026-10-24 - AMX: the next group's A prefetched in the last panel (hypothesis)

q8bench on the c7i.large with the pipelined loop, in slices of 64, 128
and 256 rows and whole: 468-487, 492-514 and 542-585 GMAC/s on the
feed-forward's up shape (the attention's 484-491, 518-525, 555-588). A
64-row slice is four panels a group of 16 columns, and the group's first
panel takes its A from L2, 16 lines a TILELOADD; fitting a + X/128 and
a + X/512 cycles a block to the two ends gives about 43 a block and some
1,600 more a group, the first panel's blocks near twice the others'.
pk_gemm's step at 256 instead of 64 moved `pktito bench` there from 29.5-
29.9x to 30.7-31.6x (amx-int8) and 19.1x to 19.9-20.0x (avx512-vnni), one
thread: a seam change, for Peter, not made here.

Inside the kernel: while a slice's last panel of one group runs, its
steps prefetch the next group's A into L1, the 16 rows' lines of each
pair of blocks (eight lines a block, 16 KB at n = 1024, beside the
panel's 16 KB of B). Predicted: q8bench in slices of 64 most of the way
to the 256-row figure on the n = 1024 shapes, 10 to 15%, and `pktito
bench` 3 to 4%. At n = 4096 a group's A, 64 KB, is past L1; the same
prefetch there should do little.

## 2026-10-24 - AMX: the next group's A prefetched in the last panel (result: rejected)

As the hypothesis above has it: 16 PREFETCHT0s every other block of a
group's last panel, the next group's A at constant offsets. kcheck ref's
bits on amx-int8, test.wav v2 and v3 ref's bytes (c7i.large, gcc 13.3).
Against 49acfe4, one sitting, three interleaved rounds: q8bench in slices
of 64, 452-476, 409-430 and 478-527 GMAC/s against 476-493, 431-445 and
465-479; `pktito bench` 28.8 to 29.1x against 29.5 to 29.8x. Slower.
Rejected. The slice's effect is not the zmm tail's either: at T 736, no
tail, the up shape ran 499-504 GMAC/s in slices of 64 and 554-585 in
slices of 256. What the 256-row slice buys stays open; the step is
pk_gemm's.

## 2026-10-24 - AMX: a short group of columns padded to 16 (hypothesis)

Columns past the last whole 16 take the zmm tile, which at a few columns
is slow: q8bench in slices of 64 on the c7i.large ran 493-522 GMAC/s at T
240, 455-469 at T 250 and 499-532 at T 256 (the up, down and attention
shapes alike). A minute of test.wav is three chunks of about 250 frames:
a tail of 10 columns, 4% of them, near 15% of the product's time; at T 750
the 14 cost 8% (T 736: 499-504, T 750: 462-466 on the up shape).

The change: the last, short group's activations and scales copied into
16-column buffers of the thread (the scales' extra columns zero, so that
their chains stay 0 and the converts and FMAs on them see no denormal),
the group run as any other into a 16-column scratch, and only its real
columns written out. For n up to 4096 (the model's largest; a buffer of
64 KB); past that the zmm tile, as now. Predicted: q8bench at T 250 up
to near T 256's rate on the columns that count, 8% faster, and `pktito
bench` on test.wav 4 to 5% on the c7i.large. The real columns' sums and
chains are the same instructions on the same bytes: the bits are
untouched.

## 2026-10-24 - AMX: a short group of columns padded to 16 (result: kept)

As the hypothesis above has it, for n up to 4096; a call of fewer than 16
columns takes the same path. kcheck ref's bits on all four x86 backends
and check-c, on the c7i.large (gcc 13.3); kcheck and test.wav v2 and v3
from a gcc 15.2 build there too.

Against 49acfe4 on the c7i.large, `pktito bench` on test.wav in two sets
of interleaved rounds, one sitting: 29.9, 29.9, 30.0x against 30.3, 30.6,
30.3x; then 29.5, 29.8, 29.6, 29.8x against 30.6, 30.3, 30.6, 30.5x. Every
round of it above every round without; the medians 29.8x and 30.5x,
+2.3%, about half the 4 to 5% predicted. q8bench in slices is too loose
on this box to place it more closely (T 250: +2 to 3% on the medians,
inside a 5% spread). What the padding costs is the copy of the short
group's activations, every call: a lone group of 10 columns (T 10, the
up shape) ran 173-190 us padded against 157-169 for 16 whole ones, and
211-222 through the zmm tile. Reconfiguring the tiles to the short
group's rows instead would skip the copy, at about 200 cycles a
LDTILECFG (measured) twice a call; not tried.

## 2026-10-24 - the zmm product on Zen 5: where it stands, and its copy (hypothesis)

The Ryzen 9 9950X here (WSL2, gcc 15.2), one thread, the core near 5.55
GHz (a chain of dependent adds against the TSC). Inline-asm loops of the
zmm tile's instructions:

- VPDPBUSD zmm issues two a cycle; eight independent accumulators, the
  tile's NC = 8, leave it latency-bound at 1.75 a cycle (sixteen: 2.04).
- A block of eight groups for eight columns (64 VPDPBUSDs, the broadcasts
  from memory) runs 1.73 a cycle; with the block's float work (eight
  subtracts, converts and FMAs) 1.56. Beside the 64, 16 converts or 16
  subtracts cost nothing and 16 FMAs about 5 cycles: the FMA shares the
  VPDPBUSD pipes, the convert does not. Two sets of accumulators (even
  and odd groups) gain nothing once the float work is in: about 41 cycles
  a block either way, near (64 + 8) / 2 = 36 with the loads beside them.
  The weights-offset form with embedded broadcasts (the T < 16 path) runs
  the same block as fast; an XOR of each broadcast, to offset the
  activations in the loop, 11% slower.

q8bench on avx512-vnni: in pk_gemm's 64-row slices 433-438, 417-425 and
439-445 GMAC/s (up, down, attention), whole 475-483, 450-453, 476-478;
1.56 VPDPBUSDs a cycle would be some 555. A build that skips the XOR copy
of the activations (wrong sums, the same instructions otherwise) ran
460-469, 445-449 and 470-472 in slices: the copy, made per call over the
whole column block before any panel, is 6-7% of the product.

The change: the copy made during the first panel, a tile ahead: the next
tile's columns XORed into the buffer, in zmm, while this tile's VPDPBUSDs
run, so that it overlaps work on other pipes and lands in L1 just before
it is read. Predicted: q8bench in slices most of the way to the no-copy
build, 5 to 6%, and `pktito bench` on the 9950X 3 to 4% (16 threads).
The bytes copied are the same; the bits are untouched.

## 2026-10-24 - amx-int8's pipelined loop and padded group on EC2 (measurement)

main (ae34ec1) against d1bda18 (the pipelined loop and the padded short
group), each one binary built here with gcc 15.2 holding both backends,
on fresh us-east-1 instances (Ubuntu 24.04), one sitting each: three
interleaved rounds of `pktito bench` on test.wav (best of five, the
default two threads), then q8bench once on one thread in pk_gemm's
64-row slices. Every transcript, from either binary through either
backend, is ref's bytes (test.v2.json).

| instance                 | backend     | main              | d1bda18           |       |
| ------------------------ | ----------- | ----------------- | ----------------- | ----- |
| c7i.xlarge, Xeon 8488C   | amx-int8    | 38.4, 38.6, 38.3x | 47.5, 48.1, 48.3x | +25%  |
|                          | avx512-vnni | 33.9, 34.0, 33.9x | 33.7, 34.0, 33.9x | level |
| c8i.xlarge, Xeon 6975P-C | amx-int8    | 43.2, 43.0, 42.8x | 56.3, 56.1, 56.4x | +31%  |
|                          | avx512-vnni | 34.8, 35.0, 34.7x | 34.8, 34.9, 34.7x | level |

q8bench on amx-int8, GMAC/s (up, down, attention):

| instance   | T   | main          | d1bda18       |
| ---------- | --- | ------------- | ------------- |
| c7i.xlarge | 750 | 258, 276, 277 | 412, 426, 426 |
|            | 250 | 250, 286, 293 | 399, 440, 422 |
| c8i.xlarge | 750 | 288, 285, 293 | 463, 438, 479 |
|            | 250 | 282, 288, 302 | 474, 455, 499 |

The product 1.44 to 1.68 times main's; avx512-vnni's, whose code the two
share, within 4% of it on every shape (single runs). Both builds are gcc
15's, under which main's loop spills its chains (the pipelined loop's
entry: 22.8x against gcc 13's 25.8x on the c7i.large); against a gcc 13
build of main the gain would be nearer that entry's +12% and the padded
group's +2.3%. Across sittings the instances differ: this c7i.xlarge ran
main's amx-int8 at 38.4x and avx512-vnni at 33.9x, against 46.8x and 37.7x
for the same loop in the first AMX entry's sitting; the c8i.xlarge agrees
with its row there within 2%. Only the rows of one sitting compare.

## 2026-10-24 - the zmm product's offset copy made a tile ahead (result: rejected)

As the hypothesis above has it: the first panel of a column block XORs
the next tile's columns into the buffer, in zmm, before running its own
tile, where the copy was a pass of its own before any panel. kcheck ref's
bits on all four x86 backends, on the 9950X (gcc 15.2, AMX skipped) and
the c7i.large (gcc 13.3); test.wav v2 and v3 ref's bytes through
avx512-vnni, avx2-vnni and avx2 here and amx-int8 and avx512-vnni there.

On the 9950X, avx512-vnni, one sitting (06:36 to 06:38 UTC), five
interleaved rounds against d1bda18's code: q8bench in slices of 64 on one
pinned core, GMAC/s (up, down, attention), at T 750 425-437, 418-423 and
443-448 against 434-438, 421-424 and 439-442; at T 250 447-453, 422-428
and 450-459 against 443-452, 421-423 and 451-458. `pktito bench` on
test.wav, 16 threads, 252.5 to 260.4x against 250.0 to 263.1x (medians
255.9x and 255.6x); one pinned thread 38.2 to 38.4x against 38.2 to
38.5x. On the c7i.large, avx512-vnni, three rounds: q8bench at T 750
225-228, 207-211 and 234-238 against 225-232, 206-210 and 229-231;
`pktito bench`, one thread, 19.2x against 19.1 to 19.2x.

Level everywhere, where 5 to 6% was predicted on the product: made beside
the VPDPBUSDs, the copy's loads and stores cost what they cost as a pass
of their own. What would take the 6-7% out is making the copy less
often: the quantizer writing the offset bytes, or pk_gemm's slices of 256
rows, the copy a quarter as often (on the c7i.large, avx512-vnni, one
thread: 19.1x to 19.9-20.0x, the AMX entries above); both outside the int8
product. Rejected; the code is as before.

## 2026-10-24 - the float kernels in zmm (measured, a case for Peter)

CLAUDE.md makes the int8 product the only kernel that differs inside a
family, so this is a measurement for that rule's owner, not a change. A
prototype outside the tree, on d1bda18's code, gave the two AVX-512
builds (avx512-vnni, amx-int8) zmm forms of four kernels, each lane doing
what a ymm lane does in the same order:

- the float product: two panels of 16 rows by eight columns, 16 chains,
  where the ymm tile is one panel by four columns, 8 chains (T = 1 keeps
  the ymm tile);
- the quantizer: a block's 32 floats as two zmm, its bytes by VPMOVSDB;
- the layer norm: its 16 lanes in one zmm where ymm has two;
- SiLU.

kcheck, 1777 cases, ref's bits on all four x86 backends, on the 9950X
(gcc 15.2) and the c7i.large (gcc 13.3); test.wav v2 and v3 ref's bytes
through avx512-vnni and amx-int8, and v2 on the two EC2 instances. One
binary each, the forms picked by an environment variable read once (the
prototype's, for the A/B alone), interleaved rounds, one sitting a box;
`pktito bench` on test.wav, best of five:

| box        | backend     | threads | ymm          | the zmm product    | all four in zmm    |
| ---------- | ----------- | ------- | ------------ | ------------------ | ------------------ |
| 9950X      | avx512-vnni | 1       | 38.3-38.5x   | 41.3-41.5x (+8%)   | 41.8-42.0x (+9%)   |
|            |             | 16      | 252.0-260.1x | 259.6-266.0x (+2%) | 259.6-266.0x (+2%) |
| c7i.large  | amx-int8    | 1       | 31.7-31.9x   | 34.2-34.9x (+9%)   | 33.6-35.7x (+11%)  |
|            | avx512-vnni | 1       | 19.2-19.3x   | 19.8-19.9x (+4%)   | 19.7-20.3x (+5%)   |
| c7i.xlarge | amx-int8    | 2       | 55.3-56.0x   |                    | 60.2-60.8x (+8%)   |
|            |             | 1       | 31.1-31.6x   |                    | 34.1-34.6x (+10%)  |
|            | avx512-vnni | 2       | 36.8-37.3x   |                    | 38.1-38.6x (+3%)   |
|            |             | 1       | 19.4-19.6x   |                    | 20.4x (+5%)        |
| c8i.xlarge | amx-int8    | 2       | 56.9-57.3x   |                    | 61.4-61.5x (+7%)   |
|            |             | 1       | 32.8-33.2x   |                    | 35.8x (+8%)        |
|            | avx512-vnni | 2       | 35.4-35.9x   |                    | 36.7-37.1x (+4%)   |
|            |             | 1       | 19.1x        |                    | 19.7-19.9x (+4%)   |

(9950X and c7i.large: five and three rounds, the ymm column the
prototype's own ymm form, the percentages on the medians. The EC2 rows:
us-east-1, Ubuntu 24.04, gcc 13.3 builds from the c7i.large, three
rounds, the ymm column d1bda18's own binary; the prototype's ymm form ran
0.3 to 1.4% below it there.) A second sitting on the 9950X, three rounds:
one thread 38.3-38.6x against 41.7-41.9x, 16 threads 262.1-269.5x against
267.4-271.0x, zmm ahead in every pair.

PROFILE=1, one thread: the attention stage, which holds a query block's
three float products, 233 to 125 ms on the 9950X and 386-391 to 236-240
ms on the c7i.large (amx-int8); the quantize stage, which holds the layer
norms and SiLU, 78 to 62 ms and 165 to 134 ms. The product's tile on the
c7i.large (amx-int8, the attention stage): two panels by eight columns
237-259 ms, two by four and one by eight (8 chains, as many as the ymm
tile's) 280-284 ms; not tuned past that.

Not measured: Ice Lake, whose clock falls under 512-bit work (the zmm
product's entry: 2 to 6% at two threads); the softmax, GLU and the
depthwise convolution, stages of 1 to 2%. On these CPUs at one and two
threads it is the largest step left outside the int8 product, larger than
the AMX padded group and the zmm copy would have been together.

## 2026-10-24 - pk_gemm's step, 64 rows or 256 (measured, for Peter)

The AMX entries above have 256-row slices faster on the c7i.large at one
thread (amx-int8 29.5-29.9x to 30.7-31.6x, avx512-vnni 19.1x to
19.9-20.0x): each call's own work, the zmm product's offset copy, the
panels' weight sums, AMX's first panel of a group with its A from L2,
made a quarter as often. The slice-size rows above (the 12900HK, six
threads) have 64 best, 256 rows 1.166-1.169 s against 1.057-1.059: too few
items for the threads.

On the 9950X, avx512-vnni, d1bda18's code, gcc 15.2, interleaved rounds:
256 everywhere, one pinned thread, 39.7-39.9x against 38.3-38.6x (+3%);
16 threads 242.3-249.9x against 252.4-258.8x (-3 to -4%), two sittings.
256 only where a product's 256-row slices are at least the threads
(rows / 256 >= threads), 64 elsewhere: one thread 39.9x (the same code
path), 16 threads 248.7-255.8x against 255.7-257.7x (-1.5%: at 16
threads the feed-forward's up product is then one round of 16 slices,
where 64 rows make four). On EC2 the same rule, gcc 13.3, three rounds,
against d1bda18 (the float kernels' table above, the same sitting):

| instance   | backend     | 2 threads        | 1 thread         |
| ---------- | ----------- | ---------------- | ---------------- |
| c7i.xlarge | amx-int8    | 59.5-60.6x (+7%) | 32.5-33.4x (+7%) |
|            | avx512-vnni | 38.6-38.7x (+4%) | 20.2-20.4x (+4%) |
| c8i.xlarge | amx-int8    | 60.1-61.1x (+6%) | 33.8-34.2x (+3%) |
|            | avx512-vnni | 37.3-37.6x (+5%) | 19.8x (+4%)      |

and on the c7i.large, amx-int8, one thread, with the float kernels in zmm
as well: 37.4-37.5x, against 31.9-32.3x for d1bda18, 33.1-34.2x for the
step alone and 34.1-35.3x for the float kernels alone; the two add. A
rule asking for two rounds (rows / 256 >= 2 x threads) would be this at one
and two threads and today's code at 16. core/encoder.c's, outside the
int8 product: not made here. The bits do not depend on the split, every
output being one call's.

## 2026-10-24 - pk_gemm's step: 256 rows where they make two rounds (hypothesis)

Peter's call on the entry above: take the step. The form taken is the
two-round rule, 256-row slices where a product's rows / 256 is at least
twice the threads and 64 elsewhere, which is the measured rule's code
path at one and two threads (every product here has rows / 256 >= 4) and
today's at 16, so the rows above carry over: +3 to 7% at one and two
threads on the 9950X, c7i and c8i, level at 16. It is core/encoder.c's,
so it reaches every board, and the ones it changes that nothing above
measured are those with three to eight threads, where only the
feed-forward's up product (4096 rows: 16 slices) moves: the 12900HK, the
Pi 5 and the Pi 3B+ at their four. The 12900HK's slice rows above have
64 best at six threads with 256 everywhere; its up product alone should
cost less than that. Expected: within the spread on those three, kept
if none falls by more than it. The bits do not depend on the split.

## 2026-10-24 - pk_gemm's step: 256 rows where they make two rounds (result: kept)

As the hypothesis above. On the boards it reaches that nothing above
measured, base (47f0093) against it, interleaved rounds, `pktito-c bench`
on test.wav, best of five:

| board             | backend   | threads          | 47f0093        | 256 where two rounds |
| ----------------- | --------- | ---------------- | -------------- | -------------------- |
| 12900HK, gcc 15.2 | avx2-vnni | 14 (its default) | 72.5-73.0x     | 72.6-73.0x           |
|                   |           | 6                | 69.3-69.6x     | 70.0-70.1x (+0.7%)   |
| Pi 5, gcc 14.2    | neon-dp   | 4                | 14.4-14.7x     | 14.4-14.8x           |
| Pi 3B+, gcc 14.2  | neon      | 4                | 44.70 s (1.3x) | 44.72 s              |

(12900HK five rounds at 14, three at 6; the Pi 5 five; the Pi 3B+ two
base and one of the change, each 2.5 minutes.) Level within the spread
where only the up product moves, a little ahead at six threads; the one-
and two-thread rows above stand. With the float kernels in zmm (the next
entry) the two together, on the 9950X and EC2, are there.

## 2026-10-24 - the float kernels in zmm (result: kept)

The prototype of the entry above, its A/B switches taken out: in the
AVX-512 builds the float product (two panels of 16 rows by eight
columns), the quantizer, the layer norm and SiLU in zmm. CLAUDE.md's line
now lets a variant replace a kernel where it measures faster, each to
ref's bits. Both changes against 47f0093, the same binary pair, three
interleaved rounds, test.wav, best of five; every transcript ref's, and
check-c passing with amx-int8 on the two Xeons:

| box                  | backend     | threads | 47f0093      | both              |
| -------------------- | ----------- | ------- | ------------ | ----------------- |
| 9950X, gcc 15.2      | avx512-vnni | 16      | 262.8-267.2x | 266.6-269.9x      |
|                      |             | 1       | 38.5-38.7x   | 43.3-43.4x (+12%) |
| c7i.xlarge, gcc 13.3 | amx-int8    | 2       | 57.3-57.7x   | 66.1-67.1x (+16%) |
|                      |             | 1       | 32.4-32.5x   | 37.7-38.0x (+17%) |
|                      | avx512-vnni | 2       | 37.9x        | 41.3-41.5x (+9%)  |
|                      |             | 1       | 19.9-20.0x   | 21.9-22.0x (+10%) |
| c8i.xlarge, gcc 13.3 | amx-int8    | 2       | 56.7-57.0x   | 64.3-64.9x (+13%) |
|                      |             | 1       | 32.4-32.5x   | 35.5-36.0x (+10%) |
|                      | avx512-vnni | 2       | 35.3-35.8x   | 38.5-39.0x (+9%)  |
|                      |             | 1       | 18.8x        | 20.3x (+8%)       |

(EC2: us-east-1, Ubuntu 24.04, fresh instances, both trees built there.)
Not measured: Ice Lake (c6i), whose clock falls under 512-bit work.

## 2026-10-24 - the x86 backends under two compilers (hypothesis)

CLAUDE.md now asks a tuned kernel to be benched under two compilers where
the board has them. Applied to the x86 kernels as they stand (ee893c3):
on the 9950X, gcc 15.2 against clang 21.1 (Ubuntu's, both), and gcc 14.3
beside them; avx512-vnni and avx2-vnni through PKTITO_KERNELS, `pktito-c
bench` on test.wav at one thread and 16, and q8bench at T 750 on one
thread; three interleaved rounds, one sitting. Expected: within the spread
everywhere, the int8 products being intrinsics with their schedules
written out, except where a loop holds more live vectors than registers
(the zmm product's PK_Q8_NC columns, the zmm float tile's 16 chains),
where one compiler's spill would show first. A backend that differs by
more than the spread is a climb of its own: why, then C both agree on.
amx-int8 needs a Xeon: gcc 13.3 against gcc 15 on one instance, one
sitting, separately.

## 2026-10-24 - the x86 backends under two compilers (result: a climb)

The hypothesis above, on the 9950X, ee893c3, one sitting, three
interleaved rounds (test.wav best of five; q8bench T 750, 64-row slices,
GMAC/s up/down/attention/decoder):

| backend     | measure         | gcc 15.2                      | gcc 14.3                      | clang 21.1                      |
| ----------- | --------------- | ----------------------------- | ----------------------------- | ------------------------------- |
| avx512-vnni | bench, 1 thread | 43.3-43.7x                    | 43.5-43.7x                    | 45.6-45.7x                      |
|             | bench, 16       | 269.3-274.5x                  | 270.6-271.7x                  | 269.6-273.0x                    |
|             | q8bench         | 424-427/415-416/431-440/94-95 | 435-441/416-422/441-446/95-96 | 458-460/431-437/463-466/103-106 |
| avx2-vnni   | bench, 1 thread | 26.8-26.9x                    | 27.0x                         | 27.2x                           |
|             | bench, 16       | 200.3-211.4x                  | 199.0-201.6x                  | 206.3-210.8x                    |
|             | q8bench         | 253-256/250-254/259-261/93-94 | 261-262/254-255/263-267/94    | 259-262/252-257/263-267/100-102 |

avx512-vnni's product is 7 to 8% behind under gcc, a whole run 5%; the
decoder's one-column product (T 1) 7 to 10% under gcc on both. A climb,
by the rule.

## 2026-10-24 - the zmm product's scales block-major for gcc (hypothesis)

objdump of q8_zmm's eight-column block loop (qb 32): clang 147
instructions where the activations are read in place (the broadcast
folded into VPDPBUSD as {1to16}) and 192 from the offset copy (the
broadcast first: the unsigned operand cannot be the folded one), 12
stack references; gcc 15.2 262 to 277 with 15 to 29, its eight scale
pointers a->d + (t0 + c) \* nb in xmm27-31 and on the stack (vmovq rax,
xmmN before each FMA), and the block count and two offsets kept in
memory (add DWORD PTR [rsp+...]). Hypothesis: with the copy's tile's
scales laid out block-major beside the copied activations, a block's
eight at one pointer and constant offsets, gcc has the registers clang
uses, its loop comes to clang's length, and its product to clang's
GMAC/s (+5 to 8%), clang's level; the bits are the same, each scale the
same float broadcast. The decoder's T 1 path, which reads in place, is
a separate question.

## 2026-10-24 - the zmm product's scales block-major for gcc (result: half the gap, not kept as is)

As the hypothesis above: each tile's scales copied block-major beside the
offset copy (~/ec2-bench/x86climb/dsc-blockmajor.patch), kcheck ref's
bits under both compilers. gcc's loop lost its eight scale pointers (its
FMAs now DWORD BCST [rcx-0x20] to [rcx-0x4]) and went from 262-277
instructions and 22 to 29 stack references to 254 and 15; it still keeps
two running offsets in memory. Three interleaved rounds, avx512-vnni,
q8bench T 750 in 64-row slices (up/down/attention) and test.wav at one
thread:

| build                          | q8bench                             | bench, 1 thread    |
| ------------------------------ | ----------------------------------- | ------------------ |
| gcc 15.2, ee893c3              | 430-440 / 422-424 / 442             | 43.6-43.7x         |
| gcc 15.2, scales block-major   | 441-447 / 420-423 / 447-450         | 44.5-44.8x (+2.3%) |
| clang 21.1, ee893c3            | 458-463 / 431-436 / 466-467         | 45.5-45.7x         |
| clang 21.1, scales block-major | 452-455 / 428-434 / 460-464 (-1.5%) | 45.7-45.9x         |

Half of gcc's 5% closed, clang's product 1.5% down (the scales' copy, a
call's T x nb floats) with its run level. By the two-compiler rule not
finished: kept out. Next, the copy's activations interleaved by tile too
(a group's NC columns' four bytes adjacent), so that a block reads from
one activation pointer and one weight pointer at constant offsets under
either compiler; its cost is a transposing copy a call, which 64-row
slices at 16 threads (four panels a call) would feel most.

## 2026-10-27 - libpktito.so: the zmm product's thread-local copy under gcc (a measurement)

`make shared` builds the library as a shared object, for other languages
(examples/README.md), from the same sources compiled again with -fPIC.
./pktito-c's cli.o linked against it, against ./pktito-c: the 9950X under
WSL2 (1-minute load under 2, this bench's own), tree 226fbf8 with the
shared target, avx512-vnni, test.wav, best of 5, three runs each (s):

| build                                            | 16 threads               | 1 thread          |
| ------------------------------------------------ | ------------------------ | ----------------- |
| gcc 15.2, ./pktito-c                             | 0.224-0.225              | 1.385-1.393       |
| gcc 15.2, libpktito.so                           | 0.232-0.240 (+3.5 to 7%) | 1.418-1.420 (+2%) |
| gcc 15.2, libpktito.so, -ftls-model=initial-exec | 0.225-0.227              | 1.386-1.388       |
| clang 21.1, ./pktito-c                           | 0.215-0.216              | 1.323-1.326       |
| clang 21.1, libpktito.so                         | 0.219-0.221              | 1.314-1.323       |

The gap is q8_zmm's offset copy, `static _Thread_local xoff`. In an
executable a thread-local is an offset from %fs; in a shared object it is
a call to \_\_tls_get_addr, and gcc makes it at 13 places in q8_zmm, the
uses in PK_Q8_TILES' cases in the tile loop, where clang makes it once
(objdump -dr of backend/avx512-vnni/kernels.pic.o). -ftls-model=
initial-exec reads it at an offset again and closes the gap, but a
library built so does not load by dlopen, which is how ctypes, koffi and
P/Invoke load one: Python's ctypes.CDLL refuses it, "cannot allocate
memory in static TLS block" (glibc 2.43), the library's thread-locals
being 975 KB (each backend's offset copy, 320 KB of it the zmm
product's) against the static TLS glibc keeps spare for a library loaded
late. -ftls-model=local-dynamic, and the address copied to a
`uint8_t *const` at the top of q8_zmm, leave gcc's 13 calls: it holds the
address invariant and folds it back into each use.

Next: the copy's address from a function gcc does not inline, taken once
a call, should bring gcc's shared library to its executable's speed and
leave the executable where it is (a call a q8_zmm call). A kernel change:
its hypothesis here first, and benched under both compilers.

## 2026-10-27 - the offset copies' addresses taken once a call (hypothesis)

As the Next above: q8_zmm's offset copy, and the ymm product's (avx2-vnni's
k_gemm_q8, where gcc makes 4 calls to \_\_tls_get_addr), each moved into a
function gcc does not inline that returns its address, taken once a call.
Expected: gcc's libpktito.so level with its ./pktito-c, 3.5 to 7% faster
at 16 threads and 2% at one on avx512-vnni, and avx2-vnni faster in kind;
clang's unchanged; both compilers' ./pktito-c unchanged within the spread,
the change there being one call a product call against its tile loops.
The bits cannot move: the copy is the same bytes at the same kind of
address. Benched as the measurement above, base and new interleaved,
avx512-vnni and avx2-vnni (PKTITO_KERNELS), 16 threads and one, gcc 15.2
and clang 21.1. amx-int8's own thread-locals (ready, xshort, dshort) stay
as they are: this board has no AMX to run them, though its build takes
the new q8_zmm with the others.

## 2026-10-27 - the offset copies' addresses taken once a call (result: kept)

As the hypothesis: zmm_xoff and ymm_xoff, noinline, each return its
product's thread-local copy, taken once a product call. gcc's calls to
\_\_tls_get_addr in the shared objects went from 13 in q8_zmm and 4 in
avx2-vnni's k_gemm_q8 to the one in each function; clang's stayed at one.
kcheck: every case ref's bits under both compilers (1779 each, avx2,
avx2-vnni, avx512-vnni); libpktito.so's test.wav transcripts ref's, v2
and v3, on avx512-vnni and avx2-vnni under both. The 9950X under WSL2, the
other sessions' jobs held, base (da42a7b) and new interleaved, test.wav,
best of 5, three rounds (s):

| kernel      | threads | build               | base        | new         |         |
| ----------- | ------- | ------------------- | ----------- | ----------- | ------- |
| avx512-vnni | 16      | gcc, libpktito.so   | 0.238-0.241 | 0.224-0.227 | -5.9%   |
| avx512-vnni | 16      | gcc, ./pktito-c     | 0.219-0.225 | 0.225-0.227 | (below) |
| avx512-vnni | 16      | clang, libpktito.so | 0.220-0.222 | 0.220-0.222 | level   |
| avx512-vnni | 16      | clang, ./pktito-c   | 0.218-0.222 | 0.213-0.222 | level   |
| avx512-vnni | 1       | gcc, libpktito.so   | 1.414-1.418 | 1.386-1.387 | -2.0%   |
| avx512-vnni | 1       | gcc, ./pktito-c     | 1.381-1.386 | 1.383-1.385 | level   |
| avx512-vnni | 1       | clang, libpktito.so | 1.315-1.316 | 1.313-1.323 | level   |
| avx512-vnni | 1       | clang, ./pktito-c   | 1.317-1.320 | 1.311-1.321 | level   |
| avx2-vnni   | 16      | gcc, libpktito.so   | 0.315-0.319 | 0.303-0.306 | -3.8%   |
| avx2-vnni   | 16      | gcc, ./pktito-c     | 0.297-0.303 | 0.299-0.307 | level   |
| avx2-vnni   | 16      | clang, libpktito.so | 0.298-0.301 | 0.299-0.305 | level   |
| avx2-vnni   | 16      | clang, ./pktito-c   | 0.294-0.300 | 0.296-0.302 | level   |
| avx2-vnni   | 1       | gcc, libpktito.so   | 2.291-2.302 | 2.237-2.248 | -2.4%   |
| avx2-vnni   | 1       | gcc, ./pktito-c     | 2.238-2.245 | 2.238-2.244 | level   |
| avx2-vnni   | 1       | clang, libpktito.so | 2.212-2.217 | 2.215-2.217 | level   |
| avx2-vnni   | 1       | clang, ./pktito-c   | 2.212-2.214 | 2.210-2.215 | level   |

gcc's ./pktito-c on avx512-vnni at 16 threads read +2.7% by its minimum,
one base run of 0.219 against pairs otherwise 0.4% apart; ten more
interleaved rounds of it: base 0.223 / 0.225 / 0.227 (min, median, max),
new 0.221 / 0.226 / 0.227, and avx2-vnni's 0.296 / 0.302 / 0.304 against
0.298 / 0.302 / 0.305: level. So gcc's shared library is level with its
executable, as clang's was, and neither executable moved. Kept.

## 2026-10-27 - the day's builds, by their commits on main (a note)

The base above, da42a7b, is the hypothesis's commit as it stood on
226fbf8, before the branch was rebased onto main; on main it is 70a3891,
with main's commits of 2026-10-25 to 27 and the threads branch's (the
encoder's race, Windows' power throttling, PK_SPIN) beneath it, which
these measurements predate.

## 2026-10-27 - the release builds' compiler, x86 (a measurement)

0.9.4's x86 builds were gcc's: the Linux .debs gcc 11.4 (Ubuntu 22.04's,
for its glibc), the app's Windows x64 engine MSYS2's gcc 16.2. Each is
measured here against what its build could use instead, on be5c4ae's tree
(whose x86 objects are ebce152's under gcc and clang 21; clang 14 needs
be5c4ae to link at all). Every binary static; each one's test.wav
transcript is test.v2.json's bytes, and kcheck gives ref's bits under
every compiler on every backend each CPU has (1779 cases). Each
compiler's binary was built at four placements, 0, 16, 32 and 48 bytes
of NOPs at the head of each x86 backend object (a top-level .skip,
through -include), so that a compiler's figure is not one layout's.
Interleaved rounds, the order turned each round, test.wav through v2,
best of 5 at the default threads. A compiler's time a round is its four
placements' mean; the tables give its ratio to the base compiler a
round, median (range), and the spread is the largest over the compilers
of the slowest placement's median over the fastest's.

Linux: EC2 xlarge instances in us-east-1b, Ubuntu 24.04, one instance
each, the binaries from an Ubuntu 22.04 container: its gcc 11.4.0 and
12.3.0 and clang 14.0.0, the toolchain PPA's gcc 13.4.0 and
apt.llvm.org's clang 21.1.8. The threads are the cores: two on Intel's
xlarge and on AMD's with SMT, four on the c7a and the c8a.

| instance, rounds | CPU                          | backend, threads | gcc 11  | gcc 12               | gcc 13               | clang 14             | clang 21             | spread |
| ---------------- | ---------------------------- | ---------------- | ------- | -------------------- | -------------------- | -------------------- | -------------------- | ------ |
| c5a, 6           | EPYC 7R32, Zen 2             | avx2, 2          | 6.381 s | -0.5% (-0.6 to -0.2) | -0.3% (-0.5 to -0.2) | -4.6% (-4.9 to -4.5) | -4.5% (-4.7 to -4.2) | 0.3%   |
| c6a, 6           | EPYC 7R13, Zen 3             | avx2, 2          | 4.219 s | -1.0% (-1.5 to -0.5) | -1.0% (-1.3 to -0.7) | -3.0% (-3.2 to -2.7) | -5.2% (-5.5 to -5.1) | 0.4%   |
| c7a, 6           | EPYC 9R14, Zen 4             | avx512-vnni, 4   | 0.866 s | +0.5% (+0.4 to +0.5) | -0.1% (-0.3 to -0.1) | -1.2% (-1.3 to -1.1) | -1.8% (-1.9 to -1.7) | 0.3%   |
| c8a, 6           | EPYC 9R45, Zen 5             | avx512-vnni, 4   | 0.457 s | -0.9% (-1.0 to -0.8) | +0.4% (+0.3 to +0.5) | -2.7% (-2.8 to -2.5) | -4.3% (-4.5 to -4.1) | 1.1%   |
| m5zn, 6          | Xeon 8252C, Cascade Lake     | avx512-vnni, 2   | 1.921 s | -0.5% (-0.6 to -0.2) | +0.1% (0.0 to +0.3)  | +1.7% (+1.6 to +2.2) | -2.7% (-3.1 to -2.2) | 0.3%   |
| c6i, 6           | Xeon 8375C, Ice Lake         | avx512-vnni, 2   | 2.448 s | -0.9% (-1.4 to -0.6) | +0.2% (0.0 to +0.5)  | +0.2% (-0.1 to +0.6) | -2.6% (-2.9 to -2.3) | 0.4%   |
| c7i, 6           | Xeon 8488C, Sapphire Rapids  | amx-int8, 2      | 1.127 s | -0.5% (-0.8 to 0.0)  | 0.0% (-0.3 to 0.0)   | +0.8% (+0.3 to +1.4) | +0.4% (+0.4 to +1.0) | 0.5%   |
| c8i, 6           | Xeon 6975P-C, Granite Rapids | amx-int8, 2      | 0.913 s | +0.1% (-0.3 to +0.2) | 0.0% (-0.5 to +0.4)  | +2.5% (+1.8 to +2.9) | +2.1% (+1.7 to +2.5) | 0.8%   |

clang 21 is ahead everywhere but amx-int8, by 1.8 to 5.2%; gcc 12 and 13
are within about 1% of gcc 11; clang 14 runs from 4.6% ahead to 2.5%
behind. On the two AMX Xeons each compiler's binary was linked with the
other's backend/amx-int8 object (pads 0 and 32, 8 rounds, a fresh c8i
and c7i, every transcript test.v2.json's bytes):

| build                       | c8i                     | c7i                     |
| --------------------------- | ----------------------- | ----------------------- |
| gcc 11                      | 0.912 s                 | 0.944 s                 |
| gcc 11, clang 21's amx-int8 | +2.80% (+2.02 to +3.51) | +1.51% (+0.53 to +2.60) |
| clang 21, gcc 11's amx-int8 | -0.58% (-1.14 to +0.05) | -0.58% (-0.95 to +0.21) |
| clang 21                    | +2.02% (+1.59 to +2.41) | +0.69% (+0.26 to +1.55) |

The loss is clang's amx-int8 object, and the rest of clang's build is
ahead there too. PROFILE=1 on the c8i, two runs of each: under clang 21
the int8 products' stages are 2.2 to 3.1% slower (feed-forward, q k v,
attention out, conv), attention's float kernels 4.0%, and subsampling,
layer norms and the depthwise convolution 3 to 6% faster. Its loop of
four AMX steps is gcc's to within three instructions (159 against
gcc 11's 162), with the same 20 tile operations in the same order, the
same 64 reads of the C buffers and no spill; where the time goes is not
found.

Windows x64: the 9950X (Windows 11, the other sessions' jobs held),
MSYS2 UCRT64's gcc 16.2.0 against llvm-mingw's clang 23.1.4, each the
whole toolchain (llvm-mingw's lld and runtime with its clang), at the
same four placements, 6 rounds at 16 threads, each backend through
PKTITO_KERNELS:

| backend     | gcc 16.2 | clang 23.1 | clang against gcc         | spread, gcc / clang |
| ----------- | -------- | ---------- | ------------------------- | ------------------- |
| avx512-vnni | 0.2165 s | 0.2120 s   | -1.99% (-3.87 to -0.80)   | 2.6% / 4.1%         |
| avx2-vnni   | 0.2910 s | 0.2850 s   | -2.42% (-3.32 to -1.32)   | 1.4% / 1.2%         |
| avx2        | 0.5500 s | 0.5000 s   | -10.25% (-13.42 to -8.81) | 1.5% / 3.8%         |

At one thread (PROFILE=1, one run of each) clang is 5.4%, 2.2% and 9.3%
ahead, in the int8 products' stages: avx2's feed-forward, q k v,
attention out and conv each 9 to 10%. The app built both ways
(pktito-9950x; its route b is the whole of llvm-mingw, as here) ran
AliceBench 3.5% faster on the 9950X under clang, its transcripts byte for
byte gcc's.

So on these CPUs clang's int8 products are the faster, amx-int8's aside,
and gcc 16.2's avx2 product is 10% behind clang 23's. By the
two-compiler rule each is a climb of its own: why, then code both
compilers agree on - for a product's block loop, what neon-dp's 4-column
tile now is, assembly (backend/neon-dp/CLIMB.md). 0.9.4 takes clang for
both (pktito-mac's call): llvm-mingw for Windows x64, apt.llvm.org's
clang 21 for the Linux x86_64 .deb, amx-int8 included.

The app's own build of it, the 0.9.4 candidate's amd64 .deb (pktito-app
23d9b73, its engine 69e8242's under clang 21.1.8, all of it): on a c7i
(Xeon 8488C) its pktito-cli's --json of test.wav is the same 9292 bytes
at the default backend, amx-int8, and under PKTITO_KERNELS ref, avx2,
avx2-vnni, avx512-vnni and amx-int8, and they are the bytes it writes on
the 9950X under every backend there and 0.9.3's .deb (gcc 11.4) wrote
(pktito-9950x's check).

## 2026-10-28 - the release builds' compiler, x86: an i7-10875H (a measurement)

The Windows x64 binaries of the entry above (be5c4ae's tree, MSYS2's
gcc 16.2.0 and llvm-mingw's clang 23.1.4, each at the four placements)
on a laptop's i7-10875H (Comet Lake, 8 cores, 16 threads; Windows 11 on
AC, the Balanced plan, the clock steady at about 2.4 GHz), pktito-
windows' sitting of 2026-10-28: 6 interleaved rounds, test.wav through
v2, best of 5, every run avx2 at its default 8 threads. Every binary's
transcript is test.v2.json's bytes. clang against gcc a round: -12.3%
(-13.5 to -10.0), gcc's time 3.65 s; the spread 1.5% (clang's; gcc's
1.1%). The 9950X's avx2 row above is -10.25%: clang's avx2 product is
ahead on both. The laptop's other processes took 4.7 of its 16 threads'
time throughout (2.0 to 8.0), alike in both compilers' rounds.

## 2026-10-28 - the passes between the products, made by the products' items (hypothesis)

On the 9950X a run at 16 threads is no faster than at 8. cb12bab, clang
21.1.8, avx512-vnni, test.wav (60 s in three chunks), plain builds, three
interleaved rounds, best of 5: Linux (WSL) 0.218-0.316 s at 8 threads,
0.222-0.232 at 16, 0.283-0.647 at 32; Windows 0.205-0.206, 0.204-0.227 and
0.229-0.260. A PROFILE=1 build of the same tree that also counts each
stage's pool jobs, two rounds at each of 1, 2, 4, 8 and 16 threads on
each OS (the other sessions' jobs held), Linux, the two rounds' means:

| stage                            | 1 thread | 8     | 16    | jobs | a job at 1 | at 8 | at 16 |
| -------------------------------- | -------- | ----- | ----- | ---- | ---------- | ---- | ----- |
| norm+quantize                    | 14.1 ms  | 3.0   | 6.0   | 288  | 48.9 us    | 10.6 | 21.1  |
| silu+quantize                    | 37.1     | 6.7   | 10.9  | 144  | 257.6      | 46.0 | 75.7  |
| quantize, attention and conv out | 3.3      | 0.9   | 2.7   | 144  | 23.3       | 6.1  | 18.9  |
| attention repack                 | 19.0     | 3.9   | 8.8   | 72   | 265.0      | 53.8 | 122.7 |
| glu                              | 5.0      | 1.1   | 2.6   | 72   | 68.8       | 15.1 | 36.5  |
| depthwise                        | 15.2     | 2.5   | 2.8   | 72   | 211.6      | 35.3 | 38.8  |
| layer norms                      | 1.9      | 0.6   | 1.0   | 72   | 25.9       | 7.8  | 14.3  |
| feed-forward                     | 665.8    | 118.2 | 96.7  | 288  |            |      |       |
| q k v pos                        | 206.4    | 40.0  | 35.2  | 288  |            |      |       |
| decoder                          | 22.1     | 11.4  | 12.4  | 946  |            |      |       |
| the run, best of 5               | 1.317 s  | 0.218 | 0.222 |      |            |      |       |

The products still gain from 8 threads to 16; the passes between them
lose, every job slower at 16 threads than at 8 in its own time, with the
same work: the depthwise convolution's by a tenth, the rest's 1.6 to 3.1
times (the repack's 54 us a job to 123). Windows' rounds are the same.
The pool's own cost is not it: a job of one empty item a thread takes
0.76 us at 8 threads, 2.05 at 16 and 4.46 at 32, and 16 items of 20 us
22.47 us at 16 (a bench of core/pool.c alone, best of 5 batches), about
3.5 ms of a run's 1,750 jobs at 16.

What these passes share is that each reads what the product before it
wrote, all of it, split the other way: a product's items are slices of
its output's rows (pk_gemm), a pass's are blocks of frames, heads or
channels, so every item reads lines most of the other threads wrote. At
16 threads half of those are on the other CCD, the lines in its caches,
reached over Infinity Fabric; at 8, if the scheduler keeps them on one
CCD (Windows prefers the faster CCD's cores, and WSL's vCPUs are threads
Windows schedules), none are. The sitting will check which cores 8
threads run on.

The hypothesis: three of the passes read only what one item of the work
before them made, and can be made by that item, from its own core's
cache, with nothing to wait for and no lines from the other threads:

- the feed-forward's SiLU and quantize, by the up product's items, on
  their tile, a frame at a time: a slice of 64 or 256 of the hidden's
  rows is 2 or 8 whole blocks of 32. The hidden's int8 then needs an
  array of its own, since the up product reads a->act while its items
  write the hidden: Te (F + F/8) bytes, 3.5 MB at a minute.
- the attention's repack, by the K and position products' items: each
  transposes its tile into the panels, the last column chunk's item
  writing the padding.
- the convolution module's output quantize, by dw_item: its 64 channels
  of a frame are 2 whole blocks.

Not here: the attention's output quantize, which att_item could make
only where a head's dimensions are whole blocks of 32 (Parakeet's are
128, but the tiny model's, tools/pktito_tools/tiny.py, 16); the layer
norms (a frame's norm needs all of its rows, which every item of the
product before wrote), the GLU (its gate is D rows from its value, in
another item's slice; with pw1's items made of a slice and its gate's
slice it could be the product's, a split of its own for an entry of its
own), and the depthwise convolution, which reads the GLU's output across
frames.

No bits change: SiLU is element-wise, the quantizer's blocks are
independent (a column's blocks quantized a part at a time are the bytes
of the whole column's), the repack is a copy, and kcheck holds every
backend's quantize and SiLU to ref's at these lengths (n of 32 to 1280,
T of 1 to 20; SiLU at 1 to 3000).

Expected on the 9950X, Linux: at 16 threads the three passes' 21.1 ms a
run (10.9 + 8.8 and half of 2.7) fall to about their one thread's work
over 16 (57.8 / 16 = 3.6 ms), plus the epilogues' calls (each kernel
call takes 32 to 256 inputs), so the run 11 to 17 ms faster (5 to 8%)
and then ahead of 8 threads. At 8 threads 11.1 ms (6.7 + 3.9 + 0.45) to
about 7.2, 1.5 to 2%. At one thread level or a little ahead: SiLU's copy
through a row of scratch is gone, and the repack reads its tile from L2
where it read its whole array from L3. Every board runs this code
(core/encoder.c); on the others, level or ahead. Kept if the 9950X's
16-thread run moves by more than the spread on Linux and Windows, and no
board falls by more than its own.

## 2026-10-28 - the passes between the products, made by the products' items (result: kept)

The bits, on the 9950X: make check-c (kcheck, every x86 variant);
test.wav's --json through v2 and v3 the bytes of test.v2.json and
test.v3.json at 15 thread counts from 1 to 32; the tiny model's --json
and --stream, and v2's and v3's --stream, the bytes of f6bc689's at 8
thread counts; and make check-tsan clean. make check-c also passes on
pi5c (gcc 12.2: kcheck's neon-dp and neon) and pi4 (gcc 14.2: neon, both
models' transcripts).

The SiLU as the hypothesis had it, in place on the up product's tile and
quantized from there, lost on every Pi. Static builds of f6bc689 and of
it, gcc 12.3 and clang 21.1.8, test.wav at the default threads, best of
5, interleaved rounds (five; three on pi4), the medians:

| board                | gcc 12 | clang 21 |
| -------------------- | ------ | -------- |
| pi5c (Pi 5, 4 GB)    | +1.29% | +0.90%   |
| pi5-8gb (Pi 5, 8 GB) | +4.60% | +4.55%   |
| pi4 (Pi 400)         | +0.95% | +0.71%   |

and pi3, in cycles a run (each run's transcription time times the ARM
clock's mean over it, sampled every half second, the board at its 70 C
limit; the best of a build's five in each of three pairs), +0.07% (-0.29
to +0.46). PROFILE=1 (gcc 12, two runs a build) put it in the
feed-forward: +231.7 ms a run on pi5c for the 173.0 the quantize gave
back, +433.9 for 185.7 on pi5-8gb. An item of the up product at four
threads is 256 rows of all of a chunk's frames (250 at 20 s), a 250 KB
tile made while the item streams the slice's 256 KB of weights; by the
time it reaches a frame's SiLU most of the tile has left a Pi 5's 512 KB
of L2, written back, and the SiLU in place dirtied those lines again, so
they went out twice. The form measured from here on, and the one in the
tree, takes a frame of the tile through a row of thread scratch as the
pass did (copy, SiLU, quantize), so that the tile is only read.

On the 9950X (the box quiet, pinfer's jobs held; Linux in WSL, clang
21.1.8 and gcc 15.2; Windows, llvm-mingw clang 23.1.4), interleaved
rounds, four at 16 and 8 threads and three at 1, 2 and 4, best of 5,
f6bc689 against this, the medians (in brackets f6bc689's rounds' range
over its median, then the paired rounds' changes):

| threads | Linux clang 21                                  | Linux gcc 15                                  | Windows clang 23                              |
| ------- | ----------------------------------------------- | --------------------------------------------- | --------------------------------------------- |
| 16      | 0.221 to 0.212 s, -3.85% (0.9%; -1.83 to -4.52) | 0.228 to 0.216, -5.05% (0.4%; -3.96 to -5.70) | 0.205 to 0.193, -6.10% (2.9%; -4.37 to -7.69) |
| 8       | 0.230 to 0.220, -4.57% (9.6%; +1.86 to -7.59)   | 0.230 to 0.230, 0.00% (7.0%; +2.17 to -6.50)  | 0.208 to 0.206, -0.72% (2.9%; +1.46 to -2.37) |
| 4       | 0.376 to 0.377, +0.27% (0.5%)                   |                                               |                                               |
| 2       | 0.690 to 0.691, +0.14% (0.6%)                   |                                               |                                               |
| 1       | 1.319 to 1.330, +0.83% (0.3%; +0.23 to +0.83)   |                                               | 1.291 to 1.305, +1.08% (0.5%; +0.93 to +1.08) |

and the in-place form at 16 threads -3.40% (Linux, clang) and -5.12%
(Windows), at 8 +0.43% and -1.20%. The other boards, the same way as the
Pis above (the M4 Pro: Apple clang 21, eight rounds, the Mac in use and
its rounds drifting from 0.43 to 0.49 s, so paired; storage1, the
12900HK: gcc 15.2 and clang 21.1.8 static, six rounds; the GB10: its ten
X925s, six rounds, GLM's vLLM idle on the GPU throughout):

| board    | threads      | compiler       | f6bc689 | this    | change                        | f6bc689's spread |
| -------- | ------------ | -------------- | ------- | ------- | ----------------------------- | ---------------- |
| GB10     | 10           | gcc 12         | 0.432 s | 0.399 s | -7.64%                        | 2.5%             |
|          |              | clang 21       | 0.430   | 0.398   | -7.55%                        | 2.3%             |
| pi5c     | 4            | gcc 12         | 3.661   | 3.629   | -0.87%                        | 0.14%            |
|          |              | clang 21       | 3.656   | 3.618   | -1.04%                        | 0.30%            |
| pi5-8gb  | 4            | gcc 12         | 4.190   | 4.158   | -0.76%                        | 0.57%            |
|          |              | clang 21       | 4.177   | 4.127   | -1.20%                        | 1.3%             |
| pi4      | 4            | gcc 12         | 18.759  | 18.752  | -0.04%                        | 0.42%            |
|          |              | clang 21       | 18.729  | 18.690  | -0.21%                        | 0.29%            |
| pi3      | 4            | gcc 12         | cycles  |         | +0.03% (pairs -0.32 to +0.36) |                  |
| M4 Pro   | 8            | Apple clang 21 | 0.479   | 0.480   | +0.21% (paired 0.00)          | drift            |
|          | 12           |                | 0.469   | 0.468   | -0.32% (paired -0.95)         |                  |
|          | default (12) |                | 0.469   | 0.465   | -0.85% (paired -0.65)         |                  |
| storage1 | 14           | clang 21       | 0.819   | 0.819   | 0.00%                         | 1.0%             |
|          |              | gcc 15         | 0.825   | 0.824   | -0.06%                        | 1.0%             |

PROFILE=1, each stage's change in ms a run (two runs a build; the
9950X's clang builds on Linux at 16, 8 and 1 thread and Windows at 16
and 8; the boards' at their default threads, the M4 Pro's at 8):

| stage            | L16   | W16   | L8   | W8   | L1    | GB10  | pi5c   | pi5-8gb | pi4    | M4 Pro | storage1 |
| ---------------- | ----- | ----- | ---- | ---- | ----- | ----- | ------ | ------- | ------ | ------ | -------- |
| quantize         | -12.2 | -11.9 | -6.5 | -6.9 | -39.0 | -37.9 | -171.6 | -191.7  | -497.9 | -15.6  | -32.6    |
| feed-forward     | +6.0  | +8.5  | +1.5 | +5.8 | +35.1 | +14.6 | +163.6 | +180.3  | +529.8 | +12.7  | +26.2    |
| q k v pos        | +3.5  | +4.8  | +3.9 | +4.1 | +25.7 | +3.8  | +58.7  | +103.7  | +185.0 | +2.4   | +7.0     |
| attention repack | -8.9  | -8.8  | -3.8 | -4.0 | -19.5 | -15.5 | -83.4  | -149.1  | -151.9 | -3.4   | -8.1     |
| glu + depthwise  | +1.0  | +1.0  | +1.0 | +0.9 | +2.5  | +0.8  | +9.5   | +5.2    | +33.6  | +0.7   | +2.5     |
| the run          | -13.5 | -7.5  | +3.5 | +3.5 | +6.5  | -32.0 | -28.5  | -41.0   | +118.5 | -1.5   | -5.5     |

Which logical processors ran the threads (the hypervisor's % Total Run
Time for each, typeperf, over three benches; LPs 0-15 the first CCD): at
8 threads Windows put 417 points of 459 on the first CCD and WSL 476 of
525; at 16, 498 of 827 and 572 of 887.

So what a pass costs made by the items is its work less its traffic, and
the 9950X's traffic is between its CCDs. At 16 threads, half on each
CCD, the feed-forward took on 49 to 71% of the quantize stage's fall
(the convolution module's quantize, in it, went to glu + depthwise) and
the K and position products 39 to 55% of the repack's, and the run is 4
to 6% faster: the hypothesis' 5 to 8% at its low end, 9 to 12 ms where
it expected 11 to 17. Sixteen threads now run ahead of eight (Linux
0.212 s against 0.220, Windows 0.193 against 0.206), where f6bc689's
were level with eight on Windows. At 8 threads, all on one CCD, the
passes had found their lines in its L3, and made by the items they cost
about what they did (84 and 103% on Windows): level, not the 1.5 to 2%
expected. So on the boards whose cores share a last-level cache: the
feed-forward took on 80 to 95% of the quantize's fall on pi5c, pi5-8gb,
storage1 and the M4 Pro, and the products 70 to 86% of the repack (pi4
106 and 122%: its four cores share 1 MB of L2 with the products'
weights; its bench rounds are level). On the GB10, whose ten X925s are
five in each of its two clusters, each with an L3 of its own (cpus 5-9
with 8 MB, 15-19 with 16 MB; sysfs), 39% and 25%, and the run 7.6%
faster.

At one thread the change costs 0.7 to 1.1% on the 9950X (+6.5 ms in the
profile), where the hypothesis expected level or a little ahead: the
feed-forward took on 90% of the quantize's fall, but the products 132%
of the repack, 25.7 ms for its 19.5. The repack walked one head's
dimensions down 16 frames at a time; panels_tile works out each row's
head and dimension with a division by dk, for every row of every
16-column group of the tile, and loops over a panel's columns between
bounds it computes, so no compiler unrolls that loop. Whether that is
the third more is the next entry's question.

Peak RSS, storage1, test.wav at 14 threads (GNU time's maximum resident
set): 670,764 KB to 672,852, the hidden's int8 array (Te F 9/8 bytes).

Kept: the 9950X's 16-thread runs moved by more than their spread on
Linux (-3.85% under clang, -5.05% under gcc; spreads 0.9 and 0.4%) and
Windows (-6.10%; 2.9%), the GB10's by 7.6%, and no board fell at its
default threads by more than its own spread. The 9950X at one thread,
0.7 to 1.1% behind, is the next entry's.

## 2026-10-28 - the panels' rows a head at a time (hypothesis)

At one thread on the 9950X the K and position products' items take 25.7
ms a run more making the panels than the products did alone, where the
repack pass they replace took 19.5 (the entry above). For every row of
every 16-column group of its tile, panels_tile finds the row's head and
dimension as r / dk and r % dk, a division by a value known only at run
time, and copies the group's columns in a loop whose bounds it computes
and whose every column it tests for padding. The repack walked one
head's dimensions down a group of 16 frames, no division, in a loop of 16. The hypothesis: the head and dimension stepped along the rows (one
division a group, for the tile's first row), and a group whose 16
columns are all the tile's and all keys or positions (every group but
the tile's edges and the padding) copied by a loop of 16 with no test,
make the panels cost the products no more than the repack cost at one
thread: the 9950X's one-thread run back to f6bc689's (1.319 s under
clang on Linux, 1.291 on Windows), and the 16-thread run level with the
entry above's or a little ahead. No bits change: the same copy, in the
same order. Measured on the 9950X at 1 and 16 threads under clang and
gcc on Linux and clang on Windows, and on pi5c, against the entry
above's tree.

## 2026-10-28 - the panels' rows a head at a time (result: kept)

No bits change: test.wav's --json through v2 and v3 the bytes of
test.v2.json and test.v3.json at 9 thread counts from 1 to 32, the tiny
model's --json and --stream and v2's --stream the bytes of f6bc689's at
8, and make check-c on the 9950X.

On the 9950X (the box quiet, pinfer's jobs held), three interleaved
rounds at one thread and four at 16, best of 5, against d648b27 (the
entry above's tree) and, at one thread, f6bc689:

| threads | tree    | Linux clang 21 | Linux gcc 15 | Windows clang 23 |
| ------- | ------- | -------------- | ------------ | ---------------- |
| 1       | f6bc689 | 1.323 s (1.7%) |              | 1.292 (0.4%)     |
|         | d648b27 | 1.324 (0.4%)   | 1.397 (0.2%) | 1.304 (0.3%)     |
|         | this    | 1.321 (0.5%)   | 1.388 (0.9%) | 1.291 (0.5%)     |
| 16      | d648b27 | 0.213 (2.8%)   | 0.214 (2.8%) | 0.190 (5.3%)     |
|         | this    | 0.209 (3.3%)   | 0.215 (2.3%) | 0.190 (1.6%)     |

(the medians, each with its rounds' range over the median). Against
d648b27 at one thread: Windows -1.00% (pairs -0.77 to -1.00), back to
f6bc689's 1.291 s from the +0.93% that d648b27 cost it (+1.08% in the
entry above); Linux -0.23% under clang (pairs 0.00 to -0.45) and -0.64%
under gcc (pairs -0.14 to -0.79). d648b27's one-thread cost on Linux did
not show in this sitting, +0.08% against f6bc689 where the entry above
had +0.83%. At 16 threads level: -1.88%, +0.47% and 0.00%, inside the
spreads.

pi5c (static gcc 12.3 and clang 21.1.8, 4 threads, five rounds): +0.03%
(pairs -0.33 to +0.06) and +0.49% (pairs -0.11 to +1.19), spreads 0.8 to
1.0%: level, PROFILE's q k v pos +3.0 ms of 587. storage1 (the 12900HK,
clang 21 and gcc 15 static, five rounds): at one thread -0.14% and
-0.07%, inside spreads of 3.0 to 5.6% (one thread there lands on a P-core
or an E-core), at 14 threads -0.61% (pairs -0.85 to -0.12) and -0.24%;
PROFILE's q k v pos -0.6 ms at either.

So what the change takes away is the 9950X's: on the 12900HK the panels
cost about the same both ways, and whether the division or the loop's
padding test was the 9950X's third more is not separated. Kept: the
9950X's one-thread runs moved by more than the spread on Windows (-1.00%
against spreads of 0.3 and 0.5%), every Linux pair at one thread is
level or faster, and no board fell by more than its own spread.

## 2026-10-28 - a model's load out of the power throttling (a note)

pktito-windows, in the i7-10875H sitting above, read each busy thread's
ThreadPowerThrottling 4 s into one of its bits checks (pktito-c --json,
test.wav): only the calling thread was busy, 3.8 s of CPU, system-managed,
and no pool worker had started yet; in a trial two minutes before, the
same program had its 8 workers out of the throttling by 4 s. Untimed.
In pktito-c a pool starts with pk_asr_new, right after pk_model_load, so
that start was still loading. The library took the caller's thread out
for a pk_asr_run and a pk_vad_probs (core/os.c), not for a load.

pk_model_load and pk_model_from_bytes now take it out for the call, and
pktito-c takes its own thread out for the whole run: the audio's read
and resampling, a stream's VAD a frame at a time and the output were on
a system-managed thread too. On the 9950X (Windows 11 x64, llvm-mingw
clang 23), a probe that loads v2 twenty times while a second thread
reads the loading thread's two masks as fast as it can:

| build          | the thread before   | during the loads | after | best load |
| -------------- | ------------------- | ---------------- | ----- | --------- |
| HEAD (2b34cd3) | 0/0, system-managed | 0/0              | 0/0   | 3.43 ms   |
|                | 1/1, EcoQoS         | 1/1              | 1/1   | 3.37      |
| this           | 0/0                 | 1/0, out         | 0/0   | 3.41      |
|                | 1/1                 | 1/0              | 1/1   | 3.43      |

(ControlMask/StateMask; the poller also saw each thread's own state
between the loads.) With the file in the page cache the checks take
3.4 ms, under EcoQoS or not: the 9950X has no cores Windows calls
efficient, so EcoQoS moves only its clock, and 3.4 ms is far from the
3.8 s seen. What that start spent its time on is not known; neither a
load from a file not yet cached nor a chip with efficient cores, where
EcoQoS moves threads, was measured.

## 2026-10-28 - each chunk's decoder beside the next chunk's encoder (hypothesis)

pk_asr_run takes one chunk at a time: its features, its encoder, then its
decoder, whose search runs a token's LSTM and a step's joint one after
another, the widest products split over four threads (PK_DEC_THREADS)
while the others wait. test.wav is three chunks (20.0, 27.8 and 12.0 s;
71, 117 and 44 tokens), and the decoder's part of a run, from the
PROFILE=1 runs of the entries above (d648b27's tree; the decoder is the
same at 25ca5e6):

| board                    | threads | the decoder, ms a run | of the run                |
| ------------------------ | ------- | --------------------- | ------------------------- |
| 9950X, Linux, clang 21   | 16      | 11.7-11.9             | 5.1-5.4% of 0.208-0.212 s |
|                          | 8       | 10.9-11.0             | 4.7%                      |
|                          | 1       | 22.1 (cb12bab)        | 1.7%                      |
| 9950X, Windows, clang 23 | 16      | 10.2                  | 4.7%                      |
| GB10, its X925s          | 10      | 16.3-17.7             | 3.9-4.1%                  |
| M4 Pro                   | 8       | 18.7                  | 3.8-3.9%                  |
| 12900HK (storage1)       | 14      | 25.1-25.5             | 3.1%                      |
|                          | 1       | 34.2-36.2             | 1.2%                      |
| Pi 5 (pi5c)              | 4       | 139.5-144.2           | 3.8-4.0%                  |
| Pi 4                     | 4       | 551-554               | 2.9%                      |

A chunk's search starts from a zero state and reads nothing of the
encoder's but the joint's encoder half of its own frames, which one
product makes for every frame before the search starts: Te x J floats,
0.96 MB for 30 s. So chunk i's search can run while chunk i+1's
features and encoder do, if the two chunks' joint halves are kept apart.

The hypothesis: pk_asr_run_chunks(a, x, chunks, n, fn, arg) runs the
loop itself. Chunk 0's encoder; then for each chunk i, its search on the
pool's last thread beside chunk i+1's features, encoder and joint half
on the others, and fn(arg, i, its tokens) once both are done; the last
chunk's search as now, on four threads. Beside the encoder the search
splits nothing, its products whole on its own thread. That thread is one
of the encoder's, except where the transcriber runs on its fast kind
alone (a GB10's X925s, an M4 Pro's P-cores where the race keeps them), and
there it is an idle one. The encoder's race (encoder.c, layers) waits for
the search first, so that each side has the threads it names. pk_asr_run
stays as it is; pktito-c's transcription and bench take the new call,
and --stream keeps pk_asr_run, its next stretch not yet heard.

No bits change: a product computes every output element whole in one
item, so the search's arithmetic is the same on one thread as split over
four, and its input is its own chunk's alone.

Expected on test.wav: the searches of chunks 0 and 1, 188 of the 232
tokens (81%), hide behind the encoders of chunks 1 and 2, which take 4
to 14 times as long as the search does on one thread (on the 9950X at 16
threads, about 97 ms against 6.8, and 42 against 11.1). What is lost is
one of the encoder's threads for the search's one-thread time, where
that thread is the encoder's: 22.1 x 0.81 / 16 = 1.1 ms on the 9950X at
16 threads and 2.2 at 8. So on the 9950X at 16 threads 0.81 x 11.8 - 1.1
= 8.5 ms (4%), at 8 6.7 ms (3%), on Windows at 16 about 3.7%; the GB10,
and an M4 Pro on its P-cores, the whole 81%, 3 to 3.4%, if the search's
thread lands on a core the encoder isn't using; the 12900HK at 14
threads 18.5 ms (2.3%); the Pis at 4 threads, where the search on one
thread may take 1.5 to 2 times its four threads' time and a quarter of
the encoder goes for it, 1.5 to 1.9% (Pi 5) and 1.2 to 1.5% (Pi 4). At
one thread level: the search runs after the next chunk's encoder instead
of before it, the same work. A longer recording hides nearly all of its
decoder: test.wav ten times over, in about 25 chunks, 96%.

Risks: beside the encoder, which streams 600 MB of weights a chunk, the
search reads the LSTM's 6.5 MB a token from farther out than its own
22 ms has them, and takes some of the encoder's bandwidth; on the GB10
the scheduler may put the search on an X925 and an encoder thread on an
A725. The memory is a second joint half, 0.96 MB with 30 s chunks.

Kept if the bench moves by more than its spread on the 9950X under two
compilers and on the boards, with none slower by more than its own; the
bits checked as for the fused passes (make check-c; test.wav's --json at
every thread count from 1 to 32; --stream; make check-tsan).

## 2026-10-28 - each chunk's decoder beside the next chunk's encoder (result: kept)

The bits, on the 9950X: test.wav's --json through v2 and v3 the bytes of
test.v2.json and test.v3.json at every thread count from 1 to 32;
--stream through both the bytes of be4b58a's at 1, 2, 3, 8 and 16
threads; long10.wav's --json (test.wav ten times over: 600 s, 22 chunks,
2303 tokens) the bytes of be4b58a's; make check-c on Linux (gcc 15) and
Windows (llvm-mingw; v2), make check-tsan clean, and the TSan build at
1, 2 and 3 threads giving test.v2.json's bytes. On the GB10 (gcc 13.3)
make check-c with both models, make check-tsan clean, and the TSan build
at 1, 2, 3, 10 and 20 threads the same bytes. Every board's builds gave
test.v2.json's bytes before their rounds.

The 9950X, in pinfer's quiet window (13:37-13:42): be4b58a (base) and
this tree (new), test.wav through v2, best of 5, four interleaved rounds
at 16 and 8 threads and three at one; long10.wav two rounds at 16:

|                             | threads | base           | new          | new against base, a round |
| --------------------------- | ------- | -------------- | ------------ | ------------------------- |
| Linux, clang 21             | 16      | 0.212 s (1.4%) | 0.205 (1.0%) | -3.53% (-4.23 to -1.90)   |
|                             | 8       | 0.218 (11.0%)  | 0.210 (6.7%) | -3.66% (-12.55 to +3.72)  |
|                             | 1       | 1.322 (0.2%)   | 1.319 (0.4%) | -0.30% (-0.38 to +0.08)   |
| Linux, gcc 15               | 16      | 0.212 (2.8%)   | 0.209 (0.5%) | -1.88% (-4.13 to -1.42)   |
|                             | 8       | 0.245 (3.7%)   | 0.217 (0.5%) | -11.01% (-12.50 to -9.21) |
|                             | 1       | 1.388 (0.5%)   | 1.390 (0.6%) | +0.14% (-0.79 to +0.29)   |
| Windows, clang 23           | 16      | 0.197 (3.1%)   | 0.185 (3.2%) | -5.60% (-7.61 to -1.57)   |
|                             | 8       | 0.206 (3.9%)   | 0.202 (3.5%) | -3.15% (-4.69 to +0.49)   |
|                             | 1       | 1.296 (0.2%)   | 1.294 (0.2%) | -0.15% (-0.15 to -0.08)   |
| long10.wav, Linux, clang 21 | 16      | 2.090 (0.2%)   | 2.014 (0.3%) | -3.61% (-3.87 to -3.35)   |
| long10.wav, Windows         | 16      | 1.936 (0.7%)   | 1.867 (0.2%) | -3.59% (-3.86 to -3.32)   |

(the medians, each with its rounds' range over the median; a round's
change is new's time over base's in that round, their median and range.)
PROFILE=1 builds, two runs each turned, the stages' means, ms a run (gcc
15's in a second window, 13:50):

|                 | threads | the decoder, base and new | the mel and encoder stages, new less base | the run                |
| --------------- | ------- | ------------------------- | ----------------------------------------- | ---------------------- |
| Linux, clang 21 | 16      | 11.8, 2.8                 | -1.8                                      | 210.5 to 203.5 (-3.3%) |
| Linux, gcc 15   | 16      | 11.8, 2.8                 | -1.1                                      | 217.0 to 210.5 (-3.0%) |
| Windows         | 16      | 10.7, 2.2                 | +1.6                                      | 193.0 to 188.0 (-2.6%) |
| Linux, clang 21 | 8       | 10.9, 2.5                 | +19.7                                     | 217.5 to 211.5 (-2.8%) |
| Linux, gcc 15   | 8       | 11.0, 2.6                 | +21.0                                     | 242.5 to 240.5 (-0.8%) |
| Windows         | 8       | 9.8, 2.1                  | +5.6                                      | 205.5 to 204.0 (-0.7%) |

The boards, static generic builds as before (arm64: Ubuntu 22.04's
aarch64 gcc 12.3 and clang 21.1.8; storage1: gcc 15.2 and clang 21.1.8;
the M4 Pro its own Apple clang 21 builds), test.wav at the default
threads, interleaved rounds, best of 5:

| board                    | threads               | compiler       | base           | new            | new against base, a round       |
| ------------------------ | --------------------- | -------------- | -------------- | -------------- | ------------------------------- |
| GB10, 8 rounds           | 10 of 20              | gcc 12         | 0.397 (3.8%)   | 0.391 (2.0%)   | -2.01% (-3.45 to -1.26)         |
|                          |                       | clang 21       | 0.395 (2.3%)   | 0.384 (3.9%)   | -2.77% (-5.06 to -1.53)         |
|                          | long10.wav, 3         | gcc 12         | 4.019 (0.2%)   | 3.917 (1.2%)   | -2.47% (-2.73 to -1.42)         |
| M4 Pro, 6 rounds, in use | 12, the race's        | Apple clang 21 | 0.459 (7.0%)   | 0.449 (8.2%)   | -2.58% (-3.38 to -1.55)         |
|                          | 12                    |                | 0.463 (7.6%)   | 0.449 (8.0%)   | -2.57% (-3.44 to -1.62)         |
|                          | 8                     |                | 0.477 (10.9%)  | 0.471 (11.3%)  | -1.66% (-2.57 to -1.05)         |
| 12900HK (storage1), 6    | 14                    | gcc 15         | 0.822 (0.9%)   | 0.813 (1.1%)   | -1.27% (-1.83 to -1.09)         |
|                          |                       | clang 21       | 0.817 (1.0%)   | 0.806 (0.4%)   | -1.22% (-1.71 to -0.98)         |
|                          | long10.wav, 2         | gcc 15         | 8.134 (0.6%)   | 8.018 (0.0%)   | -1.42% (-1.69 to -1.15)         |
| Pi 5 (pi5c), 6           | 4                     | gcc 12         | 3.641 (0.3%)   | 3.632 (0.3%)   | -0.16% (-0.60 to -0.05)         |
|                          |                       | clang 21       | 3.630 (0.3%)   | 3.617 (0.5%)   | -0.36% (-0.58 to +0.06)         |
| Pi 4, 4                  | 4                     | gcc 12         | 18.827 (0.7%)  | 18.681 (0.8%)  | -0.72% (-1.16 to -0.16)         |
|                          |                       | clang 21       | 18.776 (1.1%)  | 18.655 (0.4%)  | -0.63% (-1.28 to -0.59)         |
| Pi 3, 3                  | 4                     | gcc 12         | 49.345 (13.0%) | 49.071 (13.0%) | -0.56% (-0.56 to -0.55)         |
|                          |                       | clang 21       | 49.543 (4.7%)  | 49.320 (0.9%)  | -0.19% (-0.53 to +3.68)         |
|                          | 15 pairs, single runs | gcc 12         | 50.57 (0.9%)   | 50.16 (1.4%)   | -0.79% (-1.42 to +0.26), a pair |

PROFILE=1 (gcc 12 on the arm64 boards, clang 21 on storage1, Apple clang
on the M4 Pro), two runs each, the Pi 3's one:

| board   | threads  | the decoder, base and new | the mel and encoder stages, new less base | the run                    |
| ------- | -------- | ------------------------- | ----------------------------------------- | -------------------------- |
| GB10    | 10 of 20 | 17.4, 3.9                 | +2.4                                      | 401.5 to 390.5 (-2.7%)     |
| M4 Pro  | 12       | 18.8, 4.2                 | +4.6                                      | 468.5 to 456.5 (-2.6%)     |
|         | 8        | 18.8, 4.2                 | +8.0                                      | 478.0 to 472.5 (-1.2%)     |
| 12900HK | 14       | 25.2, 6.3                 | +8.2                                      | 811.0 to 803.5 (-0.9%)     |
| Pi 5    | 4        | 138.4, 28.6               | +122.2, the subsampling +69.0             | 3644.5 to 3630.0 (-0.4%)   |
| Pi 4    | 4        | 555.1, 121.6              | +314.3, the subsampling +193.3            | 18835.0 to 18779.5 (-0.3%) |
| Pi 3    | 4        | 1120.6, 250.1             | +581.2, the subsampling +330.1            | 49478.0 to 49198.0 (-0.6%) |

pi5-8gb's rounds are not here: its runs took 4.69 to 5.75 s where they
took 4.15 to 4.20 this morning, with spreads of 7 to 19% and rounds
from -14% to +10%, nothing else running and the board not throttled.

pi3 reached its soft temperature limit in the first round (70 C on this
board, throttled=0x80008), where its firmware holds the ARM clock at 1.2
GHz; the round's first builds ran partly at 1.4 GHz, which the ranges
carry. After the rounds, fifteen pairs of single runs (-v's
transcription time), base and new under gcc 12, the pair's order turned
each time, the ARM clock read every half second through each
(vcgencmd measure_clock, 94 to 96 samples a run): every sample read
1200 MHz, so the times are the cycles' measure as well. New was faster
in 14 of the 15 pairs, -0.75% at the mean (sd 0.43).

What the change takes away is the same everywhere: the decoder's wait
falls to a fifth or a quarter of what it was, the last chunk's 44 tokens
(19%) and the joint halves. What it costs is where the pool's last thread
is one the encoder had, and where the search's reads (the LSTM's 6.5 MB
a token, from DRAM once a layer's weights have passed through the
caches) share a memory path with the encoder's. The GB10's last thread
is one its X925s leave idle (its race keeps 10 of 20), and its encoder
lost 2.4 ms; the 9950X at 16 threads, across two CCDs, lost none. At 8
threads, on one CCD, its encoder lost 5.6 ms on Windows and 20 under
WSL, two thirds of it in the feed-forward, the products most bound by
bandwidth. The M4 Pro at 8 threads, its P-cores, lost nearly twice what
it did at 12. A Pi 5's four cores give the search one of the encoder's,
and its encoder lost more than the 110 ms the decoder gave back, most of
it in the subsampling, the stage beside which each search starts; its
best of 5 is 0.2 to 0.4% ahead and its stages' means 0.3% behind: level.
A Pi 4's encoder lost 314 ms of the 434 its decoder gave back, 193 of
them in the subsampling, and every round was faster, by 0.6 to 0.7% at
the medians, inside spreads of 0.4 to 1.1%. A Pi 3's lost 581 of 871
ms, 330 in the subsampling, and at its held clock it is 0.8% ahead. At
one thread level on every system, as expected. Longer recordings keep
the gain: long10.wav 3.6% on the 9950X, 2.5% on the GB10, 1.4% on the
12900HK.

Against the hypothesis: the 9950X at 16 threads 1.9 to 5.6% where it
expected 4% (3.7% on Windows); at 8, 0.7 to 2.8% by PROFILE where it
expected 3%. The gcc build's -11.01% at 8 threads is placement, not the
change: in the PROFILE window both gcc builds took about 0.24 s at 8
threads, the decoder's 8.4 ms taken away in each and 21 given back by
the encoder. The GB10 2.0 to 2.8% (3 to 3.4% expected), the M4 Pro 1.7
to 2.6% (3%), the 12900HK 1.2 to 1.3% (2.3%), the Pis 0.2 to 0.8% (1.2 to
1.9%): the estimate counted a thread's share of the encoder for the
search's time, and left the memory the two share to its risks.

Kept: at 16 threads on the 9950X the runs moved by more than their
spreads under clang on both systems (Linux -3.53% against spreads of 1.0
and 1.4%, Windows -5.60% against 3.1 and 3.2%), and under gcc every
round was faster, by 1.42% or more; long10.wav by 3.6% against spreads
under 1%; the 12900HK's by more than its spreads; every round faster on
the GB10 and the M4 Pro; the Pis level or a little ahead; and nothing
slower by more than its spread.

## 2026-10-28 - blocks of 64 at the caller's choice: a fast mode (hypothesis)

The encoder's activations are int8 in blocks of 32 (README, "Why int8"):
every block's integer sum ends in a convert and a fused multiply-add, and
every block costs the quantizer an absolute maximum and two divisions.
Blocks of 64 halve both, and move transcripts further from float32's,
which is why the default stays 32.

What they cost, measured before this (2026-10-28). tools/quantcheck.py,
the encoder's activations at 64 paired against the engine's 32: v2 over
LibriSpeech's 200 recordings dlogp +0.002 (t +0.8), 3 transcripts
different; v3 over FLEURS' 360 -0.006 (t -1.2), 26 different; the
encoder's error 4.1% against 3.6% and 5.8% against 5.3%. The engine
itself, core/encoder.c's QB at 64 on 33c5e7c (a scratch build), through
tests/wercheck.py against quantcheck's float32:

|                        | v2: WER | differ from float32 | v3: WER | differ from float32 (WER between) |
| ---------------------- | ------- | ------------------- | ------- | --------------------------------- |
| blocks of 32 (33c5e7c) | 1.51%   | 4 of 200            | 4.42%   | 45 of 360 (0.35%)                 |
| blocks of 64           | 1.47%   | 7                   | 4.43%   | 49 (0.50%)                        |

What they buy: the same scratch build against 33c5e7c, test.wav through
v2, best of 5 at the default threads, four interleaved rounds, the order
turned, each base build's --json test.v2.json's bytes:

| board              | threads | compiler       | 33c5e7c | blocks of 64 | a round's change, median (range) |
| ------------------ | ------- | -------------- | ------- | ------------ | -------------------------------- |
| 9950X, Linux       | 16      | gcc 15         | 0.209 s | 0.198        | -5.5% (-5.7 to -3.9)             |
|                    |         | clang 21       | 0.204   | 0.1945       | -4.4% (-5.9 to -3.4)             |
| 12900HK (storage1) | 14      | gcc 15         | 0.809   | 0.764        | -5.6% (-6.2 to -5.1)             |
|                    |         | clang 21       | 0.8055  | 0.7595       | -5.8% (-6.0 to -5.0)             |
| GB10               | 10      | gcc 13         | 0.388   | 0.372        | -3.7% (-4.6 to -3.1)             |
|                    |         | clang 18       | 0.3815  | 0.3655       | -4.6% (-4.7 to -2.7)             |
| M4 Pro, in use     | 12      | Apple clang 21 | 0.422   | 0.401        | -5.0% (-5.4 to -4.1)             |
| Pi 5 (pi5c)        | 4       | gcc 12         | 3.628   | 3.440        | -5.2% (-5.4 to -5.0)             |

And the int8 product alone: q8bench on one core (taskset), the
encoder's three shapes (4096 x 1024, 1024 x 4096, 1024 x 1024) at 256
columns in 64-row slices, best of 5, three interleaved rounds, blocks of
64 against 32, the range over the shapes' medians:

| core                       | the tile at 32         | at 64              | 64 against 32                                                       |
| -------------------------- | ---------------------- | ------------------ | ------------------------------------------------------------------- |
| Zen 5 (9950X)              | zmm, unrolled (as now) | the same, unrolled | +8 to +12% (gcc 15), +5 to +7.5% (clang 21)                         |
| Zen 5, PKTITO_KERNELS=avx2 | VPMADDUBSW, unrolled   | the same           | -5 to -6% (gcc 15), +3 to +4% (clang 21)                            |
| Golden Cove (12900HK)      | AVX-VNNI, unrolled     | the same           | +1 to +2% (gcc 15), -0.7 to +1.1% (clang 21)                        |
| M4 Pro P-core              | SDOT, the assembly     | the C tile         | +8 to +13% (Apple clang 21)                                         |
| X925 (GB10)                |                        |                    | +3.5 to +10% (gcc 13, clang 18)                                     |
| A76 (Pi 5)                 |                        |                    | +5 to +7% (gcc 12)                                                  |
| A72 (Pi 4)                 | ARMv8.0, the assembly  | the C tile         | -4 to -8% (gcc 14); the C tile at 64 against its own 32, +8 to +10% |
| A53 (Pi 3)                 |                        |                    | -2 to 0% (gcc 14); the C tile's, +4 to +5%                          |

The hypothesis: a fast mode, pk_asr_set_fast_mode(a, 1) and pktito-c's
--fast, for a caller who wants the speed more than float32's nearest
transcripts. Off by default, and the default's bits are 33c5e7c's. In it
the encoder's activations are in blocks of 64 wherever a product's input
is whole blocks of 64 (every one of Parakeet's; the tiny model's 32
subsampling channels keep 32), and the decoder's stay a row each.
core/encoder.c's QB becomes a choice the transcriber makes from that.
The slices the fused passes quantize, 64 and 256 of a product's rows,
and the depthwise items' 64 channels are whole blocks of 64 already.
Each x86 tile's unrolled block of 32 becomes a macro, and a block of 64
two of it, which is what the table measured; NEON with dotprod takes
blocks of 64 through its C tile, as measured; the ARMv8.0 loop at 64 is
backend/neon/CLIMB.md's next entry, and until it the A72 and the A53 run
the C tile at 64, slower than their default. AMX's pipeline takes blocks
of 32 only, and at 64 the amx-int8 build runs its zmm tile, unmeasured.
Every backend computes ref's bits in each mode: kcheck learns blocks of
64, and make check-c checks --fast's test.wav against ref's
(tests/data/test.v2.fast.json and test.v3.fast.json).

Predicted: --fast against the default as the whole-run table above,
within a point; the default against 33c5e7c level, its bits the same.
The VPMADDUBSW tile's -6% under gcc is to be looked at before the
commit. Kept if --fast is faster than the default by more than the
spread on every board with a dotprod or a VNNI tile, under both
compilers, and the default is level with 33c5e7c.

## 2026-10-28 - the VPMADDUBSW tile's sums kept a chain under gcc (hypothesis)

The fast mode's entry above found the avx2 tile 5 to 6% slower at blocks
of 64 than at 32 under gcc 15, and 3 to 4% faster under clang 21. Its
code (gcc -O3 -S, k_gemm_q8, the four-column tile's block): every
group's VPMADDWD product goes to the stack and the block's 32 (64) are
summed at its end as a tree, 40 stack references in a block of 32 and
104 in a block of 64 - the same in gcc 11.4, 14.3 and 15.2, and with
-fno-tree-reassoc - where clang keeps each column's sum a chain in a
register and has 0 and 2. The sums are int32 and wrap, so every order
gives the same bits, and gcc is free to pick its own; at 32 it costs
gcc's tile, too: q8bench on a Zen 5 core, avx2, 120 GMAC/s under gcc 15
against clang's 130 (the same entry's run).

The hypothesis: an empty asm on each column's sum after each group
(`__asm__("" : "+x"(s[c]))`), which leaves nothing in the instruction
stream but makes the sum a value gcc has to hold in a register there,
so that the block's adds stay the chain they are written as. In a
scratch copy gcc 11, 14 and 15 then have no stack reference in any of
the tile's blocks and 190 instructions in the four-column block of 32
(from 209) and 382 in the block of 64 (from 429); clang's instructions
are the ones it had. The bits are the same: kcheck. Predicted, avx2
forced on the 9950X and on the 12900HK: q8bench under gcc 15 to within
2% of clang's at 32 and at 64, clang's level; a whole run at the
default threads, gcc's faster by the product's gain in the products'
share of the run (make PROFILE=1), clang's level; and the fast mode
then faster than the default under both. Kept if gcc's product and run
move by more than the spread and clang's do not fall. The Zen 2 and
Zen 3 instances, where clang 21's avx2 build was 4.5 to 5.2% ahead of
gcc 11's (the release builds' entry, 2026-10-27), are the machines this
is for, and are not measured here.

## 2026-10-29 - blocks of 64 at the caller's choice: a fast mode (result: kept)

As the hypothesis has it: pk_asr_set_fast_mode and pktito-c's --fast,
core/encoder.c's qb(a, n) 64 wherever n is whole blocks of 64 in the
mode and 32 otherwise, the decoder a row a block in both. kcheck's 1779
cases are 1906: the quantizer at blocks of 64 on 30 shapes, the int8
product at 64 on 60, and the model's matrices against real activations
at 64. check-c holds --fast's test.wav to ref's for each model
(tests/data/test.v2.fast.json, test.v3.fast.json), and passes, with
backend/neon's loop at 64 (the commit after this one) in the tree, on
the 9950X (gcc 15.2), the 12900HK (gcc 15.2), the GB10 (gcc 13.3), pi5c
(gcc 12.2; v2 alone, the board's one model), pi4 and pi3 (gcc 14.2) and
the M4 Pro (Apple clang 21); kcheck there gives ref's bits on every
backend each of those CPUs has. This commit's own tree passes check-c
on the 9950X and the GB10 (neon and neon-dp), its build gives ref's
test.wav transcripts in both modes on pi4 and pi3, and on the 9950X
under clang 21.1.8 too, under each of avx512-vnni, avx2-vnni and avx2,
with kcheck's 1906 cases.

tests/wercheck.py on the commit's --fast against quantcheck's float32,
as the hypothesis's table's blocks of 64: v2 1.47%, 7 of LibriSpeech's
200 transcripts not float32's (WER between 0.07%); v3 4.43%, 49 of
FLEURS' 360 (0.50%). Every one of the 560 is the scratch build's.

Where an x86 tile's two sizes go took four builds. Each block of 32 is a
macro, PK_Q8_BLOCK32, eight groups at constant offsets, and a block of
64 is two of it; what differs is where the choice between them is made.
Whole runs as the hypothesis's: test.wav through v2, best of 5 at the
default threads (16 and 14), interleaved rounds (4 to 6), the order
turned each round; a build's change against 33c5e7c (base) a round,
median (range):

| build: the tiles                                                                      | 9950X: default, gcc 15 / clang 21              | --fast against the default                     | 12900HK: default                            | --fast                                      |
| ------------------------------------------------------------------------------------- | ---------------------------------------------- | ---------------------------------------------- | ------------------------------------------- | ------------------------------------------- |
| new: one tile a variant, 32, 64 or a loop chosen as it runs                           | +0.5% (+0.5 to +1.9) / +1.2% (+0.5 to +1.5)    | -6.4% (-8.3 to -4.8) / -3.9% (-5.8 to -3.4)    | +1.5% (+1.1 to +1.9) / -0.3% (-0.9 to 0.0)  | -7.2% (-8.0 to -6.8) / -5.5% (-5.7 to -4.6) |
| qb: a tile for each size, chosen a panel at a time, the size a constant               | -1.9% (-2.8 to -1.4) / +23.5% (+22.9 to +25.7) | -5.3% (-5.4 to -3.9) / -17.4% (-18.5 to -16.5) | -1.6% (-2.2 to -1.0) / -1.7% (-2.1 to -1.4) | -5.4% (-5.8 to -4.9) / -5.5% (-5.6 to -5.1) |
| fa: the default's tile as at 33c5e7c; the fast mode's its own function, 64 a constant | 0.0% (-1.9 to +1.0) / -0.5% (-2.4 to +1.0)     | -6.7% (-8.5 to -6.2) / +2.5% (-0.5 to +2.5)    | 0.0% (-0.5 to +0.5) / -0.2% (-0.6 to -0.1)  | -7.4% (-7.7 to -7.0) / -6.7% (-6.9 to -6.3) |
| fb: as fa, the fast tile choosing 32, 64 or the loop as it runs                       | +0.5% (0.0 to +1.4) / 0.0% (-1.4 to +1.0)      | -5.2% (-8.0 to -5.2) / -4.9% (-5.9 to -4.4)    | -0.1% (-0.2 to +0.1) / -0.2% (-0.9 to +0.1) | -6.0% (-6.4 to -5.2) / -5.3% (-5.8 to -4.4) |

new: gcc 15 merged the tile's 64 and 32 paths' last six groups, and the
32's loop jumped into the 64's for them; q8bench at 32 on a 12900HK
P-core 1.2 to 5.2% below 33c5e7c's in two sittings (one shape level in
one). qb: clang 21's zmm tile at 32 with the size a constant kept its
column pointers on the stack, the product 31% slower on a Zen 5 core.
fa: the same of clang's zmm tile at 64, its two eleven-column blocks of
176 VPDPBUSDs with 84 and 160 stack references where the choice made as
the loop runs has 33 and 18 (objdump -d), and q8bench's 64 2.9 to 6.0%
below its 32. fb gives clang's fast tiles new's loops, block for block
the same products, instructions and stack references, and gcc's lose to
fa's: in fb's sitting on the 12900HK, fa's fast mode is -7.0% (-7.5 to
-6.2) and -6.8% (-7.0 to -6.5) against fb's default, under gcc and
clang; on the 9950X fa's is -7.6% (-8.5 to -7.1) under gcc.

Kept: the default's tiles fb's (fa's under clang instruction for
instruction, under gcc to within a few instructions a block), the fast
mode's ymm tiles fa's (64 a constant), and its zmm tile fb's (choosing as
it runs). Each kept object's tiles are those builds' instruction for
instruction (objdump -d, every block of 8 or more products), gcc's ymm
VNNI fast tile up to the names of its registers. The kept build itself
on the 12900HK, and the rows above elsewhere: --fast against the default

| board                                        | threads | compiler       | default | --fast | change, median (range) |
| -------------------------------------------- | ------- | -------------- | ------- | ------ | ---------------------- |
| 9950X, Linux (zmm, fb's)                     | 16      | gcc 15.2       | 0.211 s | 0.199  | -5.2% (-8.0 to -5.2)   |
|                                              |         | clang 21.1     | 0.205   | 0.195  | -4.9% (-5.9 to -4.4)   |
| 12900HK, storage1 (ymm VNNI, the kept build) | 14      | gcc 15.2       | 0.801 s | 0.748  | -6.6% (-7.4 to -6.3)   |
|                                              |         | clang 21.1     | 0.7995  | 0.7465 | -6.6% (-7.1 to -6.0)   |
| GB10                                         | 10      | gcc 13.3       | 0.3895  | 0.3755 | -3.9% (-5.2 to -2.8)   |
|                                              |         | clang 18       | 0.3885  | 0.3710 | -4.3% (-5.2 to -2.6)   |
| M4 Pro, in use                               | 12      | Apple clang 21 | 0.4305  | 0.4105 | -4.5% (-6.1 to -3.4)   |
| Pi 5 (pi5c)                                  | 4       | gcc 12.2       | 3.676   | 3.4805 | -5.3% (-5.5 to -5.3)   |
|                                              |         | clang 21.1     | 3.664   | 3.3935 | -7.3% (-7.7 to -7.2)   |
| Pi 4, ARMv8.0 (the C at 64)                  | 4       | gcc 14.2       | 18.742  | 19.692 | +4.9% (+4.8 to +5.4)   |
| Pi 3B+, ARMv8.0 (the C at 64)                | 4       | gcc 14.2       | 48.981  | 49.507 | +1.1% (+1.0 to +1.2)   |

and the default against 33c5e7c within its spread on every board: the
9950X +0.5% (0.0 to +1.4) and 0.0%, the 12900HK -0.2% (-0.5 to 0.0) and
-0.3% (-0.4 to +0.5), the GB10 -0.2% (-1.8 to +0.5) and +0.6% (-1.0 to
+1.6), the M4 Pro 0.0% (-0.9 to +0.9), pi5c +0.1% (-0.1 to +0.2) and
+0.4% (+0.1 to +0.4). On the dotprod boards the build is new, whose NEON
objects are this commit's. Without dotprod the ARMv8.0 tile takes blocks
of 64 in its C, and the fast mode is slower, as the hypothesis said: the
Pis' rows are against the default of backend/neon/CLIMB.md's loop at 64
(its hypothesis, 2026-10-28), whose block of 32's loop is this commit's,
the same rounds (pi4 3, pi3 2, the order turned; pi3 at its 70 C soft
limit, its clock moving between runs).

The int8 product at the kept tiles, q8bench on one core, the range over
the three shapes' medians, 64 against 32: the 9950X's zmm +8.7 to +9.6%
under gcc 15 and +4.3 to +7.3% under clang 21 (fb); the 12900HK's ymm
VNNI on a P-core +1.5 to +2.3% under gcc (+4.6 to +6.2% in fa's
sitting) and +4.8 to +7.0% under clang (the kept build); avx2 forced,
VPMADDUBSW, +2.6 to +4.0% and +2.2 to +4.5% on the 9950X (fa) and +3.7
to +4.1% and +3.7 to +4.3% on the 12900HK (the kept build). There the
fast mode's whole run is -1.1% (-3.9 to +0.4) and -0.8% (-2.5 to +1.0) on
the 9950X, within its spread, and -3.0% (-3.2 to -2.7) and -2.4% (-2.9 to
-2.3) on the 12900HK.

Not settled: gcc 15's zmm tile, whose fast mode would be 2.4 points
faster with fa's constant, where clang's would be 7.4 points slower. Both
compilers' best is two different forms of the same C, so this is the
climb the release builds' entry (2026-10-27) names: the block loop in
assembly, as backend/neon's ARMv8.0 tile now is. Nor AMX: its pipeline
takes blocks of 32, and in the fast mode the amx-int8 build runs the zmm
tile, unmeasured.

## 2026-10-29 - the VPMADDUBSW tile's sums kept a chain under gcc (result: kept)

The empty asm as the hypothesis has it, in the fast mode's tree (the
entry above), against the same tree without it (nobar: new, the entry
above's first build, less the asm) and against 33c5e7c. gcc 15's tile
has no stack reference in a block of 32 (objdump -d: 151 instructions in
the three-column block, 24 VPMADDUBSWs, and 188 in the four-column one,
from 158 with 26 stack references and 213 with 46) and 4 in a block of
64; clang 21's 156 and 199 with one each, from 154 and 208 with 0 and 5,
the block of 32 now PK_Q8_BLOCK32, which clang orders a little
differently. kcheck: ref's bits, 1906 cases, under both.

avx2 forced (PKTITO_KERNELS=avx2), test.wav through v2, best of 5 at the
default threads, 4 interleaved rounds, against nobar:

| board   | gcc 15.2: default     | --fast                  | clang 21.1: default  |
| ------- | --------------------- | ----------------------- | -------------------- |
| 9950X   | -9.7% (-10.4 to -7.6) | -13.6% (-15.7 to -10.4) | +0.9% (-1.7 to +2.3) |
| 12900HK | -5.5% (-6.4 to -5.0)  | -12.0% (-12.2 to -10.7) | +0.5% (+0.1 to +0.6) |

and the kept build against 33c5e7c: gcc -8.9% (-11.5 to -6.9) on the
9950X (fa's sitting, its tile the kept one's to within an instruction)
and -5.9% (-6.2 to -5.4) on the 12900HK, clang -1.5% (-5.0 to +0.6) and
-1.6% (-1.8 to -1.3). Without the asm gcc's fast mode was slower than
its default, +3.2% (+0.4 to +6.0) and +3.6% (+1.7 to +4.0); with it
-1.1% (-3.9 to +0.4) on the 9950X, within the spread, and -3.0% (-3.2 to
-2.7) on the 12900HK, where clang's is -2.4% (-2.9 to -2.3).

q8bench on one core, GMAC/s, the three shapes' medians: on a Zen 5 core
gcc's tile at 32 from 119.5-120.3 to 131.5-132.9 (+9.8 to +10.5%) and at
64 from 112.2-115.8 to 134.3-136.9 (+18.2 to +19.7%), where clang's is
131.8-133.2 and 135.2-139.4: level. On the 12900HK's P-core 33c5e7c's
and the kept build, gcc's and clang's, 89.5 to 90.5 at 32, the tile
there at its ports' rate with the asm or without; the run's 5.5% is the
other cores', the E-cores' presumably (not measured alone). As predicted
but for that: gcc's product to within 2% of clang's on the Zen 5,
clang's level, and the fast mode faster than the default under both,
beyond the spread on the 12900HK. Kept: gcc's product and run move by more
than the spread, and clang's do not fall.

## 2026-10-29 - the ymm tiles' blocks of 32 a constant in the default (hypothesis)

The fast mode's entry above measured a build, qb, whose every tile took
its block size as a constant: tiles for each of 32, 64 and the decoder's
rows, chosen a panel at a time. Its default against 33c5e7c on the
12900HK, whose products are the ymm VNNI tile's: -1.6% (-2.2 to -1.0)
under gcc 15 and -1.7% (-2.1 to -1.4) under clang 21, 6 rounds, where
the kept build's is -0.2% (-0.5 to 0.0) and -0.3% (-0.4 to +0.5); with
avx2 forced, the VPMADDUBSW tile, -6.2% (-7.1 to -5.5) and -1.8% (-2.1
to -1.5) against the kept build's -5.9% (-6.2 to -5.4) and -1.6% (-1.8
to -1.3), the empty asm's gain in both. qb's zmm tile at 32 was gcc's
-1.9% (-2.8 to -1.4) and clang's +23.5% on the 9950X, which is why the
kept zmm tile chooses as the loop runs; the kept ymm tiles' default
does too, its block loop testing qb == 32 each block.

The hypothesis: the ymm tiles (avx2-vnni's and avx2's) take the block
size as a parameter, 32, 64, or 0 for whatever a->qb is (the decoder's,
a row a block, as a loop), and k_gemm_q8 picks one of three functions
by a->qb: k_gemm_q8_32, k_gemm_q8_64 as now, and the default's for any
other size. The zmm tile as it is. The bits are the same: kcheck.

Predicted: on the 12900HK the default 1 to 2% faster than the kept
build under both compilers, as qb's, and --fast's time level; with avx2
forced the default 0 to 0.5% faster. The 9950X runs the zmm tile, which
this leaves as it is. Kept if the 12900HK's default moves by more than
the spread under both compilers.

## 2026-10-29 - the ymm tiles' blocks of 32 a constant in the default (result: kept)

As the hypothesis has it: the ymm tiles take QB, 32, 64 or 0 (a->qb's,
as a loop), and k_gemm_q8 picks k_gemm_q8_32, k_gemm_q8_64 or the
default's for any other size; the zmm tile as it was. In the objects
(objdump -d, the blocks of 8 or more products, addresses and jump
targets taken out) the zmm tiles and the fast mode's ymm tiles are the
kept build's instruction for instruction, under gcc 15 and clang 21. At
32 gcc's tiles now finish each block in the block's own basic block,
where the kept build's finished it in another: the VNNI tile's
three-column block 149 and 157 instructions with 10 and 7 stack
references, from 103 and 103 with none. clang's finished in the block
already, and its three-column blocks are 153 and 185 instructions with 4
and 34 stack references, from 130 and 135 with 3 and 3. kcheck's 1906
cases give ref's bits on every backend of the 9950X and the 12900HK,
under gcc 15.2 and clang 21.1.8 on the 9950X, and check-c passes on both
(gcc 15.2); every test.wav transcript is ref's under each of the 9950X's
backends, in both modes.

The 12900HK (storage1), test.wav through v2, best of 5 at 14 threads, 6
interleaved rounds, the order turned, against the kept build (de85e2a)
under the same compiler, a round's change, median (range):

| compiler                | default: de85e2a | QB     | change               | --fast: de85e2a | QB     | change               |
| ----------------------- | ---------------- | ------ | -------------------- | --------------- | ------ | -------------------- |
| gcc 15.2                | 0.805 s          | 0.7905 | -1.9% (-2.5 to -1.5) | 0.7485          | 0.7460 | -0.3% (-0.7 to +0.5) |
| clang 21.1              | 0.799            | 0.789  | -1.2% (-1.7 to -0.8) | 0.7465          | 0.7460 | +0.1% (-0.1 to +0.5) |
| gcc 15.2, avx2 forced   | 1.460            | 1.461  | +0.1% (-0.3 to +0.3) |                 |        |                      |
| clang 21.1, avx2 forced | 1.4605           | 1.4535 | -0.5% (-0.6 to -0.2) |                 |        |                      |

As predicted: the default 1.2 to 1.9% faster under both compilers, the
fast mode level, avx2 level to 0.5% faster. q8bench on a P-core, GMAC/s
at 32 over the three shapes: gcc's 218.2, 208.4 and 219.9 against 218.8,
207.9 and 219.8, level; clang's 221.2, 214.6 and 226.2 against 213.6,
197.1 and 215.3, +3.6 to +8.9%. gcc's run gains where its P-core's
product does not, the E-cores' presumably, as with the VPMADDUBSW tile's
asm above. The fast tiles, the kept build's instruction for instruction
at other addresses, ran 3.1 to 3.4% below the kept build's at 64 in
gcc's q8bench and 0.3 to 5.4% above in clang's, where the fast mode's
whole runs are level: the same instructions, so a few percent of one
core's product here is presumably where the code lies. The 9950X runs
the zmm tile, which this leaves as it was. Kept: the default moves by
more than the spread under both compilers.

## 2026-11-02 - a recording's chunks several at once, each on its share of the threads (hypothesis)

pk_asr_run_chunks takes a recording's chunks one at a time, each on every
thread, its search beside the next one's encoder (above, 2026-10-28). A
chunk keeps few of many threads busy: each pass is a job over the pool, a
layer a dozen of them back to back, and every job waits for its slowest
item. pktito-mac timed pk_asr_transcribe's steps against the process's CPU
time over AliceBench's chapters (d2c70f0, the v2 model; ane-inflight's
tools/ane/CLIMB.md, "Where a run's time goes now, by machine"): the M5
Ultra's CPU path had 20.8 of its 36 cores busy, 22 during the encoder,
the M4 Pro 9.5 of 12, a Pi 5 3.9 of 4.

What running several chunks at once would give, measured first as
processes. K pktito-c processes (d2c70f0) ran at once, each `-t T` over
the same recording: the first 300 s of AliceBench's chapter 1, 11 chunks
of 20.8 to 28.7 s, through v2 at its defaults. Each process timed its own
transcription (-v, its model's load left out); the rate is K x 300 s over
the slowest. Best of 3 interleaved rounds after an untimed run (2 for
the 9950X's second set and the Ultra's last five), within the spread
shown:

| board                                                         | K x T        | x real time | spread | of one transcriber on every core |
| ------------------------------------------------------------- | ------------ | ----------- | ------ | -------------------------------- |
| 9950X (16 cores), gcc 15.2                                    | 1 x 16       | 254.2       | 0.8%   | 1.00                             |
|                                                               | 2 x 8        | 283.0       | 1.4%   | 1.11                             |
|                                                               | 3 x 5        | 309.3       | 0.4%   | 1.22                             |
|                                                               | 4 x 4        | 336.1       | 1.1%   | 1.32                             |
|                                                               | 5 x 3        | 324.0       | 1.3%   | 1.27                             |
|                                                               | 8 x 2        | 344.3       | 1.1%   | 1.35                             |
|                                                               | 16 x 1       | 370.4       | 1.2%   | 1.46                             |
|                                                               | 4 x 8 (SMT)  | 358.2       | 1.8%   | 1.41                             |
|                                                               | 16 x 2 (SMT) | 395.4       | 0.9%   | 1.56                             |
| M5 Ultra (12 + 24 cores), Apple clang 21                      | 1 x 36       | 194.8       | 1.3%   | 1.00                             |
|                                                               | 1 x 24       | 202.7       | 0.0%   | 1.04                             |
|                                                               | 1 x 12       | 175.4       | 0.0%   | 0.90                             |
|                                                               | 2 x 6        | 195.4       | 0.0%   | 1.00                             |
|                                                               | 2 x 18       | 352.9       | 2.3%   | 1.81                             |
|                                                               | 3 x 12       | 411.0       | 0.5%   | 2.11                             |
|                                                               | 4 x 9        | 451.1       | 0.4%   | 2.32                             |
|                                                               | 6 x 6        | 477.5       | 0.5%   | 2.45                             |
|                                                               | 9 x 4        | 473.7       | 0.4%   | 2.43                             |
|                                                               | 12 x 3       | 499.3       | 0.8%   | 2.56                             |
|                                                               | 36 x 1       | 524.0       | 1.6%   | 2.69                             |
| Pi 5 (pi5c, 4 cores), gcc 12.2                                | 1 x 4        | 14.42       | 0.7%   | 1.00                             |
|                                                               | 2 x 2        | 14.49       | 0.6%   | 1.00                             |
|                                                               | 4 x 1        | 13.08       | 1.8%   | 0.91                             |
|                                                               | 3 x 1        | 11.74       | 1.3%   | 0.81                             |
| Pi 4 (Pi 400, 4 cores), gcc 14.2; 4 x 1 and 3 x 1 of 2 rounds | 1 x 4        | 2.869       | 0.8%   | 1.00                             |
|                                                               | 2 x 2        | 2.787       | 0.9%   | 0.97                             |
|                                                               | 4 x 1        | 2.761       | 0.5%   | 0.96                             |
|                                                               | 3 x 1        | 2.221       | 0.2%   | 0.77                             |

v3 on the 9950X has the same shape: 250.0, 280.4, 328.8 and 365.0 at 1 x
16, 2 x 8, 4 x 4 and 16 x 1. On the Ultra two lanes of six threads, a
third of its cores, transcribe as fast as one transcriber on all 36; on
the 9950X four lanes of four give a third more; the Pis have nothing to
gain, and lose 4 to 9% at a thread a lane. A process each holds its own
copy of the weights, where lanes in one process would share them.

The hypothesis: pk_asr_run_chunks, and pk_asr_transcribe through it,
runs a recording's chunks on up to threads / 4 lanes at once (16 at
most), a lane for each four threads, so that a Pi keeps one. Each lane is
a transcriber of its own, the model shared: its pool on its share of the
threads (the remainder to the first lanes), its working memory, its
decoder. Each takes the next chunk as it finishes one and runs its
search after its encoder, on its own threads: at four threads a chunk is
about three times as long as at 16 (0.327 s against 0.107 above) and its
search no longer, so the search's one-thread stretches idle the lane's
other threads for about a percent of its run. The calling thread runs
lane 0, the transcriber itself, and gives each its chunks in order between
its own chunks, the rest once every lane is done; a retry
(core/transcribe.c) runs on lane 0 there, so fn and the retries stay on
the calling thread. The lanes are made the first time a run needs them,
lane j with the most threads any run gives it, and kept with the
transcriber. A run of one lane is the loop above, unchanged, the fast
kind's race included; a run of several suspends the race, whose timings
the other lanes would muddle. A PROFILE=1 build keeps one lane, its stage
times taken on one thread.

How many lanes a run takes: a lane's gain is the board's, and a run's
last round, where lanes with nothing left wait for the others, costs it
some of it. So a run takes, of one to the most, the count whose
schedule ends first: the chunks dealt in order to the lane free first, as
the lanes take them, each its length times a lane's time with K at once,
which is the 9950X's above (1.11, 1.22, 1.32, 1.35 and 1.46 times one
transcriber's rate at 2, 3, 4, 8 and 16 lanes, between them by a straight
line), the least gain measured, so that a run takes lanes only where they
pay on the board that gains least. By lengths, not counts: test.wav's
chunks are 28.6, 28.0 and 3.2 s, and three lanes would wait for the first
on a third of the threads.

No bits change: a chunk's encoder and search are pk_asr_run's on any
threads (pool.h), they read their own chunk's samples alone, and fn has
the chunks in the order it had them, so pk_asr_transcribe's seams and
retries see what they saw.

Expected, simulating each recording's run from the process table above
(each chunk its length times a lane's per-second time with K lanes at
once, dealt as the lanes take them, and Silero's share of a run from
pktito-mac's figures added), over d2c70f0's chunks of the corpora, in x
real time; the simulation's one-lane rate, from the 300 s excerpt, sits
under the chapters' measured one:

| board    | set        | one lane | the rule | each recording's best K, by the board's own times |
| -------- | ---------- | -------- | -------- | ------------------------------------------------- |
| 9950X    | AliceBench | 245.9    | 308.3    | 308.3                                             |
|          | talks      | 245.9    | 295.9    | 295.9                                             |
|          | long40     | 245.9    | 284.6    | 284.6                                             |
|          | test.wav   | 245.9    | 262.1    | 262.1                                             |
| M5 Ultra | AliceBench | 185.9    | 401.9    | 407.1                                             |
|          | talks      | 185.9    | 383.2    | 386.3                                             |
|          | long40     | 185.9    | 378.1    | 384.5                                             |
|          | test.wav   | 185.9    | 312.6    | 312.6                                             |

So: on the 9950X a fifth faster on the chapters, a sixth on the talks and
long40, test.wav 6.6%; on the Ultra twice as fast throughout, test.wav 1.7
times; the Pis as they were. A floor of four chunks a lane in place of
the schedule simulates 265.5x and 260.6x for the 9950X's talks and
long40, and 310.1x and 277.9x for the Ultra's, test.wav one lane on both.

Risks: memory, a lane's working memory each, about 30 MB at 30.72 s, so
the Ultra's nine lanes hold 270 MB more; threads, sum(floor(threads / (j

- 1))) over the lanes, which on the Ultra is 101 and 8 for the lanes'
  drivers, asleep when no run needs them; a chunk's own time, several
  times longer, so fn has its first chunk later; and chips of two kinds of
  core, whose default runs only the fast kind where the race keeps it (the
  GB10's X925s), where every lane would run all of them.

Kept if AliceBench's chapters, the talks and long40 transcribe faster on
the 9950X, under gcc and clang, and on the Ultra, by more than the
run-to-run spread, with no board slower by more than its spread: the
GB10's chapters, and test.wav's bench on the 9950X and the Ultra. The bits
checked: every corpus's transcripts (AliceBench, long40, the talks, both
models) the bytes of d2c70f0's at forced lane counts and at the rule's,
make check-c on the 9950X and the Ultra, and make check-tsan with a run
of lanes.

## 2026-11-02 - a recording's chunks several at once (result: kept)

Built as above: core/asr.c's lanes and lanes_for's schedule. For the forced
counts below, an experiment-only copy took its most lanes from the
environment.

The bits, on the 9950X: every transcript of AliceBench's 12 chapters,
long40 and the talks through both models, 156 in all, is the bytes of
d2c70f0's (its JSON, the run's meta left out) at 2, 3, 5 and 9 lanes
forced with one chunk a lane at least, and at the rule's own counts.
make check-c passes on the 9950X (gcc 15.2) and on the M5 Ultra (Apple
clang 21); make check-tsan is clean with its new run, test.wav in chunks of
4 s on two lanes of four threads; transcheck's new case has test.wav four
times over in chunks of 10 s through two lanes and through one, every
chunk's tokens the same, fn's in order, and a stop after three chunks the
same.

M5 Ultra, v2, each run one process over the set and timed by -v, 2
interleaved rounds with the order turned, the faster (the rounds within
1.4%, but d2c70f0's long40, 9.5% apart, where its race between every core
and the fast kind came out differently from round to round); test.wav's
`bench` in chunks best of 5 in 3 rounds:

| set                               | d2c70f0          | lanes          | change | lanes, 6 at most |
| --------------------------------- | ---------------- | -------------- | ------ | ---------------- |
| AliceBench, 12 chapters, 10,732 s | 53.39 s (201.0x) | 26.35 (407.3x) | 2.03x  | 26.50 (405.0x)   |
| the talks, 26, 5,362 s            | 28.36 (189.1x)   | 14.28 (375.5x) | 1.99x  | 14.11 (380.0x)   |
| long40, 9,252 s                   | 47.46 (194.9x)   | 23.99 (385.7x) | 1.98x  | 24.27 (381.2x)   |
| test.wav, `bench`                 | 0.320 (187.7x)   | 0.180 (334.1x) | 1.78x  |                  |

As predicted, twice as fast, test.wav 1.8 times; six lanes at most level
with the nine the rule allows. The floor of four chunks a lane, built
first in place of the schedule, two rounds the same way: AliceBench
26.32 s (407.7x), the talks 18.15 s (295.4x) on two lanes each; a floor
of two chunks a lane, four lanes at most, gave the talks 14.26 s
(376.0x), what the schedule gives them.

The 9950X in its quiet window, the 6 chapters 1, 2, 5, 6, 11 and 12 (4,353
s), the talks, and long40's even half by chunk count (20 recordings of 3
to 12 chunks, 4,564 s); 2 interleaved rounds, within 0.7%; test.wav's
bench in 4:

| compiler   | set               | d2c70f0          | lanes          | change |
| ---------- | ----------------- | ---------------- | -------------- | ------ |
| gcc 15.2   | 6 chapters        | 16.81 s (259.0x) | 13.78 (315.9x) | 1.22x  |
|            | the talks         | 21.08 (254.4x)   | 17.64 (304.0x) | 1.20x  |
|            | long40, half      | 17.82 (256.1x)   | 15.31 (298.1x) | 1.16x  |
|            | test.wav, `bench` | 0.208 (288.8x)   | 0.195 (307.7x) | 1.07x  |
| clang 21.1 | 6 chapters        | 16.38 (265.8x)   | 13.28 (327.8x) | 1.23x  |
|            | the talks         | 20.61 (260.2x)   | 16.90 (317.3x) | 1.22x  |
|            | long40, half      | 17.35 (263.0x)   | 14.64 (311.7x) | 1.19x  |
|            | test.wav, `bench` | 0.203 (295.6x)   | 0.188 (319.8x) | 1.08x  |

The simulation's 1.25, 1.20, 1.16 and 1.07 under gcc.

The GB10 (spark-b327, gcc 13.3, its vLLM worker resident), the 6 chapters
and 13 of the talks (2,664 s), 2 rounds, the faster (within 2.3%), the
threads -v reports:

| set        | d2c70f0: its race keeps the ten X925s | lanes: 20 threads, five lanes at most | lanes, `-t 10` | lanes, `-t 10` on the X925s (taskset) |
| ---------- | ------------------------------------- | ------------------------------------- | -------------- | ------------------------------------- |
| 6 chapters | 30.91 s (140.8x)                      | 23.90 (182.1x)                        | 29.93 (145.4x) | 29.86 (145.8x)                        |
| 13 talks   | 19.54 (136.3x)                        | 15.27 (174.5x)                        | 18.73 (142.2x) | 18.65 (142.9x)                        |

The A725s, which hold up every job of a transcriber that spans them, add
their share as lanes of their own: 1.29 and 1.28 times the race's ten
X925s. On ten threads two lanes gain 3 to 5%, wherever the ten run.

Memory, the Ultra's AliceBench chapter 10 (1,368 s, 48 chunks, nine
lanes), macOS's /usr/bin/time -l: peak footprint 157 MB a chunk at a
time, 400 MB on the lanes; maximum resident 782 and 1,025 MB. 243 MB for
eight lanes more, 30 MB each.

Kept: every board of 8 threads or more faster by more than its spread,
under both compilers on the 9950X, the GB10's two kinds of core
included, and the Pis on one lane, their path the one-at-a-time loop as
it was. Not measured: the M4 Pro (busy), the 12900HK, and phones of two
or three kinds of core in eight, whose app should time a chapter at
d2c70f0 against the lanes before it takes them.

## 2026-11-02 - the lanes on the M4 Pro and the 12900HK, and a lane's memory (result)

The M4 Pro (Mac16,11: 8 performance cores and 4 efficiency cores, Apple
clang 21.0.0), at its default 12 threads, so three lanes at most. Peter's
Chrome and the Claude app were open (load 2.4 before the run). The sets
were AliceBench's 12 chapters and the 26 talks, through the v2 model,
one process a set, in 3 interleaved rounds with the order turned. The
bench is best of five, twice each.

| set               | d2c70f0          | lanes          | change | each round's     |
| ----------------- | ---------------- | -------------- | ------ | ---------------- |
| AliceBench        | 89.17 s (120.3x) | 81.87 (131.1x) | 1.09x  | 1.03, 1.06, 1.10 |
| 26 talks          | 42.96 (124.8x)   | 41.20 (130.1x) | 1.04x  | 1.05, 1.01, 1.04 |
| test.wav, `bench` | 0.422 (142.3x)   | 0.410 (146.4x) | 1.03x  |                  |

The lanes were faster in every round of both sets, but by less than on
the other boards of many threads. The spread between rounds, the Mac
being in use, was 6% (d2c70f0's AliceBench ran 113.6x to 120.3x).

The 12900HK (6 P-cores, 8 E-cores, gcc 15.2.0, idle), at its default 14
threads, so three lanes at most. The sets were the 9950X's 6 chapters and
half of long40, in 3 interleaved rounds with the order turned. The bench
is best of five, twice each.

| set               | d2c70f0         | lanes         | change | each round's     |
| ----------------- | --------------- | ------------- | ------ | ---------------- |
| 6 chapters        | 62.03 s (70.2x) | 58.39 (74.6x) | 1.06x  | 1.07, 1.04, 1.06 |
| long40, half      | 65.12 (70.1x)   | 62.10 (73.5x) | 1.05x  | 1.05, 1.03, 1.05 |
| test.wav, `bench` | 0.780 (76.9x)   | 0.725 (82.8x) | 1.08x  |                  |

The lanes were faster in every round here too. The M4 Pro and the
12900HK, whose cores are of two kinds and whose default already runs on
all of them, gain least: 4 to 9%, against 16 to 23% on the 9950X.

Memory:

- M4 Pro, chapter 10, /usr/bin/time -l: peak footprint 140 MB a chunk
  at a time and 220 MB on three lanes; maximum resident 765 and 845 MB.
  That is 40 MB a lane.
- 12900HK, chapter 11, GNU time's maximum resident: 714 and 801 MB on
  three lanes, 44 MB a lane.
- 9950X, chapter 10, 16 threads, GNU time's maximum resident: 761.5, 808.0, 851.9
  and 896.1 MB with the lanes held to one through four (a scratch
  build's override of the count), d2c70f0 761.8. That is 44 to 47 MB a
  lane, for lanes of 8, 5 and 4 threads.

reserve() carves 41.5 MB at 30.72 s for v2, plus 0.6 MB a thread, which
these fit. The entry above's 30 MB a lane was the Ultra's footprint;
pktito.h and the README now give about 45 MB.

Not measured yet: the phones.

## 2026-11-02 - Silero's encoder over the transcriber's threads (hypothesis)

pk_asr_transcribe runs the VAD over the whole recording before its first
chunk, on the calling thread alone, while the transcriber's pool waits.
With the lanes it is a larger share of a run than it was. bench's "VAD
more" was 0.010 s against the 9950X's 0.195 s on test.wav (5%), and
0.018 s against the M4 Pro's 0.410 s (4%).

Measured on the 12900HK with a scratch harness (vadsplit, not in the
tree: core/vad.c's block() timed in its two halves, best of 5), over
AliceBench's chapter 1 (640.5 s):

| core            | pk_vad_probs     | front-end | recurrence     |
| --------------- | ---------------- | --------- | -------------- |
| P-core (CPU 0)  | 0.148 s (4,327x) | 0.1055 s  | 0.0425 s (29%) |
| E-core (CPU 16) | 0.325 s (1,974x) | 0.239 s   | 0.085 s (26%)  |

The front-end is the STFT, the four convolutions and the gates' input
half; the recurrence is the hidden half, the cell and the head. The two
halves together gave pk_vad_probs's bits.

The front-end of a block of 32 frames needs nothing from the block
before it but that block's last 64 samples. So the pool can take a
recording's blocks a run at a time, and the calling thread the
recurrence over each run after it. The probabilities stay the same bits:
the same blocks, the same calls on each, only their order between blocks
changed.

Expected: the VAD at 0.29 + 0.71/threads of its time, so 2.1 times as
fast on 4 threads, 2.9 on 14 and 3.2 on 36. A recording would gain by
the VAD's share, 1 to 5%: least on the 12900HK, whose VAD is 1.7% of a
run, most on the Ultra and the 9950X.

Memory: each thread its own block's activations, about 250 KB, and each
run's gates, two blocks a thread at 64 KB each. That is about 380 KB a
thread, which the transcriber keeps with its VAD.

Kept if:

- The probabilities and the transcripts are the bytes they were: check-c's
  test.probs.txt, and the corpus's AliceBench, long40 and talks.
- bench's VAD figure falls on the 9950X, a Pi 5 and an Apple board.
- No recording slows on the Pi 5.

## 2026-11-02 - Silero's encoder over the transcriber's threads (result: kept)

Built as the hypothesis has it, in core/vad.c:

- pk_vad_probs_on runs block()'s encode half over the pool, PK_VAD_RUN
  blocks a thread a run, and step() over each run on the calling thread.
- pk_asr_transcribe keeps its VAD in the transcriber, with a stream's
  activations for each of the pool's threads.
- bench's VAD figure comes from the same call.

The bits:

- transcheck's new case: the recording four times over and a call after
  it, every probability pk_vad_probs's. Two broken contexts fail it.
- check-c: test.probs.txt and the transcripts.
- The corpus's 156 transcripts (AliceBench, long40, the talks, both
  models) are the bytes of d2c70f0's.
- check-tsan is clean.

The VAD alone, over AliceBench's chapter 1 (640.5 s), from a scratch
harness (vadpool: pk_vad_probs against pk_vad_probs_on, interleaved,
best of 5):

| board    | threads | one thread | over the pool |       |
| -------- | ------- | ---------- | ------------- | ----- |
| M5 Ultra | 36      | 0.156 s    | 0.053 s       | 2.93x |
| 12900HK  | 14      | 0.148      | 0.066         | 2.24x |
| 9950X    | 16      | 0.088      | 0.047         | 1.87x |
| Pi 5     | 4       | 0.610      | 0.317         | 1.93x |

This falls short of the hypothesis's 2.9 at 14 threads. The recurrence
is 44% of the VAD on the 9950X (vadsplit there: 0.039 s of 0.090),
against the 12900HK's 29%. And each run ends with the pool parked while
the calling thread runs the recurrence.

The run length, in blocks a thread:

- 12900HK: 2, 4 and 8 took 0.082, 0.075 and 0.066 s.
- 9950X: 2 took 0.053 s and 8 took 0.047.
- Pi 5: 0.314 s at 2 and 0.317 at 8, a run of 8 filling its L3.

So the runs are 8 blocks a thread.

End to end, against lanes (d148a53), through the v2 model, -v's time,
interleaved, the faster:

| board                  | set               | lanes            | vad-pool       | change | each round's                 |
| ---------------------- | ----------------- | ---------------- | -------------- | ------ | ---------------------------- |
| M5 Ultra, 36           | AliceBench        | 26.32 s (407.7x) | 24.74 (433.8x) | 1.06x  | 1.06, 1.06, 1.07             |
|                        | 26 talks          | 14.29 (375.2x)   | 13.40 (400.1x) | 1.07x  | 1.07, 1.07, 1.07             |
| 9950X, 16, gcc 15.2    | 6 chapters        | 14.04 (310.1x)   | 13.77 (316.1x) | 1.02x  | 1.02, 1.03, 1.02, 1.02, 1.02 |
|                        | long40, half      | 15.33 (297.7x)   | 15.10 (302.2x) | 1.02x  | 1.02, 1.02, 1.02, 1.01, 1.01 |
| 12900HK, 14, runs of 2 | 6 chapters        | 58.92 (73.9x)    | 58.85 (74.0x)  | 1.00x  | 1.00, 1.01, 1.00             |
| Pi 5, 4, runs of 2     | chapters 1 and 11 | 91.65 (13.7x)    | 91.25 (13.8x)  | 1.00x  | 1.01, 1.01, 1.00             |

bench's VAD figure on test.wav:

| board   | lanes            | vad-pool       |
| ------- | ---------------- | -------------- |
| Ultra   | 0.015 to 0.016 s | 0.006          |
| 9950X   | 0.010 to 0.011   | 0.007          |
| 12900HK | 0.016 to 0.019   | 0.010 to 0.011 |
| Pi 5    | 0.059            | 0.031          |

bench's best of 5, which times no VAD, was level on the 9950X, the
12900HK and the Pi 5. On the Ultra, over 6 alternated pairs, it ran
0.180 to 0.206 s on lanes and 0.185 to 0.197 on vad-pool, lanes the
faster in 4. That is within the 0.180 to 0.213 that lanes alone ran over
the day, and is not explained.

Memory: the transcriber keeps, with its VAD, a stream's activations for
each thread (330 KB) and a run's gates (512 KB a thread at 8 blocks).
That is 3.4 MB at 4 threads, 13 MB at 16 and 30 MB at 36.

Kept: the bits are unchanged. The VAD ran 1.9 to 2.9 times as fast
wherever it was timed. Recordings ran 1.5 to 2% faster on the 9950X and
6% on the Ultra, and level on the 12900HK and the Pi 5, where the VAD is
under 2% of a run.

## 2026-11-02 - the lanes and Silero's pool on two phones, and the pool on the Neural Engine path (result)

The phones, from android-9950x's runs: a Galaxy S24 Ultra (SM8650,
Snapdragon 8 Gen 3) and a Galaxy S25 Ultra (SM8750, Snapdragon 8 Elite),
on AC. Both ran 8 threads of neon-dp, built with NDK r30's clang 21. The
lanes build was this branch's before its fast-mode fix, which is d148a53's
code in the default mode.

AliceBench's chapter 1 alone (640.5 s), through the v2 model, against a
chunk at a time (d2c70f0). There were 4 rounds, the order turned each
round, with 180 s of rest before each run:

| phone     | a chunk at a time | lanes         | change | each round's           |
| --------- | ----------------- | ------------- | ------ | ---------------------- |
| S24 Ultra | 22.04 s (29.1x)   | 20.65 (31.0x) | 1.07x  | 1.11, 1.09, 1.06, 1.07 |
| S25 Ultra | 17.52 (36.6x)     | 15.78 (40.6x) | 1.11x  | 1.12, 1.14, 1.13, 1.11 |

- The hottest CPU zone was at 38 to 47 C when each run started, except
  the S25's first, which started at 54 C. In its round 3 both runs started
  under 40 C, and lanes was 1.13x there.
- bench on test.wav, best of 5, in the order chunk / lanes / lanes /
  chunk, 30 s apart. The faster of each pair: S24 1.624 -> 1.443 s
  (1.13x), S25 1.236 -> 1.104 s (1.12x).
- The second lane raised VmHWM by 42 MB on the S24 and 39 MB on the S25.
- The 16 transcripts were the same bytes on both phones.

Silero's pool on the same phones, against lanes (d148a53):

- The VAD alone (the vadpool harness over chapter 1, best of 5
  interleaved), with the same bits on both: S24 0.224 -> 0.162 s (1.38x),
  S25 0.166 -> 0.097 s (1.71x).
- bench, in the order lanes / pool / pool / lanes, 30 s apart.
  - S24: 1.422 and 1.460 s against 1.443 and 1.449.
  - S25: 1.122 and 1.269 against 1.145 and 1.096. Its 1.269 started at
    55 C, against 48 C for the first run.
  - Level on both. Its VAD figure went from 0.028-0.032 s to 0.025-0.026
    on the S24, and from 0.033-0.041 to 0.020-0.022 on the S25.

The Neural Engine path, from pktito-mac's runs: the ane branch against
its merge with this branch. These are wall times, the best of 3
interleaved rounds, and every transcript was the same bytes in every
round. The VAD had been 10 to 16% of a run on this path.

| Mac                          | set        | before           | with the pool  | change |
| ---------------------------- | ---------- | ---------------- | -------------- | ------ |
| M5 Ultra                     | AliceBench | 652.7x           | 729.0x         | 1.12x  |
|                              | 26 talks   | 534.0x           | 585.3x         | 1.10x  |
| M4 Pro, in use (load 2 to 3) | AliceBench | 29.93 s (358.6x) | 28.29 (379.3x) | 1.06x  |
|                              | 26 talks   | 17.08 (313.9x)   | 16.25 (330.0x) | 1.05x  |

By pktito-mac's estimate, the VAD that is left is 7 to 9% of a run on
the Ultra and 5 to 7% on the M4 Pro. On the M4 Pro, the Neural Engine's
own calls take about 26 of the 28.3 s.

So, on both phones the lanes were faster in every round, by 1.06 to
1.14x, for 39 to 42 MB. The pool made the VAD 1.4 and 1.7 times as fast
there, and runs were level end to end. On the Neural Engine path it made
runs 1.05 to 1.06x as fast on the M4 Pro and 1.10 to 1.12x on the Ultra.

## 2026-11-03 - pk_gemm's slices whole for every full round, the rest cut by columns (hypothesis)

pk_gemm cuts a product's columns into chunks wherever its slices leave the
pool's last round short (H5, above): every slice in c chunks, and each
chunk's call streams the slice's weights, so every weight is read c times
a chunk. The bits do not depend on the split. The reads do.

When it happens: at 1, 2, 4, 8 and 16 threads a lane the slices make whole
rounds and c is 1. At 5, 6, 7, 9, 10, 12, 14 and 20 threads c is 3 to 7.
With the lanes (2026-11-02: a lane for every 4 threads, nth / k threads
each), runs take those counts on:

- the GB10 (20 cores): two lanes of 10 for test.wav, 7, 7 and 6 in three,
  5 in four;
- the 12900HK (14): 7 a lane in two, 5, 5 and 4 in three, 6 or 14 alone;
- the M4 Pro (12): 6 a lane in two, test.wav's;
- the 9950X and a 16-vCPU Graviton: 6, 5 and 5 in three lanes.

A replica of gemm_then's rule (Python; the items dealt in order to the
first thread free; T 357, test.wav's 28.6 s chunk) reads every weight 4.8
times a chunk at 5, 10 and 20 threads (at 10, 2.8 GB of reads for the
encoder's 576 MB), 2.9 at 6 and 12, 5.3 at 9, and 5.8 at 7 and 14.

What a read costs is bounded on one board. On the GB10 with neon-sve at
ten threads, a build whose tiles read no weights at all ran about 9%
faster (backend/neon-dp/CLIMB.md, 2026-11-02). That was 4.8 reads, one of
which no split avoids: about 2% of a run a read.

The change: the slices dealt whole, every column, for as many full rounds
as they make, and only the slices left over cut by columns, into the count
whose last round is least idle (H5's choice, made over those slices
alone). The leftover chunks are dealt a slice at a time, so that one
slice's chunks run at once and its later reads come from the cache the
cores share. At ten threads a 1024-row product is then 10 whole slices
and 6 in 5 chunks, 40 reads of a slice where it was 80. The feed-forward's
up product is 60 whole and 4 in 5 chunks, 80 where it was 320. In the
replica a weight is read 1.2 times at 5 threads, 1.5 at 6, 1.3 at 7, 1.9
at 10, 1.4 at 12, 1.5 at 14 and 3.4 at 20, and the rounds are as full as
today's within a point, except at 14 threads with 20 s chunks, two points
behind. At 1, 2, 4, 8 and 16 threads the items are today's, in today's
order.

Bits: every output is still one call's. check-c on each board measured,
and on the 9950X `-t` 5 to 14 against test.wav's transcripts too, since
its 16 threads take none of the new path.

Predict, test.wav through v2, best of 5, interleaved against the parent:

- the GB10 at its default (two lanes of ten): neon-sve 2 to 5% faster
  (three reads fewer at under 2% each, the first read, from memory,
  costing more than the rest), neon-dp 1 to 3%, under gcc and clang;
- a four-chunk recording on the GB10 (four lanes of 5): about as much;
- the 12900HK (avx2-vnni, lanes of 7) and the M4 Pro (lanes of 6): 1 to
  3%;
- level where the threads a lane divide the slices, whose items are
  today's: the Pis, and the 9950X at 16 threads in one lane.

The risk: a whole slice of the feed-forward's down product reads T x 4096
bytes of activations through its core's cache, 1.5 MB at T 357, where a
fifth of a slice did. Runs at 4, 8 and 16 threads already do this. Kept if
the GB10 moves past its spread under both compilers and no board measured
falls by more than its spread.

## 2026-11-03 - pk_gemm's slices whole for every full round, the rest cut by columns (result: rejected)

Built as the hypothesis has it, cbc296b; this entry's commit takes it out.
Bits: check-c passes on the 9950X, on the GB10 under gcc 13.3 and clang
18.1, and on the 12900HK under gcc 15.2; on the 9950X test.wav's v2 and v3
transcripts are ref's in both modes at `-t` 3, 5, 6, 7, 9 to 15, 20 and 24.

`pktito-c bench` through v2, best of 5, interleaved rounds against the
parent (7b030af), the order reversed every other round; the change's
median and range, and the rounds it was faster in:

| board                                        | lanes                               | run                   | change               | faster in |
| -------------------------------------------- | ----------------------------------- | --------------------- | -------------------- | --------- |
| GB10 (spark-a80d), its 20 cores              | two of 10, test.wav                 | neon-sve, gcc 13.3    | +6.1% (+4.6 to +7.8) | 0 of 6    |
|                                              |                                     | neon-sve, clang 18.1  | +7.3% (+5.6 to +9.3) | 0 of 6    |
|                                              |                                     | neon-dp, gcc          | +5.9% (+4.5 to +7.2) | 0 of 6    |
|                                              |                                     | neon-dp, clang        | +5.5% (+4.6 to +9.0) | 0 of 6    |
| GB10, its ten X925s alone (taskset, `-t 10`) | two of 5, test.wav                  | neon-sve, gcc         | -2.2% (-3.7 to +0.0) | 5 of 6    |
|                                              |                                     | neon-dp, gcc          | -2.4% (-3.1 to -1.7) | 6 of 6    |
| 9950X, 16 threads                            | 6, 5 and 5, 88 s of chapter 1       | avx512-vnni, gcc 15.2 | -3.4% (-6.7 to -1.9) | 6 of 6    |
|                                              |                                     | clang 21.1            | -4.6% (-6.5 to -2.0) | 6 of 6    |
|                                              | two of 8, test.wav (the same items) | gcc                   | -1.7% (-5.4 to +3.6) | 2 of 4    |
|                                              |                                     | clang                 | +1.3% (-3.1 to +2.1) | 1 of 4    |
| 12900HK, 14 threads                          | two of 7, test.wav                  | avx2-vnni, gcc 15.2   | -1.2% (-4.8 to -0.6) | 6 of 6    |
|                                              |                                     | avx2                  | +6.9% (-1.5 to +9.8) | 1 of 6    |
|                                              | 115 s of chapter 1 (4 chunks)       | avx2-vnni             | +0.4% (-3.0 to +7.0) | 2 of 4    |
|                                              |                                     | avx2                  | +7.7% (+5.8 to +9.8) | 0 of 4    |

The GB10's rounds on the 115 s clip are left out: its vLLM worker served
through them (1500 to 2000 of its CPU ticks a pair of runs, against 16 to
18 in test.wav's), and both builds spread by up to 40%.

Where a lane's threads are all on one kind of core - the 9950X, the
GB10's X925s alone - the change is faster in every round or all but one,
by 2 to 5%, as predicted, and the 9950X's control rows are level. Where
they land on two kinds - the GB10's default, whose lanes run on all 20
cores, X925s and A725s - it is 6 to 7% slower in every round, on either
backend, under either compiler. The replica dealt its items to equal
threads. A whole slice is five chunks' work, and when an A725, about a
third of an X925's speed at the product (q8bench, backend/neon-dp/CLIMB.md,
2026-10-24), takes one late, the X925s wait on it, where they would have
taken a share of its five chunks. The 12900HK, P and E cores, is level on
avx2-vnni and 7 to 8% slower with the avx2 tile, whose call copies its
columns (H1): a whole slice copies T of them where a chunk copied a fifth,
which these rows do not separate from its cores' two kinds.

Rejected: the GB10 falls past its spread under both compilers. Not run,
the GB10 having settled the rule: the M4 Pro (P and E cores, test.wav's
lanes of 6), the N1X, and the Pis, whose items it does not change. What
the rows leave open: the rule only where every core is one kind, as on the
9950X and most servers (the cores a lane's threads run on being the
scheduler's, not the engine's), and whether the avx2 tile's loss is its
copy or the E cores.

## 2026-11-02 - the lanes on armlet (result, recorded 2026-11-05)

0.9.5's AliceBench fleet run gave armlet 7.3x, where 0.9.3's gave 7.8x,
and armlet's are the most lopsided cores the lanes run on: two Cortex-A76
and six A55 (Snapdragon 7c, Windows 11 on Arm), at its default 8 threads,
so two lanes. So the lanes were timed against one lane there. The build
was a scratch one of 7012b87, cross-built with llvm-mingw 20260922 (clang
23.1.2, aarch64-w64-mingw32), running neon-dp; the one-lane runs are the
same binary with PKTITO_LANES_X=1, an experiment-only switch for the most
lanes that was never committed. AliceBench's chapter 1 alone (640.5 s),
through the v2 model, in 4 rounds with the order turned and 60 s of rest
before each run, 16:34 to 16:57:

| round          | one lane    | lanes       | change |
| -------------- | ----------- | ----------- | ------ |
| 1, lanes first | 84.75 s     | 80.94       | 1.05x  |
| 2              | 85.46       | 73.74       | 1.16x  |
| 3, lanes first | 67.25       | 83.75       | 0.80x  |
| 4              | 85.61       | 72.60       | 1.18x  |
| median         | 85.1 (7.5x) | 77.3 (8.3x) | 1.10x  |

- The lanes were faster in 3 of 4 rounds. One lane's 67.25 s is the
  outlier of the eight; armlet's AliceBench runs spread by 13% on
  2026-10-27 (backend/neon-dp/CLIMB.md, the SDOT block loop on Windows).
- bench on test.wav: lanes 6.005 and 5.776 s against one lane's 7.048 and
  7.075 (1.17 to 1.22x).
- The 8 transcripts are the same bytes, and the phones' (above) too: md5
  ce7397d8 at its start.

So 0.9.5's drop on armlet is not the lanes, which gain a tenth there as
on the phones.

## 2026-11-09 - the zmm tile: what bounds its block on Zen 5 (a measurement)

519554b on the Ryzen 9 9950X (WSL2), gcc 15.2.0 and clang 21.1.8, one
sitting of three interleaved rounds, load under 0.3. q8bench at T 256 on
core 4 (GMAC/s; up 4096x1024, down 1024x4096, attention 1024x1024, at
blocks of 32, then the decoder's one column), `pktito-c bench` on
test.wav (seconds, best of five; one thread on core 4, and 16):

| avx512-vnni            | gcc 15.2                              | clang 21.1                            |
| ---------------------- | ------------------------------------- | ------------------------------------- |
| q8bench, 64-row slices | 423-432 / 413-417 / 433-444 / 95-96   | 472-474 / 429-433 / 484-485 / 105-107 |
| q8bench, whole         | 461-467 / 443-448 / 468-470 / 102-104 | 503-505 / 461-467 / 507-509 / 114-118 |
| bench, 1 thread        | 1.403-1.407                           | 1.325-1.329                           |
| bench, 16 threads      | 0.190-0.194                           | 0.183-0.191                           |

PROFILE=1 under clang, one thread: the int8 product's stages
(feed-forward 52.4%, q k v pos 16.8%, conv pw1 pw2 9.0%, attention out
3.1%) are 81% of the run, the attention's float work 9.9%.

What the core issues a cycle, from loops of 16 of one instruction (32
where two kinds are mixed), the clock from a chain of dependent adds
(5.64-5.67 GHz), `~/x86climb/mb/rates`:

| instruction, zmm                         | a cycle                        | beside 16 VPDPBUSD      |
| ---------------------------------------- | ------------------------------ | ----------------------- |
| VPDPBUSD (16 accumulators)               | 2.00                           |                         |
| VPDPBUSD, 8 accumulators / 4 / 1         | 1.87 / 1.01 / 0.25 (latency 4) |                         |
| a vector load: 512, 256, 128 bits, VMOVD | 2.00                           | 8.2 cycles: no conflict |
| VPBROADCASTD or VPBROADCASTQ from memory | 2.00                           | 8.1-8.2: no conflict    |
| VBROADCASTI32X4 from memory              | 2.00                           | 11.6: shares a pipe     |
| a general-register load                  | 3.97                           |                         |
| VPXORD from memory {1to16}               | 2.00                           | 8.1: no conflict        |
| VFMADD231PS                              | 2.00                           | 16.1: the same pipes    |
| VPMADDUBSW, VPMADDWD                     | 2.02                           | 15.9: the same pipes    |
| VCVTDQ2PS                                | 2.00                           | 8.2: no conflict        |
| VPSHUFD                                  | 3.95                           | 8.1: no conflict        |
| VPERMD, VPBROADCASTD from a register     | 2.00                           | 11.3-11.5: share a pipe |
| VPADDD                                   | 4.02                           | 8.1: no conflict        |
| a register move, a zeroing XOR           | 6.1                            | 7.9: none               |

So a vector load of any width goes two a cycle, where a general
register's go four. The tile's block (8 columns of one panel, blocks of 32) is 64 VPDPBUSD and 8 FMA on the two multiplier pipes, 36 cycles, and
81 vector loads (64 broadcasts, 8 weight vectors, 8 scales, the panel's
sums), 40.5 cycles: the loads bound it, not the pipes, which is why two
sets of accumulators gained nothing on 10-24 (the entry "where it
stands" put the 41 cycles down to the pipes). The integer multiplies
share VPDPBUSD's two pipes, so there is no third multiplier to find; the
other two pipes take adds, XORs, converts and VPSHUFD.

The block's forms as loops in assembly on L1-resident random data, each
checked against scalar C for the bits and timed (`~/x86climb/mb/tile`,
n 1024; cycles for 4096 MAC, and GMAC/s):

| form                                                          | cycles | GMAC/s  | n 4096 |
| ------------------------------------------------------------- | ------ | ------- | ------ |
| one panel x 8 columns, broadcasts from the copy (today's)     | 41.9   | 551     | 524    |
| the same, two sets of accumulators                            | 42.0   | 550     | 519    |
| the same, half the broadcasts as VPBROADCASTQ and two VPSHUFD | 38.5   | 601     | 581    |
| two panels x 4 columns, from the copy, two sets               | 37.3   | 620     | 589    |
| two panels x 4 columns, VPXORD {1to16} from a->q, two sets    | 38.4   | 602-607 | 570    |
| two panels x 6 columns, from the copy                         | 37.3   | 620     | 601    |
| two panels x 6 columns, VPXORD {1to16} from a->q              | 37.9   | 610-612 | 590    |
| four panels x 2 columns, VPXORD from a->q                     | 52.7   | 440     | 427    |

Two panels to a tile make a broadcast serve two VPDPBUSD: a group is 2
weight loads and 6 broadcasts for 12 VPDPBUSD, 72 loads for a block's 96
VPDPBUSD and 12 FMA, and the multiplier pipes are the bound again (36
cycles for 4096 MAC; the forms above come to within 4%). Twelve chains
of 8 VPDPBUSD (32 cycles of latency) fit a block's 54 cycles, so one set
of accumulators is enough at six columns, and the registers come to 32:
12 sums, 12 floats, 2 weight vectors, 4 broadcasts, a scratch, the
offset. Four panels do not fit L1 at n 1024 (64 KB of weights a tile).
Orders tried and level or worse: each broadcast just before its
VPDPBUSDs, the scales from memory at each FMA, a panel's VPDPBUSDs
together.

## 2026-11-09 - the zmm tile two panels by six columns, its block loop in assembly (hypothesis)

From the measurement above. The change: at T >= PK_Q8_XOFF the zmm
product takes its panels two at a time and its columns six at a time,
the tile's block loop written in assembly (inline, as backend/neon's
tiles are): a group's two weight vectors loaded once, six broadcasts
from the offset copy, twelve VPDPBUSD; each block's sums start at minus
the panel's 128 x weight sums (a register move, so the subtract is
gone), and its finish (convert, FMA with the column's scale) is inside
the loop. Blocks of any multiple of 32 by an inner count, so the fast
mode's 64 and a row a block are the same loop. A last tile of fewer than
six columns is the six ending at the last column, and an odd last panel
the pair ending at it: the columns or panel made again are not written.
The tile's scale by the row, bias and add stay C; so does the path below
PK_Q8_XOFF columns (the decoder). Every sum is the same integer and every
float chain the same FMAs in the same order: ref's bits.

Predicted, 9950X, against the baseline above: both compilers level with
each other on q8bench (the loop is one text), up and attention whole
560-570 GMAC/s and 525-535 in 64-row slices, down 520-530 and 485-495:
+11 to 14% on clang's, +20 to 25% on gcc's. `pktito-c bench` at one
thread 1.20-1.22 s under both (clang -8 to -9%, gcc -13 to -14%); at 16
threads -4 to -8%.

Not covered by a measurement here: Intel and Zen 4. By the counts, a core
with two load ports (Ice Lake, Cascade Lake) is bound by the same 81
loads today, and one with three (Golden Cove) is not; the uops on the
multiplier pipes are the same either way. A tile is now 32n bytes of
weights and 6n of activations, 38 KB at n 1024: inside a 48 KB L1 and
not inside Skylake-X's and Cascade Lake's 32 KB, where today's 24 KB is.
amx-int8 takes this path for blocks other than 32 (the fast mode) and
for the columns past its own. Each needs an EC2 run before it is called
measured.

## 2026-11-09 - the zmm tile two panels by six columns, its block loop in assembly (result: kept)

As the hypothesis above, with one thing it did not have. Its "odd last
panel the pair ending at it" made a call of one panel compute the panel
twice, and the attention's V comes a panel a call (core/encoder.c,
panel_item, os 16): PROFILE=1 showed q k v pos 5% slower (225 to 236 ms
a run, one thread, clang) while feed-forward gained 11%. So a panel left
over, and a call of one, has a tile of its own: one panel by twelve
columns, the same registers (q8z_lone; 577 GMAC/s on L1-resident data at
n 1024, eight columns 554, the pair's tile 620; at n 4096 twelve columns
are 48 KB and ran 475 against eight's 524, and no product of one panel
is that wide). Columns short of a tile are the tile ending at the last
column, as planned.

tests/kcheck: 1918 cases at ref's bits under gcc 15.2 and clang 21.1
(avx512-vnni, avx2-vnni, avx2), 12 of them new: products of more columns
than the copy's block (47 to 101 at n 4096, 193 to 385 at n 1024), which
the 1906 never reached; with the block's first column set wrong on
purpose, they are the cases that fail. `make check-c` passes under both
compilers.

One sitting, three interleaved rounds, the 9950X, 519554b against this
tree. q8bench T 256 on core 4, GMAC/s, up / down / attention:

| avx512-vnni            | gcc 15.2, before            | gcc 15.2, after             | clang 21.1, before          | clang 21.1, after           |
| ---------------------- | --------------------------- | --------------------------- | --------------------------- | --------------------------- |
| 64-row slices          | 423-428 / 414-416 / 436-442 | 492-534 / 488-495 / 537-541 | 472-475 / 432-433 / 476-487 | 525-526 / 489-494 / 529-532 |
| whole                  | 442-463 / 446-448 / 470-472 | 574-578 / 530-534 / 576-577 | 504-511 / 462-471 / 510-511 | 561-564 / 531-536 / 562-566 |
| slices, blocks of 64   | 477-481 / 425-459 / 486-488 | 549-552 / 508-513 / 551-554 | 501-506 / 455-458 / 507-510 | 548-550 / 509-512 / 551-554 |
| bench, 1 thread (s)    | 1.405-1.407                 | 1.227-1.230 (-12.7%)        | 1.328-1.331                 | 1.225-1.231 (-7.6%)         |
| bench, 16 threads      | 0.188-0.193                 | 0.166-0.173 (-11%)          | 0.185-0.187                 | 0.167-0.172 (-9%)           |
| bench --fast, 1 thread | 1.294-1.296                 | 1.185-1.192 (-8.2%)         | 1.259-1.268                 | 1.176-1.177 (-6.8%)         |
| bench --fast, 16       | 0.177-0.180                 | 0.160-0.165                 | 0.172-0.180                 | 0.161-0.168                 |

(gcc's 492 in slices is one reading of three; the other two are 525 and
534.) PROFILE=1, clang, one thread, ms a run before and after:
feed-forward 700 to 632, q k v pos 225 to 211, conv pw1 pw2 120 to 109,
attention out 41.7 to 40.3; the other stages level.

Against the prediction: q8bench as predicted (up and attention whole
561-578 for 560-570, in slices 525-541 for 525-535; down 530-536 and
488-495 for 520-530 and 485-495), +11 to 14% on clang's product and +20
to 25% on gcc's, and the two compilers level in slices; whole matrices
are 2% apart, the C around the tiles. A run at one thread is 1.23 s
under both where 1.20-1.22 was predicted: the stages gain 7 to 10%, not
the product's 11 to 14%, having more in them than the product. At 16
threads -9 to -11%, where -4 to -8% was predicted.

The decoder's one-column product, which is still the C tile (its code
changed only by losing the parameters of the path this replaces), reads
1 to 4% lower in q8bench under both compilers (gcc 94.5-95.8 to
92.3-93.1, clang 106.5-110.0 to 101.6-104.6), with the same 26
instructions in its block loop at the same alignment under clang
(objdump), and the decoder's stage in a run does not move (19.9-20.3 ms
to 19.6-19.8). Its loop is one chain of VPDPBUSD, 4 cycles a group
whatever the pipes could take: a climb of its own.

Not measured, as the hypothesis said: Intel, Zen 4, and amx-int8, which
takes this path in the fast mode and for columns past its own. amx-int8
is unverified from this commit until an EC2 run.

## 2026-11-09 - the decoder's one column on eight chains (hypothesis)

Every product the decoder makes is one column (core/decoder.c, gemv: the
LSTMs' 2560 x 640 and the joint's, a row a block), and the VNNI tiles
give a column one sum a panel: one chain of VPDPBUSD, 4 cycles a group
on a Zen 5 (the rates above; 5 on Golden Cove), 16 MAC a cycle where the
encoder's tile makes over 100. q8bench's decoder row is 95-115 GMAC/s
on avx512-vnni and 93-102 on avx2-vnni. What a group of one column needs
is two vector loads, its weights and its broadcast, so the loads would
allow a group a cycle, four times that.

The decoder's stage is 19.8 ms of v2's 1.23 s on one thread (1.6%) and
37.5 ms of v3's 1.24 s (3.0%: its joint is 8208 rows a step).

The change: a product of one column takes a path of its own in both VNNI
tiles, its groups dealt in turn to eight sums a panel (zmm: eight
vectors; ymm: four for each half of the panel), added at the block's
end. The sums are integers, so their order is free and the bits are
ref's. C, no assembly: eight sums, the weights, the offset and a float
are well inside the registers. The VPMADDUBSW tile's chain is a VPADDD,
one cycle, and stays.

Predicted, 9950X: q8bench's decoder row 280-330 GMAC/s on avx512-vnni
(a group a cycle less the panel's finish) and 200 or more on avx2-vnni
(three loads for a group's two VPDPBUSD), under both compilers;
`pktito-c bench` on one thread -0.7 to -0.9% for v2 and -1.5 to -2% for
v3; at 16 threads inside the spread. On the 12900HK (avx2-vnni, gcc 15)
the decoder row 2.5x or more.

## 2026-11-09 - the decoder's one column on eight chains (result: kept, a third of the prediction)

As the hypothesis: q8_zmm_one and q8_ymm_one, a product of one column
dealt to eight sums a panel. tests/kcheck 1918 cases at ref's bits under
gcc 15.2 and clang 21.1 on the 9950X and under gcc 15.2 on the 12900HK;
`make check-c` passes on both boards.

q8bench's decoder row (2560 x 640, one column), GMAC/s, three rounds:

| board, backend     | gcc 15.2, before | after       | clang 21.1, before | after       |
| ------------------ | ---------------- | ----------- | ------------------ | ----------- |
| 9950X, avx512-vnni | 98.6-100.9       | 158.8-160.2 | 111.3-112.8        | 164.8-165.6 |
| 9950X, avx2-vnni   | 97.2-98.3        | 141.6-143.1 | 105.8-106.6        | 153.8-155.0 |
| 12900HK, avx2-vnni | 63.2-64.2        | 81.2-85.1   |                    |             |

Half again, where 280-330 was predicted. The prediction counted loads
and forgot where they come from: one column reads each weight byte once,
and q8bench's matrix is 1.6 MB, past the 9950X's 1 MB of L2. The same
product by the matrix's rows (640 inputs, avx512-vnni, clang; gcc's in
brackets; `~/x86climb/mb/q8one.c`):

| rows (weights) | before | after         |
| -------------- | ------ | ------------- |
| 32 (20 KB)     | 93     | 293 (228)     |
| 160 (100 KB)   | 111    | 233-250 (193) |
| 640 (410 KB)   | 116    | 268-275 (235) |
| 1024 (655 KB)  | 121    | 239-290 (260) |
| 2560 (1.6 MB)  | 110    | 156-162 (148) |
| 8208 (5.25 MB) | 108    | 128-130 (129) |

Inside L2 it runs the predicted 270-290 under clang; from L3 it is the
memory's 23 to 28 bytes a cycle. The decoder's weights are 7 MB (v2) and
12 MB (v3), read beside an encoder that streams 600 MB.

In a run, PROFILE=1, clang, one thread: the decoder's stage 19.6-19.7 ms
to 15.6 for v2, 37.2-37.3 to 30.6-31.0 for v3. `pktito-c bench`,
test.wav, one thread on the 9950X, nine interleaved rounds (seconds; the
last six rounds' means):

| model | gcc 15.2, before | after                | clang 21.1, before | after                |
| ----- | ---------------- | -------------------- | ------------------ | -------------------- |
| v2    | 1.224-1.231      | 1.217-1.223 (-0.65%) | 1.222-1.230        | 1.222-1.226 (-0.1%)  |
| v3    | 1.237-1.242      | 1.229-1.233 (-0.73%) | 1.240-1.247        | 1.234-1.245 (-0.45%) |

At 16 threads, three rounds: v2 0.171-0.172 to 0.165-0.171 (gcc) and
0.166-0.172 to 0.168-0.172 (clang), v3 0.171-0.174 to 0.169-0.171 and
0.177-0.178 to 0.172-0.177. On the 12900HK the run does not move outside
what the laptop's heat moves it between rounds: one thread v2
2.774-2.854 to 2.768-2.856, v3 2.848-2.929 to 2.838-2.944; 14 threads v2
0.731-0.798 to 0.728-0.790, v3 0.752-0.754 to 0.747-0.759.

Kept: past the spread under gcc for both models and under clang for v3,
level under clang for v2, slower nowhere. Predicted -0.7 to -0.9% (v2)
and -1.5 to -2% (v3) on one thread; measured -0.1 to -0.7%.

Tried on top and not taken: a prefetch of the weights 4 KB ahead in the
one-column loop ran the 8208-row matrix 156-159 GMAC/s for 128-130, the
2560-row one level (157-158 for 156-162) and the 32-row one 256 for 293.

## 2026-11-09 - the zmm tiles reading the activations in place (a measurement, not built)

The offset copy is made a call, and pk_gemm's calls are 64 rows at the
thread counts that matter: after the pair's tile, q8bench in 64-row
slices is 521-543 GMAC/s where whole matrices are 558-577. On a Zen 5 an
XOR runs on the two pipes VPDPBUSD does not use (the rates above), so a
scratch build (`~/x86climb/xp`) made the tiles' broadcasts VPXORD
{1to16} from a->q against the offset in zmm31, with no copy; kcheck at
ref's bits under both compilers. Three interleaved rounds against the
tree with the one-column path, the 9950X, up / down / attention:

| avx512-vnni            | gcc 15.2, copy              | gcc 15.2, in place          | clang 21.1, copy            | clang 21.1, in place        |
| ---------------------- | --------------------------- | --------------------------- | --------------------------- | --------------------------- |
| q8bench, 64-row slices | 521-531 / 494-495 / 539-543 | 553-557 / 524-527 / 556-561 | 518-523 / 488-494 / 533-535 | 535-537 / 513-521 / 535-536 |
| q8bench, whole         | 571-577 / 529-537 / 576-577 | 552-554 / 518-522 / 557-562 | 558-561 / 528-534 / 562-566 | 528-536 / 509-512 / 536-538 |
| bench, 1 thread (s)    | 1.220-1.222                 | 1.225-1.229                 | 1.223-1.228                 | 1.233-1.238                 |
| bench, 16 threads      | 0.160-0.171                 | 0.157-0.162                 | 0.167-0.172                 | 0.162-0.167                 |

In place is 3 to 7% faster where a call is 64 rows (level for the
attention's shape under clang) and 3 to 7% slower where it is a whole
matrix or pk_gemm's 256 rows: the XOR costs more in the product than the
1.6% it cost on L1-resident data, and a copy shared by 16 panels is 2%.
So a run is 2 to 3% faster at 16 threads and 0.5 to 0.8% slower at one.
Not built: it would be right only below some number of rows a call, and
only on a core whose XORs have pipes of their own, which a two-FMA Intel
core's do not (ports 0 and 5 both), so it would be a competing backend
with a probe (backend/kernels.c) for 2 to 3% at 16 threads on one family.

Left open by it: the attention's V comes a panel a call (core/encoder.c,
panel_item), so its copy is made 64 times a matrix, a quarter of that
product's time by the count above. A kernel entry that writes a call's
panels in V's layout would let one call take a slice's four.

## 2026-11-09 - the offset copy's loads and stores in zmm (a measurement: level)

The copy is 32 bytes a step. A scratch build (`~/x86climb/zc`) made it
64, with a ymm step for an odd 32: q8bench in 64-row slices, three
rounds on the 9950X, up / down / attention: gcc 15.2 532-536 / 496-500 /
541-543 to 526-537 / 492-497 / 532-540, clang 21.1 536-537 / 496-499 /
538-539 to 533-537 / 493-499 / 537-539. Level: the copy's cost in a
call of 64 rows is not its instructions. Not changed.

## 2026-11-09 - the diarizer's GELU in ymm and zmm (hypothesis)

The diarizer (core/diar.c, on the local branch diar) runs torch's exact
GELU over each feed-forward's hidden: 31 layers of 2048 values a frame.
For tests/data/conv2.wav, a minute of two speakers, that is 91,295,744
values: 1,438 frames in its steps, counted by a scratch build. Every
backend's pk_k_gelu is ref's scalar loop, and pk_erff branches on each
value: below 1, from 1 to 4, and beyond.

GELU's share was timed on the 9950X (gcc 15.2, eddb23b) by `pktito-c
bench` with the diarizer's model over conv2.wav, against the same build
with the call to pk_k_gelu left out. The WSL side was idle (load under
0.1 before the runs), outside a window asked of pinfer. Three rounds,
alternated, best of 5:

| kernels            | threads | with GELU     | without       | GELU's share |
| ------------------ | ------- | ------------- | ------------- | ------------ |
| avx512-vnni        | 1       | 0.999-1.009 s | 0.580-0.584 s | 42%          |
| avx512-vnni        | 16      | 0.126-0.130 s | 0.088-0.094 s | 29%          |
| avx2-vnni (forced) | 1       | 1.347-1.351 s | 0.938 s       | 30%          |
| avx2-vnni (forced) | 16      | 0.153-0.159 s | 0.124-0.126 s | 20%          |

At one thread that is 4.6 ns a value. The scalar loop's two Horner
chains and its exp are serial, and its branches go each way at random
over a layer's values. A first count of the values, an atomic add in
the timed build, cost the 16-thread runs 0.016 s in contention; the
table's builds have none.

The hypothesis: pk*erff with all three of its outcomes computed in every
lane, and masks choosing as its branches do. The polynomial below 1, the
exp form from 1 to 4, and copysign(1, x) where neither holds (a NaN
included, as the scalar's !(a < 4)). GELU around it keeps the scalar's
order: x * 0.5, times 1 + erf(x \_ sqrt(1/2)). The code is ymm for avx2
and avx2-vnni, and zmm with mask registers for the AVX-512 builds, as
SiLU is, with the tail scalar. Each operation is the scalar's: FMA for
pk_fmaf, v_exp and z_exp for pk_expf, copysign by the sign bit. So the
bits are ref's: kcheck, and every float through each build's kernel
against ref's.

About 50 vector operations make 16 values in zmm and 8 in ymm, with no
branch. Predicted on the 9950X: the kernel at 0.3 to 0.6 ns a value in
zmm and 0.5 to 1.0 ns in ymm. The diarizer's time is predicted to fall
as follows:

| kernels     | threads | change      |
| ----------- | ------- | ----------- |
| avx512-vnni | 1       | -37 to -39% |
| avx512-vnni | 16      | -25 to -27% |
| avx2-vnni   | 1       | -24 to -27% |
| avx2-vnni   | 16      | -15 to -18% |

The recognizer's time does not move, since it never calls pk_k_gelu.

Kept if all of these hold:

- kcheck gives ref's bits for avx2, avx2-vnni and avx512-vnni.
- Every float through each of the three gives ref's bits.
- check-c's conv2 rows and speakers are the same bytes.
- The diarizer's bench is faster by more than its spread at 1 and 16
  threads under gcc 15.2 and clang 21.1 on the 9950X, in a quiet window,
  and on the 12900HK (ymm, its own board) at its default threads and at 1.

amx-int8 compiles the same zmm code, and no board here runs it.

## 2026-11-09 - the diarizer's GELU in ymm and zmm (result: kept)

The hypothesis above, as written.

**Bits.** All of these give ref's bits:

- kcheck for avx2, avx2-vnni and avx512-vnni, 1,740 cases each;
- every float (2^32) through each of the three, tails of 0 to 6
  included, by a scratch sweep (gelusweep, not in the tree);
- check-c, with conv2's rows and speakers the same bytes.

amx-int8 compiles the same zmm code, and no board here runs it.

**Time.** `pktito-c bench` ran the diarizer's model over
tests/data/conv2.wav. The base was 279b822 and the kernel was this
change, both under gcc 15.2 and clang 21.1. Six rounds, the order turned
each round, best of 5. Each build's change is against its own
compiler's base a round, median (range).

The 9950X ran in a window pinfer gave (03:15 to 03:20), avx2-vnni
forced with PKTITO_KERNELS. The 12900HK ran builds made static on the
9950X, its one-thread runs on P-core 0 (taskset), 14 threads by
default.

| board   | kernels     | threads | gcc 15.2                | clang 21.1              |
| ------- | ----------- | ------- | ----------------------- | ----------------------- |
| 9950X   | avx512-vnni | 1       | -38.1% (-38.8 to -38.0) | -65.5% (-65.7 to -65.4) |
| 9950X   | avx512-vnni | 16      | -25.5% (-27.7 to -23.3) | -55.8% (-57.8 to -54.3) |
| 9950X   | avx2-vnni   | 1       | -25.9% (-26.3 to -25.7) | -51.6% (-51.9 to -51.3) |
| 9950X   | avx2-vnni   | 16      | -22.2% (-25.0 to -15.6) | -47.9% (-48.8 to -44.4) |
| 12900HK | avx2-vnni   | 1       | -21.6% (-22.0 to -21.1) | -65.3% (-65.4 to -64.9) |
| 12900HK | avx2-vnni   | 14      | -14.4% (-14.6 to -14.2) | -43.3% (-43.5 to -42.9) |
| 12900HK | avx2        | 1       | -13.8% (-13.8 to -11.9) | -52.2% (-52.5 to -52.1) |
| 12900HK | avx2        | 14      | -9.9% (-10.1 to -9.6)   | -33.5% (-33.6 to -33.5) |

Under gcc on the 9950X, avx512-vnni at one thread went from 1.003 s to
0.620 s, against 0.581 s with no GELU at all. So the kernel's 0.04 s is
0.4 ns a value; the prediction was 0.3 to 0.6. avx2-vnni went from
1.349 s to 0.998 s against 0.938 s, 0.66 ns a value; the prediction was
0.5 to 1.0. Each change under gcc is in its predicted range, or past it:
avx2-vnni at 16 threads (-22.2% against -15 to -18), whose rounds spread
widest.

**clang.** clang's base is far slower: 1.735-1.751 s at one thread with
avx512-vnni, against gcc's 0.998-1.009. With the kernel the two are
level, 0.600-0.602 s against 0.618-0.622. The reason:

- clang 21 predefines no \_\_FP_FAST_FMAF on x86-64, with -mfma or
  without. gcc 15 does, and on AArch64 both do.
- So glibc's math.h leaves FP_FAST_FMAF undefined.
- So core/vmath.h's pk_fmaf takes pk_fmaf_soft in every tuned x86
  backend that clang builds.

The base's GELU, ref's loop of pk_erff in those backends, did each of
its FMAs in software. The bits are the same either way; only the time
differs. Any scalar pk_fmaf left in the x86 backends under clang pays
it too, in the vector kernels' tails, which are short.

Kept: every criterion holds, under both compilers, on both boards.

## 2026-11-09 - the diarizer's rotation and K's panels made in the q and k products' tiles (hypothesis)

backend/neon/CLIMB.md's entry of the same day has the change and the
reason: two passes between the attention's products take as long at
four threads as at one on a Pi 5. A scratch copy of c1162b8 timed both
on the 9950X (avx512-vnni, tests/data/conv2.wav, best of 5) in a window
pinfer gave. K's repacking is its own stage there, so its time is the
stage's less the cache's 0.9 to 1.1 ms:

| pass                      | gcc 15.2, 1 thread | 16      | clang 21.1, 1 | 16      |
| ------------------------- | ------------------ | ------- | ------------- | ------- |
| the rotation (rope_item)  | 4.9 ms             | 2.2     | 3.6           | 2.3     |
| K's repacking (kpan_item) | 5.1                | 4.9     | 5.0           | 4.7     |
| the run                   | 0.616 s            | 0.095 s | 0.599 s       | 0.092 s |
| the two passes' share     | 1.6%               | 7.5%    | 1.4%          | 7.6%    |

K's repacking takes as long at 16 threads as at one. The recognizer's
repacking was slower at 16 threads than at 8 (8.8 ms against 3.9) until
its 2026-10-28 entry above moved it into the K product's items, where
the products took on 39 to 55% of its time at 16 threads.

Predicted, the same share here. The passes are core code, so with
avx2-vnni they cost the same 7 ms, out of a run of 0.129 s:

| board | kernels     | threads | gcc 15.2     | clang 21.1   |
| ----- | ----------- | ------- | ------------ | ------------ |
| 9950X | avx512-vnni | 1       | level to -1% | level to -1% |
| 9950X | avx512-vnni | 16      | -3 to -5%    | -3 to -5%    |
| 9950X | avx2-vnni   | 16      | -2 to -3.5%  | -2 to -3.5%  |

Kept on the criteria in the NEON entry, and if the 9950X at 16 threads
is faster than its base by more than the spread under both compilers.

## 2026-11-09 - the diarizer's rotation and K's panels made in the q and k products' tiles (result: not kept)

backend/neon/CLIMB.md's entry of the same day has the bits, the Pi's
times, and the reason it is not kept. The 9950X ran six rounds in a
window pinfer gave (04:57 to 05:01): base 30ae9b6 against the change,
best of 5. Each build's change is against its own compiler's base a
round, median (range).

| kernels     | threads | gcc 15.2             | clang 21.1           |
| ----------- | ------- | -------------------- | -------------------- |
| avx512-vnni | 1       | +0.1% (-0.6 to +0.3) | +0.5% (+0.2 to +0.8) |
| avx512-vnni | 16      | -1.6% (-7.1 to +6.7) | -2.1% (-7.2 to +2.2) |
| avx2-vnni   | 1       | -0.1% (-0.1 to +0.0) | +0.2% (+0.1 to +0.4) |
| avx2-vnni   | 16      | -2.3% (-6.7 to +1.6) | -2.7% (-8.5 to -0.8) |

At 16 threads the medians are under the predicted -3 to -5%, and three
of the four ranges cross zero. Under clang the one-thread runs are
slower in every round. Not kept.

## 2026-11-10 - an output's add kept in its branch: clang 18 and the rounding modes (a fix)

`make check-c` failed on main (519554b) under clang 18.1.3, Ubuntu
24.04's, on every x86 machine tried (EC2 c6i, m5zn, c7i, c8i, c7a, c8a):
tests/q8check, the plain avx2 tile, n 128, blocks of 32, 5 columns,
rounding toward -infinity: -0 where ref's is +0, in the fifth column's
rows whose sums are zero. gcc 13.3 passes there, as gcc 15.2 and clang
21.1 do on the 9950X. q8check is of 2026-11-08, and no x86 run under
clang 18 had been made since.

The tile's last step is `if (add) v = out + v`. clang 18 made it, in the
one-column tile alone, `v + (add ? out : -0.0f)`: one add either way, its
other operand chosen. -0 is the float add's identity rounding to nearest,
which a compiler may assume; rounding toward -infinity, +0 + -0 is -0.
The transcripts are untouched (the engine runs in the default rounding),
but ref's bits in every rounding is what q8check holds a backend to, and
a build's check-c fails without it.

The fix: every such add in this file (the VPMADDUBSW tile, the ymm and
zmm VNNI tiles, the one-column paths, the wide tiles' and AMX's outputs)
is followed, inside its branch, by an empty asm on its register, which a
compiler does not run ahead of a branch. q8check gains the tiles of many
columns in each rounding (n 128, 37 columns: six cases, 385 in all).
kcheck (1918 cases) and q8check, ref's bits on amx-int8, avx512-vnni,
avx2-vnni and avx2 under clang 18.1.3 and gcc 13.3 on a c7i (Xeon 8488C),
and without AMX under gcc 15.2 and clang 21.1 on the 9950X; check-c
passes under all four. The add is once a tile, outside the block loop:
no timing made.

Not checked: the NEON backends under clang 18, whose tiles end in the
same C.

## 2026-11-10 - AMX: the fast mode's blocks of 64, a full tile a block (hypothesis)

amx-int8 takes blocks of 32 through AMX and every other block through
the zmm tile, so in the fast mode (blocks of 64) it is the zmm backend.
Measured today on EC2 (xlarge, two threads, gcc 13.3, this branch at
33468d0, test.wav through v2): a c7i (Xeon 8488C) 1.139-1.144 s normal
and 1.410-1.411 s fast; a c8i (Xeon 6975P-C) 0.935-0.940 and 1.263-1.264.
The fast mode is the slower one there. q8bench in 64-row slices on the
c7i, up / down / attention: 385-397 / 386-390 / 397-413 GMAC/s at blocks
of 32 (AMX) and 272-274 / 258-260 / 269-278 at 64 (zmm). PROFILE=1, one
thread: 2.062 s normal and 2.575 fast, the int8 products' four stages
1,445 ms and 1,980.

A block of 64 inputs of one panel is a whole B tile as the file holds
it: 16 rows of a group's 64 bytes, 1 KB. A is 16 columns' 64 bytes, and
TDPBSSD takes the same 16 cycles at K = 64 as at 32 (2026-10-24, where a
block's 57 cycles go). So the pipeline as it is, on tiles of 16 rows by
64 bytes: a block's product, store, 16 converts and 16 FMAs are the
same instructions for twice the MACs, and only the tile loads grow (16
lines each of A and B, where a block of 32 loads 16 half lines and 8
lines).

The change: amx_panel takes its block as a constant, 32 or 64, and the
tiles' shapes follow it; a thread loads the configuration its call needs
when the last one differs (LDTILECFG, about 200 cycles as measured
2026-10-24, once a thread a run: every int8 product of a Parakeet
encoder in the fast mode is blocks of 64). nb a constant for the
encoder's 16 and 64 as it is for 32 and 128. A block's sums are at most
64 x 127 x 128, exact in int32 and in the convert; the chains take them
in block order: ref's bits, which kcheck's blocks of 64 and q8check's
hold it to.

Predicted, c7i.xlarge: q8bench at blocks of 64 in 64-row slices from
258-278 to 600-750 GMAC/s on the three shapes (a block near the cycles
of a block of 32, which runs 385-413); `pktito-c bench --fast` at one
thread 2.58 s to 1.40-1.55 s, at two threads 1.41 s to 0.80-0.90 s, under
gcc and clang; the normal mode untouched. The c8i the same in
proportion.

## 2026-11-10 - AMX: the fast mode's blocks of 64, a full tile a block (result: kept)

As the hypothesis above has it: amx_panel takes its block, 32 or 64, as
a constant; the tiles' shapes follow the block of the thread's last
call. kcheck (1918 cases) and q8check (385), ref's bits on amx-int8 and
the three backends under it, and check-c, under gcc 13.3 and clang
18.1.3 on a c7i.xlarge (Xeon 8488C); test.wav's v2 and v3 in the fast
mode through amx-int8 are ref's bytes. With a block of 64's sixth B
tile loaded 64 bytes off, kcheck fails on its blocks of 64 at every
shape: the path is the one checked. Without AMX, check-c under gcc 15.2
and clang 21.1 on the 9950X.

One sitting on that c7i.xlarge, each tree built there under both
compilers, four interleaved rounds against 33468d0, amx-int8. q8bench at
T 256, GMAC/s, up / down / attention:

|                                | gcc 13.3, before          | gcc 13.3, this             | clang 18.1.3, before      | clang 18.1.3, this         |
| ------------------------------ | ------------------------- | -------------------------- | ------------------------- | -------------------------- |
| blocks of 64, in 64-row slices | 311-312, 292-294, 319-323 | 657-665, 738-747, 697-722  | 310-313, 292-297, 317-322 | 704-723, 735-746, 766-791  |
| blocks of 64, whole            | 337-341, 289-293, 357-359 | 434-438, 446-452, 958-1002 | 334-336, 287-291, 349-356 | 422-441, 436-443, 911-1016 |
| blocks of 32, in 64-row slices | 474-487, 487-504, 502-518 | 477-488, 493-499, 495-518  | 463-481, 486-496, 482-510 | 481-502, 492-495, 510-530  |

`pktito-c bench` on test.wav through v2, seconds, and this tree against
the one before a round, median (range):

|                   | gcc 13.3                                            | clang 18.1.3                                        |
| ----------------- | --------------------------------------------------- | --------------------------------------------------- |
| --fast, 1 thread  | 2.284-2.298 to 1.372-1.404, -39.2% (-39.9 to -38.9) | 2.254-2.308 to 1.357-1.400, -39.8% (-39.9 to -38.9) |
| --fast, 2 threads | 1.249-1.252 to 0.795-0.800, -36.2% (-36.3 to -36.1) | 1.238-1.256 to 0.784-0.795, -36.7% (-36.7 to -36.7) |
| normal, 1 thread  | 1.686-1.716 to 1.695-1.730, +0.8% (+0.5 to +1.1)    | 1.717-1.744 to 1.689-1.732, -0.7% (-1.6 to -0.3)    |
| normal, 2 threads | 0.964-0.977 to 0.968-0.983, +0.4% (-0.4 to +0.6)    | 0.978-0.995 to 0.974-0.980, -1.3% (-1.9 to -0.4)    |

As predicted: the product at blocks of 64 2.1 to 2.5 times in slices
(600-750 predicted), the fast mode 1.36-1.40 s at one thread (1.40-1.55)
and 0.78-0.80 s at two (0.80-0.90). The fast mode is now the faster one
on AMX: 0.79 s against 0.97. The normal mode's block is the same
instructions and its product is level; its run moves under 1%, one way
under gcc and the other under clang.

PROFILE=1 there, one thread, gcc: the fast mode's four int8 stages 902
ms of 1,405 (the feed-forward 605), where the normal mode's are 1,208 of
1,725. A whole matrix of the feed-forward's shapes at blocks of 64 runs
434-452 GMAC/s where its slices run 657-747: 4 MB of weights a matrix
are past the 2 MB L2 and come from L3 a group of columns at a time; the
encoder's calls are 64 and 256 rows.

Not measured here: Granite Rapids, and Windows (the tiles are shaped
by the same LDTILECFG the normal mode's are).

## 2026-11-10 - the pair's tile and the one-column path on Intel, Zen 4 and a Zen 5 server (a measurement)

The two results of 2026-11-09 were the 9950X's. EC2, us-east-1b, one
fresh xlarge instance a CPU, Ubuntu 24.04: 519554b and 33468d0 each built
there under gcc 13.3 and clang 18.1.3. kcheck, 1918 cases, ref's bits on
every backend each CPU has under both compilers (amx-int8 on the c7i and
the c8i); test.wav's v2 and v3, normal and fast, ref's bytes through
every backend each has, 136 transcripts; check-c passes under gcc
everywhere, and under clang 18 fails in q8check on the plain avx2 tile,
as it does at 519554b (this date's fix, above). Six interleaved
rounds, the order turned each round, test.wav; one thread on a pinned
core, and the default threads (two on the Intel ones, four on AMD's).

`pktito-c bench`, v2, 33468d0 against 519554b a round, median (range):

| instance | CPU                          | backend            | gcc 13.3, 1 thread      | clang 18.1.3, 1 thread  | gcc, default threads    | clang, default threads  |
| -------- | ---------------------------- | ------------------ | ----------------------- | ----------------------- | ----------------------- | ----------------------- |
| c6i      | Xeon 8375C, Ice Lake         | avx512-vnni        | -30.8% (-32.4 to -30.2) | -28.3% (-28.7 to -24.0) | -30.3% (-30.8 to -29.5) | -27.3% (-28.2 to -23.2) |
| m5zn     | Xeon 8252C, Cascade Lake     | avx512-vnni        | -15.8% (-16.5 to -15.0) | -12.1% (-12.5 to -11.8) | -15.3% (-15.7 to -14.4) | -11.6% (-12.7 to -11.1) |
| c7i      | Xeon 8488C, Sapphire Rapids  | avx512-vnni, named | -15.7% (-16.0 to -15.5) | -16.8% (-17.0 to -16.6) | -14.7% (-15.4 to -14.4) | -16.2% (-16.4 to -15.9) |
| c7i      |                              | amx-int8           | +0.4% (-0.7 to +1.1)    | -0.1% (-0.8 to +1.0)    | +0.1% (-0.2 to +0.4)    | -0.2% (-0.4 to +0.1)    |
| c8i      | Xeon 6975P-C, Granite Rapids | avx512-vnni, named | -14.1% (-14.3 to -13.9) | -13.2% (-13.5 to -12.9) | -13.8% (-14.7 to -13.5) | -13.2% (-13.7 to -11.9) |
| c8i      |                              | amx-int8           | -0.2% (-0.6 to -0.1)    | -0.1% (-0.7 to +0.6)    | -0.3% (-1.5 to +0.1)    | -0.5% (-0.7 to +0.3)    |
| c7a      | EPYC 9R14, Zen 4             | avx512-vnni        | -0.8% (-1.0 to +0.1)    | +1.4% (+0.9 to +1.6)    | -1.0% (-1.8 to +0.6)    | +0.4% (-0.7 to +1.2)    |
| c8a      | EPYC 9R45, Zen 5             | avx512-vnni        | -13.1% (-13.5 to -12.5) | -8.0% (-8.4 to -7.7)    | -11.9% (-11.9 to -11.0) | -6.8% (-6.9 to -6.7)    |

In seconds, one thread, gcc: the c6i 4.740-4.767 to 3.206-3.322, the
m5zn 3.814-3.888 to 3.209-3.248, the c7a 3.319-3.337 to 3.301-3.322, the
c8a 1.668-1.684 to 1.453-1.459. v3 moves as v2 does, within a point.
The fast mode at the default threads: c6i -27.3% and -25.6% (gcc,
clang), m5zn -11.8% and -8.5%, c8a -7.7% and -5.5%, c7a -1.5% and -0.1%,
and amx-int8, whose fast mode was the zmm tile, -13.8% and -14.7% on the
c7i, -12.4% and -11.6% on the c8i.

q8bench at T 256, blocks of 32, in 64-row slices, GMAC/s, up / down /
attention, then the decoder's row; gcc 13.3 (clang 18 within 4% of it
after, and as far as 6% from it before):

| instance, backend | 519554b                     | 33468d0                     | decoder          |
| ----------------- | --------------------------- | --------------------------- | ---------------- |
| c6i, avx512-vnni  | 122-126 / 119-120 / 126     | 203-209 / 188-193 / 207-209 | 34-35 to 42-43   |
| m5zn, avx512-vnni | 180-183 / 152-154 / 173-182 | 208-227 / 197-203 / 216-224 | 29 to 29-31      |
| c7i, avx512-vnni  | 201-202 / 189-191 / 205-207 | 250-252 / 236-240 / 254-256 | 39 to 76-85      |
| c7i, amx-int8     | 385-399 / 383-390 / 393-413 | 385-396 / 385-390 / 396-413 | 39 to 73-84      |
| c8i, avx512-vnni  | 201-205 / 190-197 / 205-211 | 254-258 / 235-242 / 256-262 | 47-49 to 72-85   |
| c8i, amx-int8     | 503-513 / 474-490 / 523-537 | 497-512 / 472-480 / 507-550 | 46-49 to 73-84   |
| c7a, avx512-vnni  | 176-185 / 173-176 / 184-187 | 180-186 / 176-180 / 186-188 | 60 to 87-88      |
| c8a, avx512-vnni  | 370-373 / 351-352 / 372-376 | 441-445 / 416-418 / 445-447 | 75-77 to 120-123 |

Why, by `~/x86climb/mb` run on each (the block loop's forms on L1 data,
each checked against scalar C; GMAC/s at n 1024, then at n 4096):

| CPU             | 1 panel x 8 columns (before) | 2 x 6 (now)      | 1 x 12 (a lone panel) |
| --------------- | ---------------------------- | ---------------- | --------------------- |
| Ice Lake        | 154, 154                     | 256, 252         | 161, 155              |
| Cascade Lake    | 245-248, 215                 | 256-258, 252-257 | 261, 171-172          |
| Sapphire Rapids | 265, 254                     | 308, 304         | 298, 269              |
| Granite Rapids  | 275-276, 273-275             | 312-314, 305-309 | 284-287, 268-269      |
| Zen 4           | 208, 206                     | 207, 208         | 208, 147              |
| Zen 5 (9R45)    | 449, 430-432                 | 506-507, 505-507 | 463-466, 408          |

- Ice Lake is the largest, and what 2026-10-24 called its clock was its
  loads. The rates bench there: VPDPBUSD zmm 1.60 a cycle of the scalar
  clock, a ymm load 1.90, and a load into a zmm register 1.09, whole or
  a broadcast dword, and 0.90 as VPDPBUSD's operand; VPDPBUSD and a
  broadcast load together 0.90 each. So the old tile's 81 loads a block
  bound it at 1.1 a cycle, harder than a Zen 5's at 2, and a run is 28 to
  31% shorter: PROFILE=1, one thread, gcc, 4.758 s to 3.324, the
  feed-forward 2,617 ms to 1,688, q k v pos 816 to 572.
- Cascade Lake takes two zmm loads and two VPDPBUSD a cycle (1.69 and
  1.46 a cycle of the scalar clock, which its 512-bit work lowers), so
  its old tile was load-bound as a Zen 5's was. Its 32 KB L1 does not hold the pair's 38
  KB tile at n 1024 and the run is still 12 to 16% shorter; its decoder
  row does not move (29 GMAC/s: 1.6 MB of weights past a 1 MB L2).
- Zen 4 issues a zmm VPDPBUSD a cycle, its two halves on the two
  multiplier pipes, and every form runs 207-208 GMAC/s on L1 data: the
  pipes bound it before and bound it now. A run is level, 0.8% shorter
  under gcc and 1.4% longer under clang at one thread, whose own tile
  was the faster of the two there (q8bench before, up: 177-187 clang,
  176-185 gcc; after, 174-180 and 180-186). The decoder's row is 32 to
  46% faster and its stage 34 ms to 25.
- On Sapphire and Granite Rapids the rates bench's clock, a chain of
  LEAs, reads 12.7 and 20.6 GHz (the core adds a small constant at
  rename), so its counts a cycle are not kept; the forms' GMAC/s are
  time.
- amx-int8 is ref's bits at 33468d0 and its normal mode is level, as it
  should be: its own blocks of 32 were not touched.

Not measured: Windows on any of these; a client Ice Lake or Tiger Lake
(one 512-bit multiplier port). Open on Ice Lake: with a zmm load 1.1 a
cycle the loads still bound the pair's tile (72 a block of 6,144 MACs);
four panels by three columns would make it 63 a block of the same.

## 2026-11-10 - AMX: four C tiles in turn at blocks of 64 (hypothesis)

Where a block's cycles go now, on the c7i.xlarge of the entry before
last: a loop of pk_k_gemm_q8 on one panel by 16 columns, n 1024, under
`perf stat` (cycles, exe.amx_busy, uops_dispatched.port\_\*), a block:

|                            | cycles | AMX busy | port 0 | port 5 | loads | store data |
| -------------------------- | ------ | -------- | ------ | ------ | ----- | ---------- |
| blocks of 32, one panel    | 38.2   | 15.9     | 33.4   | 24.1   | 59.3  | 21.8       |
| blocks of 32, four panels  | 40.1   | 16.1     | 33.9   | 22.7   | 59.0  | 18.7       |
| blocks of 32, four, n 4096 | 48.9   | 16.6     | 35.1   | 22.5   | 59.0  | 17.4       |
| blocks of 64, one panel    | 46.0   | 16.0     | 35.6   | 27.0   | 71.8  | 27.9       |
| blocks of 64, four panels  | 52.0   | 16.1     | 35.2   | 23.7   | 69.4  | 21.3       |
| blocks of 64, four, n 4096 | 63.7   | 16.6     | 35.1   | 22.7   | 67.9  | 18.1       |

A block of 32 runs at port 0's count, the floor 2026-10-24 named. A
block of 64 does not: 36 uops on port 0 in 46 cycles, the unit busy 16.
What is left is a loop through the tiles: C alternates between two, and
tile registers are not renamed, so block b + 2's TILEZERO and product
wait for block b's product (TDPBSSD's latency, some 50 cycles for a full
tile where its throughput is 16) and then for its store: two blocks a
turn of load, product and store.

The change, for blocks of 64 only: four C tiles in turn (2, 3 and the
two the configuration leaves free, 6 and 7), block b's sums stored two
steps behind it and its chains three, as now. The A and B pairs stay
two. Predicted, the same loop: one panel 46 to 38-41 cycles a block (to
port 0's count), four panels 52 to 44-47; q8bench at blocks of 64 in
64-row slices 5 to 15% faster, `pktito-c bench --fast` 3 to 8% on the
c7i. If the pairs of A and B bind as C does (a product holding its
sources its whole latency), less. Blocks of 32 keep two: four were tried
there before the pipeline (2026-10-24) and port 0 is its bound. The bits
are untouched: the same sums into the chains in block order.

## 2026-11-10 - AMX: four C tiles in turn at blocks of 64 (result: rejected)

As the hypothesis above has it: C tiles 2, 3, 6 and 7 in turn for blocks
of 64, a block's sums stored two steps behind it. kcheck (1918 cases)
and q8check, ref's bits on amx-int8 under gcc 13.3 and clang 18.1.3, the
same c7i.xlarge. The same loop under `perf stat`, two C tiles and four
by turns, twice each, cycles a block: one panel 45.9, 46.6 against 47.0,
46.9; four panels 51.8, 51.9 against 51.2, 51.0; four panels at n 4096
64.0, 64.5 against 64.2, 63.7. Level, where 38-41 was predicted: the
loop through C is not what holds a block of 64. Not kept.

What does, by the same loop at other shapes (blocks of 64; of 32):

| shape                             | cycles a block | where A and B are    |
| --------------------------------- | -------------- | -------------------- |
| one panel, n 1024                 | 46.8; 38.7     | L1 (16 KB each)      |
| four panels, n 1024               | 51.8; 40.1     | A in L1, B in L2     |
| one panel, n 4096                 | 64.0; 48.9     | L2 (64 KB each)      |
| four panels, n 4096               | 64.0; 48.9     | L2                   |
| four panels, n 8192 (nb variable) | 78.9; 58.1     | L2                   |
| four panels, n 8448 (nb variable) | 79.0; 54.3     | L2, A off one L1 set |

A block of 64 loads 2 KB, its A and its B, and what it costs follows
where they come from: 47 cycles from L1, 52 with B from L2, 64 with
both. The 16 rows of A a page apart in one L1 set, which 2026-10-24
blamed for the down shape, are 4 cycles of a block of 32 (58.1 against
54.3) and none of a block of 64. Other widths tried (n 512, 2048, 3072:
50 to 69 cycles a block) take nb as a variable and are none of the
model's; what part of theirs is the variable and what part the cache is
not separated here.

Left open: at n 4096 a group's A is 64 KB, past L1, and every panel of
a slice loads it again from L2 (four times in a slice of 64 rows, 16 in
one of 256). Blocks outer and panels inner would load a block's A once
for all of a slice's panels, with their chains in memory (a load and a
store more a column a block): by the table, the down shape from 64
cycles a block toward 52 in the fast mode and from 49 toward 41 in the
normal one, a third of the int8 MACs. Not built.

## 2026-11-10 - AMX's blocks of 64 and the kept add on fresh instances (a measurement)

The fast mode's result above was one c7i's. A fresh c7i.xlarge (Xeon
8488C) and c8i.xlarge (Xeon 6975P-C), Ubuntu 24.04, 097b4d2 and 39c91e6
each built there under gcc 13.3 and clang 18.1.3. check-c passes under
both compilers on both (clang 18's, which failed before 097b4d2, with
it); kcheck 1918 cases and q8check 385, ref's bits on amx-int8;
test.wav's v2 and v3, normal and fast, ref's bytes through all four
backends, 32 transcripts an instance. Six interleaved rounds, amx-int8,
test.wav through v2, 39c91e6 against 097b4d2 a round, median (range):

|                   | c7i, gcc                | c7i, clang              | c8i, gcc                | c8i, clang              |
| ----------------- | ----------------------- | ----------------------- | ----------------------- | ----------------------- |
| --fast, 1 thread  | -40.0% (-40.3 to -39.8) | -40.3% (-40.8 to -40.0) | -43.0% (-43.2 to -42.7) | -42.5% (-42.8 to -41.9) |
| --fast, 2 threads | -37.1% (-37.5 to -36.5) | -37.4% (-37.9 to -37.0) | -39.4% (-39.5 to -38.9) | -38.9% (-39.2 to -38.7) |
| normal, 1 thread  | +0.2% (-1.3 to +0.9)    | -0.2% (-0.5 to +0.6)    | 0.0% (-0.9 to +1.1)     | +0.8% (0.0 to +2.1)     |
| normal, 2 threads | +0.2% (-0.6 to +0.8)    | -1.3% (-1.4 to +0.6)    | -0.5% (-1.0 to +1.4)    | +0.2% (-0.3 to +1.2)    |

In seconds, two threads, gcc: the c7i's fast mode 1.184-1.192 to
0.741-0.752 beside a normal mode of 0.902-0.911; the c8i's 1.274-1.283
to 0.772-0.778 beside 0.946-0.958. q8bench at blocks of 64 in 64-row
slices, up / down / attention, gcc: the c7i 318-323 / 297-301 / 322-333
to 694-718 / 770-806 / 712-797 GMAC/s, the c8i 278-280 / 253-261 /
280-287 to 718-731 / 674-685 / 736-767. The normal mode is level on
both, which the first sitting's rounds (under 1.3% either way) had left
open.

## 2026-11-10 - the branch on the other backends and on Windows, before a merge (a check)

The tree at 9c3ac84, whose tests/kcheck and tests/q8check hold every
backend to the new cases (12 and 6), run where the x86 work did not go:
`make check-c`, tests/check-c.ps1 on Windows, no timing. Every one
passes.

| machine                                     | compiler                                  | backends kcheck (1918) and q8check (385) held   |
| ------------------------------------------- | ----------------------------------------- | ----------------------------------------------- |
| GB10 (DGX Spark), Ubuntu 24.04              | gcc 13.3; clang 18.1.3                    | neon-sve, neon-i8mm, neon-dp-a76, neon-dp, neon |
| Graviton3 (EC2 c7g, SVE of 256 bits)        | gcc 13.3; clang 18.1.3                    | the same five                                   |
| M4 Pro, macOS                               | Apple clang 21.0.0                        | neon-i8mm, neon-dp-a76, neon-dp, neon           |
| Pi 5                                        | gcc 14.2                                  | neon-dp-a76, neon-dp, neon                      |
| Pi 400 (Cortex-A72)                         | gcc 14.2                                  | neon                                            |
| RTX Spark N1X, Windows 11 on ARM            | llvm-mingw clang 23.1.2                   | the five (v2 alone is there; v3 skipped)        |
| Snapdragon 7c, Windows 11 on ARM            | llvm-mingw clang 23.1.2                   | neon-dp-a76, neon-dp, neon                      |
| 9950X, Windows 11                           | llvm-mingw clang 23.1.2; mingw-w64 gcc 13 | avx512-vnni, avx2-vnni, avx2                    |
| EC2 c7i (Xeon 8488C), Windows Server 2025   | the same two builds                       | amx-int8, avx512-vnni, avx2-vnni, avx2          |
| EC2 c8i (Xeon 6975P-C), Windows Server 2025 | the same two builds                       | the same four                                   |

So the NEON tiles, which end in the same `if (add)` C as x86's, are
ref's bits in every rounding q8check has under clang 18, on the GB10 and
on a Graviton3; this date's fix needed no counterpart there. The Windows
builds were made on the 9950X (the block loop's assembly under clang for
Windows among them). On the two AMX Xeons under Windows, test.wav
through each of the four backends by name, v2 and v3, normal and fast,
is ref's bytes from both builds, 32 transcripts an instance, and the
tiles reshape between the modes in one sitting as on Linux (one run
each, two threads, gcc: the c7i 1.098 s normal and 0.929 s fast, the c8i
0.828 and 0.682).

Not run: Android; the Pi 3B+ (its backend, neon, ran on the Pi 400 and
on every machine above it).

## 2026-11-24 - the diarizer's passes on the 9950X: where sixteen threads wait (hypothesis)

The ten minutes (test10.wav, `pktito-c bench -m nemotron-3-diarization.pkf`)
at 6b393ee, gcc 15.2, avx512-vnni, best of 5: 0.941 to 0.958 s at the
default 16 threads (one a core: cpu_capacity is 1024 on all 32 CPUs under
WSL, so pk_os_cores_but_slowest gives every core and the diarizer does not
race), 0.958 at 8, 0.87 to 0.88 at 20 to 28, 1.24 at 32; clang 21.1.8
0.964 at 16. The machine has two states a sitting apart, 0.875 and 0.945
s for the same binary, so every comparison below is interleaved in one
sitting. Eight threads are as fast as sixteen: per pass, from a pool with
a clock around each job (not committed), five runs at 8 and 16 threads,
ms a run:

| pass                      | items a job | 8 threads | 16 threads | of it the caller's wait at 16 |
| ------------------------- | ----------- | --------- | ---------- | ----------------------------- |
| the products (pk_gemm_on) | 8 to 32     | 524       | 475        | 105                           |
| attention (att_item)      | 344         | 292       | 196        | 7                             |
| the keys (keys_item)      | 8, a head   | 49        | 73         | 29                            |
| V's panels (panel_item)   | 8           | 22        | 56         | 21                            |
| normq                     | 43          | 20        | 35         | 7                             |
| rotation (rope_item)      | 43          | 14        | 28         | 5                             |
| pk_quantize_on            | 43          | 7         | 19         | 4                             |

The keys and V's panels are a job of 8 items, so half of sixteen threads
wait out each, and their items read lines the product before wrote on
every core. Hypotheses, each the same bits:

- H1. The keys in two jobs: each head's mean by dimensions, 16 a item (32
  items, each mean the same sum in the same order), then the keys
  quantized into their panels 16 frames an item (344 items). The keys'
  73 ms to some 20; the run 4 to 5% faster at 16 threads.
- H2. V's panels split by columns as well as rows, as pk_gemm_on splits
  (whole sixteens, every output one call's), to fill the pool's rounds.
  56 ms to some 25; 2 to 3%.
- H3. The products' split for one kind of core: their caller's wait is
  105 ms of 475 at 16 threads, where each job is one or two rounds of
  items. More, smaller items, or whole-width items first (pk-gemm-split,
  2026-11-03: -3.4/-4.6% on this machine for the recognizer); to be
  measured.

The packed activations that backend/neon has (pk_k_act_pack) are not
among them: the zmm tile's per-call copy of its columns, skipped
outright (wrong bits, a timing only), moved the run 0.6% (0.875 to
0.870, and 0.877 to 0.867, interleaved), inside the spread.

## 2026-11-24 - the diarizer's passes on the 9950X: where sixteen threads wait (result: H1, H2, H3 kept)

The ten minutes, best of 5 a round, rounds interleaved in one sitting, 16
threads (the default), avx512-vnni; every build's `pktito-c probs
--no-hold` of test10.wav the same bytes as 6b393ee's, and test3.wav's
the same through ref, avx2, avx2-vnni and avx512-vnni:

| tree                 | gcc 15.2, four rounds | clang 21.1.8, four rounds |
| -------------------- | --------------------- | ------------------------- |
| 6b393ee              | 0.952 to 0.967 s      | 0.966 to 0.992 s          |
| H1, the keys in two  | 0.932 to 0.952        |                           |
| H1 + H2, V's columns | 0.906 to 0.921        |                           |
| H1 + H2 + H3         | 0.826 to 0.839        | 0.835 to 0.862            |

H1 1.6% where 4 to 5 was predicted; H2 a further 2.5 to 3%. H3, built
first as a variable (not committed): at least R rounds of items where
the columns allow (chunks of 48 or more, 8 at most), the rest of the
rule as it was. Three rounds of each R interleaved, the ten minutes at
16 threads: R 0 (the rule before) 0.900 to 0.911, 2 0.882, 3 0.816 to
0.821, 4 0.822 to 0.840, 6 0.817 to 0.833. Three it is: the up product
(32 slices) is one round at 16 threads until then. At other counts, R 0
against 3, two rounds: 4 threads 1.677-1.690 against 1.679, 8 0.974-0.987
against 0.965-0.977, 12 0.913-0.927 against 0.888-0.894, 20 0.821-0.847
against 0.810-0.817, 24 0.847-0.863 against 0.808-0.815. So sixteen
threads are now as fast as twenty, where they were 9% slower.

The same variable on the recognizer here, v2 on test3.wav (180 s), three
rounds: 16 threads 0.471-0.487 s either way, 8 threads 0.583-0.638
against 0.582-0.618. And on two machines that are not WSL, default
threads, three interleaved rounds each:

| machine                        | compiler | diarizer, R 0 / R 3       | recognizer v2, R 0 / R 3  |
| ------------------------------ | -------- | ------------------------- | ------------------------- |
| Strix Halo (Ryzen AI MAX+ 395) | gcc 13.3 | 1.095-1.097 / 1.091-1.095 | 0.617-0.624 / 0.614-0.630 |
| i9-12900HK, 14 threads         | gcc 15.2 | 3.701-3.732 / 3.698-3.716 | 2.239-2.249 / 2.229-2.251 |

Level on both. The Strix Halo runs its first run after an idle spell
fast (0.866 s) and the rest at its power limit (1.09), so only the later
rounds are compared. Why the 9950X under WSL gains and these do not is
not separated here: its threads' items are unequal in time (the
caller's wait at 16 threads was 105 ms of the products' 475 before), and
three rounds is room for the pool to even them; the Strix Halo, whose
sixteen threads are power-bound, and the 12900HK, which races its
P-cores against every core, may not have the spread to win back. Native
Windows on the 9950X is not measured.

After the three, a run's passes at 16 threads, gcc, ms a run: the
products 408 (the caller's wait 50), attention 199, V's panels 44,
normq 36, rotation 28, the keys 25 and their means 16, pk_quantize_on 20. Bigger attention blocks (ATT_BLOCK 32, 48, 64 queries for 16, the
same bits) moved nothing: 0.820 to 0.833 s each against 0.823 to 0.833,
three rounds. An item's time there is mostly P·V's float product, at its
FMAs' bound.

## 2026-11-24 - the diarizer's q, k, v, rotation and keys as one job (hypothesis)

After the three above, a layer's attention half is six jobs before the
scores: q, k, V's panels, the rotation, the keys' means, the keys; 44 +
28 + 16 + 25 ms a run of them besides the two products, each a round
trip of the pool and a read of lines another core wrote.

H4. One job of three products' items: k first, a whole head an item
(every column, so its tile is the head's every key: the rotation, the
mean in frame order, the subtraction and the keys' panels done in the
tile while it is in the core's cache), then q's items (each rotating and
quantizing its tile's queries), then V's. The same operations in the same
order on every value, so the same bits. Predicted: the rotation's,
means' and keys' 69 ms mostly gone, two jobs fewer a layer; the run 5 to
8% faster at 16 threads. The 8 whole heads are the largest items and go
first, so they end before the job does at 16 threads; at 2 to 8 threads
they are a larger share and the gain smaller.

## 2026-11-24 - the diarizer's q, k, v, rotation and keys as one job (result: kept)

Built as the hypothesis has it (pk_parts_on, pk_gemm_part,
pk_panels_part in core/passes.c). test10.wav's rows the same bytes as
before, test3.wav's through ref, avx2, avx2-vnni and avx512-vnni. The
ten minutes at 16 threads, four interleaved rounds, best of 5 each:

| compiler     | before           | one job          |
| ------------ | ---------------- | ---------------- |
| gcc 15.2     | 0.818 to 0.822 s | 0.793 to 0.801 s |
| clang 21.1.8 | 0.840 to 0.844   | 0.812 to 0.814   |

3.0 and 3.3%, where 5 to 8 was predicted. At fewer threads, the three
minutes (test3.wav), two rounds, gcc: 1 thread 1.682-1.687 to
1.671-1.680, 2 0.886-0.893 to 0.884-0.888, 4 0.473-0.477 to 0.472, 8
0.270-0.274 to 0.269-0.272: no loss where the 8 whole heads are a larger
share of the job. Arm is built (aarch64 gcc, cross) and not run: its
packed path takes the three parts' columns from one pk, which
packed_for resets three times before the job starts.

## 2026-11-24 - the attention's output quantized in its items (result: kept; built before this entry)

The attention's output went to the output projection through a job of
its own, pk_quantize_on, 20 ms a run at 16 threads. A head's 64 inputs
are two whole blocks of 32, so each attention item now quantizes its own
16 queries' slice of them (pk_quant_part, the same bytes as the whole
column's) while they are in its cache, and the job is gone. Six
interleaved rounds, the ten minutes at 16 threads: gcc 15.2 0.804-0.811
s to 0.794-0.797, clang 21.1.8 0.816-0.821 to 0.800-0.810; 1.3 and 1.6%.
This entry was written after the change was built and measured, not
before.

## 2026-11-24 - the layer norms made by the products that take them (hypothesis)

Two jobs a layer are normq, LN(x) quantized into the products'
activations, 36 ms a run at 16 threads, each a round trip of the pool.
H6: the product makes them on demand instead, as backend/neon's packed
columns are made (passes.c, pack): an item first makes each sixteen of
its columns that no item has begun, the layer norm and the quantizing
of those 16 frames, then waits for those another item is at, then runs.
The qkv job's three parts share one set. The same operations on every
frame, so the same bits. Predicted: most of the 36 ms, the run 2 to 4%
faster at 16 threads.

## 2026-11-24 - the layer norms made by the products that take them (result: rejected)

Built as H6 has it (a pk_make in passes.c, both of a layer's normq jobs
folded into the products after them), the same bytes. Five interleaved
rounds, the ten minutes at 16 threads: gcc 15.2 0.789-0.797 s before,
0.792-0.797 with it; clang 21.1.8 0.805-0.810 before, 0.801-0.815. Level:
the job saved is paid back in the items' waits for the sixteens other
items are making, every item of the first round needing all of them
(K's whole heads) or a third. Not kept.

## 2026-11-24 - the softmax in zmm (hypothesis)

An attention item's time, rdtsc around its parts (not committed), the
ten minutes' six runs at 16 threads, Gcycles: the scores' int8 product
13.7, the softmax 20.1, P·V 30.3, the output's quantizing 3.2; at one
thread 9.2, 16.1, 20.4, 1.1. The softmax is the one float kernel the
AVX-512 builds still run in ymm, about a cycle an element at one thread.
In zmm as the others are (2026-10, the float kernels in zmm): the scale
and the maximum, exact either way; the exponent's z_exp, lane for lane
v_exp; the sums one zmm whose lane l holds what the ymm pair's lane l
did (element i in lane i % 16), and a last 8 in ymm into its lower half;
so ref's bits (tests/kcheck's softmax, lengths 1 to 700). Predicted: the
softmax's share of the attention halved, the ten minutes 3 to 4% faster
at 16 threads.

## 2026-11-24 - the softmax in zmm (result: kept)

kcheck's softmax cases ref's bits under gcc 15.2 and clang 21.1.8 on
avx512-vnni, avx2-vnni and avx2; test10.wav's rows the same bytes. The
ten minutes at 16 threads, five interleaved rounds (the machine's slower
state came on in the fourth, so a round's pair is the comparison): gcc
0.791/0.761, 0.791/0.765, 0.783/0.771, 0.817/0.789, 0.809/0.791 s, before
and after, 1.6 to 3.8%; clang 0.805/0.781, 0.803/0.782, 0.804/0.787,
0.826/0.807, 0.827/0.804, 2.1 to 3.0%. The three minutes on one thread
1.682-1.684 to 1.594-1.596, 5.3%. The recognizer, v2 on test3.wav, six
rounds at 16 threads 0.472-0.485 before, 0.473-0.484 after; two at one
thread 3.715-3.719, 3.712-3.715: level, its attention's rows short.

## 2026-11-24 - the diarizer's climb on other x86 machines (a measurement)

6b393ee against cda70af (the five changes above), the ten minutes, best
of 5 a round, rounds interleaved, default threads; every machine's rows
of test10.wav the same bytes from both trees on every backend run there.
check-c passes at cda70af on the c7i and the c8a under gcc 13.3 and
clang 18.1.3, kcheck and q8check holding amx-int8 to ref's bits on the
c7i (the softmax in zmm is that build's too).

| machine                                   | threads | backend     | compiler     | 6b393ee       | cda70af     |
| ----------------------------------------- | ------- | ----------- | ------------ | ------------- | ----------- |
| 9950X, WSL                                | 16      | avx512-vnni | gcc 15.2     | 0.952-0.967 s | 0.761-0.791 |
| 9950X, WSL, held to avx2                  | 16      | avx2        | gcc 15.2     | 2.196-2.224   | 1.706-1.713 |
| 9950X, WSL, held to avx2-vnni             | 16      | avx2-vnni   | gcc 15.2     | 1.360-1.365   | 1.125-1.134 |
| EC2 c8a.4xlarge (EPYC 9R45, Zen 5)        | 16      | avx512-vnni | gcc 13.3     | 0.884-0.912   | 0.771-0.794 |
| the same, held to avx2                    | 16      | avx2        | gcc 13.3     | 1.706-1.751   | 1.563-1.635 |
| Strix Halo (Ryzen AI MAX+ 395), Linux     | 16      | avx512-vnni | gcc 13.3     | 1.139-1.146   | 1.050-1.054 |
| the same, held to avx2-vnni               | 16      | avx2-vnni   | gcc 13.3     | 1.606-1.612   | 1.544-1.550 |
| the same, held to avx2                    | 16      | avx2        | gcc 13.3     | 2.327-2.338   | 2.219-2.226 |
| EC2 c7i.2xlarge (Xeon 8488C), 4 cores     | 4       | amx-int8    | gcc 13.3     | 3.741-3.807   | 3.564-3.706 |
| the same, held to avx512-vnni             | 4       | avx512-vnni | gcc 13.3     | 4.334-4.415   | 4.228-4.256 |
| i9-12900HK, Linux                         | 14      | avx2-vnni   | gcc 15.2     | 4.039-4.054   | 3.665-3.671 |
| the same, held to avx2                    | 14      | avx2        | gcc 15.2     | 6.215-6.223   | 5.625-5.631 |
| Core 3 304 (1 P + 4 E), Windows 11, mingw | 5       | avx2-vnni   | gcc 13 win32 | 5.817-5.924   | 5.707-5.740 |
| Ryzen 7 5700X (Zen 3), Linux              | 8       | avx2        | gcc 12.3     | 3.687-3.744   | 3.741-3.778 |
| the same                                  | 8       | avx2        | gcc 11.4     | 3.714-3.746   | 3.737-3.757 |

The Core 3 304 ran with Windows Update busy beside it (TiWorker), two
rounds. The Zen 3 is the one that loses. By commit there, gcc 12.3, four
rounds in an order and its reverse (687958a 048c121 d9e6fa1 6b393ee, then
back): 6b393ee 3.748-3.753, d9e6fa1 3.741-3.754, 048c121 3.760-3.778,
687958a 3.755-3.785. So the three rounds and the keys' two jobs are level
there, and the one qkv job costs 0.5 to 0.7%: by its profile (PROFILE=1,
two runs each) the job took 702-709 ms a run where q, k, v took 606-614,
the rotation 25 and the keys and their means about 36 within the
attention's 881-886 (845 after), some 35 ms more than the work it took
on. The same split on the others: the Strix Halo 1.092-1.096 to
1.079-1.085 (1.0%), the 12900HK 3.684-3.698 to 3.667-3.700 (level). On a
single CCD of eight cores with the products in the plain AVX2 tile the
passes it folded in were cheap, and the fold's cost is not found here.
Left open: why, and a form of the fold that keeps the Zen 3 level.

## 2026-11-24 - the Zen 3's cost of the one qkv job, and ff by column chunk (measurements; one change kept)

Where the Zen 3 (Ryzen 7 5700X, avx2, 8 threads, gcc 12.3) pays for
048c121. Thread time in the items (rdtsc, not committed), the ten
minutes' runs: before it the rotation's items 3.04 Gcycles, the means'
2.27 and the keys' 2.94, 8.25 in all; after it K's tiles (rotation,
mean, keys) 7.76 and Q's (rotation, quantizing) 3.83, 11.59. The
products themselves are level (K's whole heads 27.8 Gcycles, Q's
chunks 27.0), and q8bench there runs 684, 342 and 228 columns a call at
87.5 to 89.0 GMAC/s alike, so it is not the whole-width K. The same work
in the tiles takes 40% more thread time there; on Zen 5 the jobs it
saves are worth more than that. Variants, each the same bytes, the ten
minutes, rounds in an order and its reverse:

| variant                                                                  | Zen 3, gcc 12.3 (8 thr.) | 9950X, gcc 15.2 (16) |
| ------------------------------------------------------------------------ | ------------------------ | -------------------- |
| d9e6fa1, before the job                                                  | 3.705-3.753 s            |                      |
| cda70af                                                                  | 3.751-3.800              | 0.765-0.766          |
| A: K's frames turned as they go into the mean (one pass)                 | 3.752-3.778              | 0.756-0.768          |
| B: K split as Q, its rotation in its tiles, the means and keys jobs back | 3.750-3.789              | 0.788-0.790          |
| Q: the queries turned and quantized in a job of their own                | 3.725-3.756              | 0.767-0.774          |
| S: the three parts as three jobs                                         | 3.775-3.791              | 0.820-0.826          |
| A + the rotation's loop vectorized (restrict)                            | 3.753-3.776              | 0.755-0.765          |

At 4 threads on the Zen 3 A against d9e6fa1 is the same, 6.544-6.740
against 6.499-6.635. None brings the Zen 3 back. The rotation's loop
was scalar (its halves could alias as gcc and clang saw them); with
restrict both vectorize it, the bytes the same, and it moves nothing
measurable on either machine, so it is not kept. A is kept: level on the
9950X under both compilers (gcc above; clang 0.771-0.780 against
0.773-0.779) and 1.2% on the Strix Halo, 1.036-1.040 s against
1.049-1.051 (gcc 13.3, three rounds); on the 12900HK level, 3.668-3.697
against 3.663-3.703 (gcc 15.2). Left open: what the Zen 3 pays
for in the tiles.

ff by column chunk (an item a chunk of frames: up, GELU and its
quantizing, down, all its rows, in that core; one job where there were
two), as a variable for the chunk, the same bytes. The ten minutes, three
rounds: 9950X, gcc 15.2, the two jobs 0.757-0.767 s; chunks of 12
0.789-0.793, 18 0.768-0.774, 24 0.759-0.774, 36 0.792-0.796, 48
0.806-0.810. Strix Halo, gcc 13.3: two jobs 1.036-1.040; 24 1.044-1.046;
12 1.113-1.118. Rejected. Twelve to 24 frames are 29 to 57 items, so a
chunk wide enough for each call's own work (the panels' weight sums,
the copy of its columns) is too few items to fill sixteen threads'
rounds, and each item streams all 2 MB of the layer's ff weights.

## 2026-12-03 - the speaker embedder's kernels (LIB-19): hypothesis

ReDimNet2 B2 on a 4 s clip (tests/data/test.wav at 10 s, `pktito-c bench
-m redimnet2-b2-vox2-lm.pkf --at 10 --seconds 4`), 9950X, gcc 15.2,
avx512-vnni with ref's six embedder kernels: 53.8 ms at 1 thread, 13.3 ms
at 16. Each kernel call timed at its dispatch in backend/kernels.c (1
thread, not committed), a run: dwconv2d 24.5 ms (46%), gemm_f32 12.8
(24%), patchconv 7.0 (13%), chanscale 4.8 (9%, 11,110 calls, 11,088 of
them one frame of 1440), layernorm_div 1.6, gelu_tanh 0.8, tanh 0.5.
The shapes: dwconv2d 3x3 over 6 to 72 bands of 40, 120 or 240 channels,
1-D taps of 7 to 59 over 48, 72 or 144 channels, and the stem's 3x3 from
one channel to 20; patchconv to 40, 120 or 240 channels; layer norms of
20 to 144.

Hypothesis: every one of the six is the same arithmetic in each channel
(or element) with no sum across them but layernorm_div's lanes, so eight
channels in a ymm (sixteen in a zmm) do ref's operations in ref's order,
products rounded and then added as ref writes them, and give its bits.
ref's loops run one channel at a time with the weights at a stride of
kf \* kt; turned tap-major on the stack, as k_dwconv does, the depthwise
convolutions should be bound by the adds' latency over 5 to 30 chains,
about 8x on dwconv2d and patchconv, which is 25 to 28 ms of the 53.8.
chanscale's one-frame calls cost the call as much as the work, so it is
the loop's form there and not much. The three small ones are written for
the same reason as the family's other elementwise kernels, if they
measure.

## 2026-12-03 - the speaker embedder's kernels: results (all six kept)

Measured at e9846e6 (embed with main merged), 9950X, `pktito-c bench -m
redimnet2-b2-vox2-lm.pkf --at 20 --seconds 4 tests/data/test.wav`, best of
20, three rounds alternating the builds, ranges over the rounds:

| build               | 1 thread       | 8 threads   | default (16) |
| ------------------- | -------------- | ----------- | ------------ |
| gcc 15.2, ref's six | 52.97-53.00 ms | 10.97-11.04 | 12.64-12.88  |
| gcc 15.2, these     | 22.84-22.84    | 5.91-6.05   | 10.19-10.34  |
| clang 21.1, ref's   | 74.62-74.89    | 13.60-13.67 | 13.78-13.98  |
| clang 21.1, these   | 24.20-24.51    | 6.02-6.10   | 10.06-10.31  |

The embedding's bytes are ref's from every backend (PKTITO_KERNELS=ref,
avx2, avx2-vnni, avx512-vnni) and both compilers, on the 4 s clip and on
the whole of conv2.wav; tests/kcheck 2530 cases each. Per kernel at 1
thread, a run (the dispatch timing above): dwconv2d 24.5 -> 4.4 ms,
patchconv 7.0 -> 0.8, chanscale 4.8 -> 1.6, layernorm_div 1.6 -> 0.8,
gelu_tanh 0.8 -> 0.04, tanh 0.5 -> 0.02; gemm_f32, not one of the six,
12.1 ms of 23.5 is now half the run.

dwconv2d, the steps (gcc, 1 thread, whole runs): eight channels a ymm in
blocks of four, a position at a time, 54.0 -> 25.1 ms; two positions
along f at a time where both have every tap along it, each weight
loaded once for both, 24.3 -> 23.0, kept. In a microbenchmark of the
costliest shape (3x3 over 396 x 72 of 40 channels, four calls a run)
ref takes 1690 us and the ymm form 422, 74 cycles a position for its
45 products.

Rejected: dwconv2d in zmm on avx512-vnni (sixteen channels, the last
block masked). 40 channels are two zmm and a half-empty third; at 1
thread 24.4 -> 25.0 ms, at 16 10.0 -> 9.8, and the microbenchmark's 40
channels 422 -> 510 us (240 channels 43 -> 37). Not a gain where the
time is, and more code.

Not the kernels': the run is fastest at 8 threads on this 16-core,
two-CCD part, before and after (5.9-6.1 ms against 10.2-10.3 at the
default 16). At 16 threads the kernels' thread time is about 52 ms of
a 10.4 ms run's 166 thread-ms, and dwconv2d's grows from 4.4 ms at 1
thread to 19.6 at 16 over 3856 items: a 4 s clip is too little work to
pay for the second CCD. The thread count is core/embed.c's, not a
kernel's: left to it.

## 2026-12-03 - gemm_f32 at the speaker embedder's shapes (measurement; nothing changed)

After a970c72, gemm_f32 is about half of B2's 4 s clip at 1 thread
(12.1 ms of 23.5). Its time a run by shape, 9950X, gcc 15.2, avx512-vnni,
dispatch timing (not committed): 4000 calls of 48 rows x 40 inputs x 64
frames 3.5 ms, 514 of 128 x 120 x 64 3.1 ms, 6 of 240 x 240 x 594 1.3 ms,
then single calls of 1440 x 128 x 396, 512 x 400 x 399, 128 x 1440 x 396
about 0.5 ms each. A microbenchmark of the table's own gemm_f32 at those
shapes, warm, best of 7:

| shape (rows x n x T) | avx2        | avx2-vnni | avx512-vnni |
| -------------------- | ----------- | --------- | ----------- |
| 48 x 40 x 64         | 79.7 GMAC/s | 81.6      | 157.5       |
| 128 x 120 x 64       | 81.6        | 81.3      | 170.5       |
| 240 x 240 x 594      | 82.0        | 81.4      | 170.7       |
| 1440 x 128 x 396     | 81.8        | 82.0      | 173.3       |

Zen 5 issues two FMAs a cycle: 16 MACs a cycle in ymm, 32 in zmm, at
about 5.7 GHz on one core 91 and 182 GMAC/s. The ymm form runs at 88-90%
of that and the zmm form at 86-95%, the least at the smallest shape. The
most a better tile could give back is the 48 x 40 x 64 calls' 14%, about
0.4 ms of a 23 ms run, under 2%, in a kernel the recognizer and the VAD
share. Not attempted. What remains of the embedder at 1 thread is the
arithmetic itself.

## 2026-12-07 - Cohere Transcribe 2 nano: the word times' CTC head (hypothesis)

Not a kernel's change: core/cohere_align.c's use of pk_k_gemm_q8, measured
here because this backend is what the 9950X runs. `pktito-c bench` on
tests/data/test.wav (60 s, three chunks, 180 tokens), cohere-transcribe-
2.0-nano.pkf at edf4e9c, with a transformers run on the GPU beside it
(so rough): 1 thread 1.207 s, of it word times 0.180 s; 16 threads 0.703 s,
word times 0.030 s. A quiet baseline is with the result.

Where the 0.180 s should be, by the shapes: the CTC head is 14976 rows of
768 over a chunk's 250 frames, 2.9 G int8 MACs a 20 s chunk, and its
log-softmax 3.7 M pk_expf; the boundary head is 3.5 G float32 MACs.

The alignment is a Viterbi path over the transcript's labels and the
blank. Every path takes one emission from every frame, so what
log-softmax subtracts from a frame, the same for every label, moves every
path's score by the same amount and no comparison between two of them.
The path needs the logits of the labels in the transcript and the blank
alone: the panels of 16 rows that hold them, a hundred or so of the 936.

Hypothesis: the CTC head computed for those panels alone, with no
log-softmax, takes the head's share of word times to a tenth, and word
times at 1 thread from 0.18 s to about 0.08 s (what is left is the
boundary head). The times are no longer the reference's arithmetic in the
last place: a path's score is a sum of logits (tens to a hundred each),
not of log probabilities, so it is kept in float64. Kept only if the
float32 file's words stay as near transformers' as they are (10667 of
10678 on its frames, docs/COHERE.md) and the int8 file's as near (10441).

## 2026-12-07 - Cohere nano: the word times' CTC head (result: kept)

9950X, gcc 15.2, avx512-vnni, quiet, `pktito-c bench` on test.wav, two
runs each, before (edf4e9c) and after:

| threads | run before     | after        | word times before | after        |
| ------- | -------------- | ------------ | ----------------- | ------------ |
| 1       | 1.193, 1.182 s | 1.091, 1.080 | 0.181, 0.179 s    | 0.075, 0.074 |
| 16      | 0.415, 0.419   | 0.411, 0.408 | 0.028, 0.029      | 0.018, 0.017 |

9% of the run at 1 thread, as the hypothesis had it (0.08 s); at 16 the
0.010 s is inside the run's spread and seen in the stage alone. Against
transformers' times on the 499 recordings (times as docs/COHERE.md
measures them): the float32 file 10667 of 10678 words on the reference's
frames, as before, the same 11 off; the int8 file 10443 where it was 10441. test.wav's subtitles are the same bytes. What is left of word
times at 1 thread is the boundary head, 3.5 G float32 MACs.

## 2026-12-07 - Cohere nano: a token's products, each thread its own rows (hypothesis)

Not a kernel's change: how core/cohere_decoder.c hands a token's products
to the pool. The tokens are 0.19 s of test.wav's 0.41 s at 16 threads
(1.03 to 1.06 ms each, 180 of them) and 1.50 ms each at 1.

A token is one column through the decoder's matrices: 14 MB a layer in
int8 and the head's 16.8 MB, 73 MB in all, each byte one MAC. One column
through an int8 matrix on one core of the 9950X (a loop of pk_k_gemm_q8,
1024 inputs, blocks of 32, best of 7, not committed): 164 GMAC/s over
0.5 MB that stays in L2, 55 to 60 over 134 MB. 73 MB at 55 GB/s is
1.3 ms: at 1 thread a token is the memory's speed, not the kernel's. At
16 threads it is 71 GB/s, and the larger model's token (129 MB, 2.71 ms)
48 GB/s.

The pool deals items from a counter, so which thread takes which rows of
a matrix differs token to token, and each core's cache sees all 73 MB go
by. The 9950X has 1 MB of L2 a core and 32 MB of L3 for each eight: 80 MB
in all, 5 MB a core, where a sixteenth of the decoder is 4.6 MB.

Hypothesis: with a token's products cut into as many runs of rows as
there are threads, and thread i taking run i of every matrix at every
token (any other run only when its own is taken or done), the weights
stay in the caches of the cores that read them, and a token at 16 threads
goes from 1.03 ms toward the 0.45 ms that 164 GMAC/s a core would allow
were it one core's work, at least to 0.7 ms. Nothing at 1 thread. The
outputs are the same bits: an element is still computed whole by one
call of the kernel, on whole panels. Threads are not pinned; the gain
needs the system to leave them where they are, which is to be seen.

## 2026-12-07 - Cohere nano: a token's products, each thread its own rows (result: rejected)

co_product for fewer than 16 columns cut each int8 matrix into one run of
panels a thread, an item taking its thread's run if free and the next free
one otherwise (a run went to another thread 589 times in 108,000). Same
subtitles. `pktito-c bench` on test.wav, default threads:

| board                          | run before          | after               | a token before | after            |
| ------------------------------ | ------------------- | ------------------- | -------------- | ---------------- |
| 9950X, 16 threads, avx512-vnni | 0.411, 0.408 s      | 0.387, 0.378        | 1.06, 1.05 ms  | 0.88, 0.85       |
| 12900HK, 14 threads, avx2-vnni | 1.042, 1.037, 1.042 | 1.064, 1.060, 1.054 | 2.31           | 2.40, 2.40, 2.38 |

7% of the run on the 9950X, where the hypothesis asked for 0.7 ms a token
and got 0.86; 1.8% slower on the 12900HK, whose 24 MB of L3 holds a third
of the decoder however it is dealt and whose E-cores are given a P-core's
share. Rejected: a gain on one board and a loss on the other, and telling
them apart at run time needs the caches' sizes, which core/os.c does not
read.

What the measurements say of a token on the 9950X, for whoever comes
back to it (timers round layer()'s calls, and PK_TOK_ACTIVE to set the
pool's active threads for the tokens; neither committed):

- it is the memory's work at any thread count: with the items dealt,
  1.48 ms a token at 1 thread, 1.21 at 2, 1.14 at 4, 1.19 at 8, 1.00 at
  12, 1.09 at 16. Two threads read the 73 MB as fast as sixteen;
- with each thread its own rows, 1.21 at 2, 1.15 at 4, 1.14 at 8, 0.91
  at 12, 0.85 at 16: no gain until the threads are on both halves of the
  chip, each half's L3 then asked for 36 MB of weights and not 73;
- of a 0.86 ms token, the layers' 52 products are 0.56 ms (10.8 us
  each, for 65 KB of weights a thread), the head 0.13, the attention's
  three pool runs a layer 0.15, the norms and quantizes 0.02;
- an empty pool run of 16 items at 16 threads is 2.6 us (0.95 at 8,
  0.45 at 4): 52 products and 12 attention runs are 0.17 ms a token of
  dispatch alone.

So the kernels are not what a token waits for. What would move it is
fewer bytes a token (nothing here: the weights are int8 and read once),
or a decoder that fits the caches of the threads reading it (this
entry's, where there are two L3s), or fewer pool runs a token (q, k and
v as one run, gate and up as one, the attention of one query on the
calling thread: 0.1 ms of 1.03 at most, not tried).

## 2026-12-07 - Cohere nano's encoder: the passes between the products (hypotheses)

Not kernels': core/cohere_encoder.c's passes. test.wav's encoder is
0.174 to 0.175 s at 16 threads and 0.68 to 0.69 at 1 (`pktito-c bench`,
f365e25). By pass, timers round co_encode's calls, one cold run each
(not committed), at 16 threads, 8 and 1:

| pass                                                | 16      | 8     | 1     |
| --------------------------------------------------- | ------- | ----- | ----- |
| products                                            | 0.122 s | 0.109 | 0.531 |
| queries and keys normed, rotated, packed (qkv_item) | 0.032   | 0.031 | 0.020 |
| subsampling                                         | 0.020   | 0.019 | 0.042 |
| quantize                                            | 0.014   | 0.006 | 0.020 |
| residual add                                        | 0.010   | 0.005 | 0.004 |
| attention                                           | 0.009   | 0.009 | 0.062 |
| RMS norms                                           | 0.008   | 0.004 | 0.008 |
| gate (silu, multiply)                               | 0.007   | 0.004 | 0.017 |

At 16 threads the passes that are not products are 0.10 s of 0.22, and
two of them are slower on 16 threads than on 1.

A. qkv_item is a frame an item, and writes that frame's keys into panels
where 16 frames share each 64 bytes: sixteen threads write the same
lines. Hypothesis: 16 frames an item, the 16 of a panel's column group,
takes the pass at 16 threads from 0.032 s to under 0.005 and the encoder
from 0.175 to about 0.15. Nothing at 1 thread. Same bits: a frame's
arithmetic is its own.

B. The residual add is a pass on the calling thread over what sixteen
threads have just written. pk_k_gemm_q8 takes `add`, the residual stream
as its output: out + v, which co_add's x + r is, the same bits. Hypothesis:
the last product of each module added into x by the kernel (an int8 matrix
of one plane; the others as now) takes the 0.010 s away at 16 threads,
0.004 at 1.

## 2026-12-07 - Cohere nano's encoder: A and B (results: both kept), and C (hypothesis)

9950X, quiet, `pktito-c bench` on test.wav, two runs each, same subtitles:

|                                       | encoder at 16 threads | run at 16      | encoder at 1 |
| ------------------------------------- | --------------------- | -------------- | ------------ |
| f365e25                               | 0.174, 0.175 s        | 0.411, 0.408 s | 0.682, 0.685 |
| A: qkv_item 16 frames an item         | 0.148, 0.148          | 0.383, 0.384   | 0.682, 0.680 |
| A and B: the kernel adds the residual | 0.141, 0.140          | 0.384, 0.378   | 0.679, 0.684 |

A is the 0.027 s the hypothesis named. B is 0.007 of the 0.010, and
nothing at 1 thread, where the hypothesis had 0.004: inside that
stage's spread there.

C. Every RMS norm is followed by a quantize of what it wrote, and so is
the feed-forward's gate: a frame an item for the norm (T items of 768
floats), then 16 frames an item for the quantize, on whichever threads
take them. Hypothesis: the norm, or the gate, and the quantize of its 16
frames as one item, the floats still in that core's L1 when they are
quantized, takes 0.008 s of the 0.029 that the norms, gates and
quantizes are at 16 threads, and saves half the pool runs. Same bits.

## 2026-12-07 - Cohere nano's encoder: C (result: kept), and the subsampling's items (a trial, kept)

C, the norm or the gate with its quantize as one item of 16 frames: the
encoder at 16 threads 0.141, 0.140 -> 0.135, 0.135 s; at 1 thread 0.679,
0.684 -> 0.673, 0.678. The run at 16 threads 0.369, 0.372 s. 0.006 of the
0.008 the hypothesis named. Same subtitles.

The passes again after A, B and C (timers, warm, the stage's 0.135 s at
16 threads shared out by them): products 0.092, subsampling 0.017, gate
and its quantize 0.009, attention 0.009, norms and their quantizes 0.008,
qkv 0.007. The products are no faster at 16 threads than at 8 (0.52 s at
1 thread, 0.093 at 8, 0.092 at 16). Parakeet v3 on the same clip: 1.239 s
at 1 thread, 0.352 at 4, 0.194 at 8, 0.161 at 16, so 7.7 times is what
sixteen threads give that model here, and this encoder has 5.

The subsampling was 0.037 s at 1 thread and 0.017 at 16: 16 frames an
item is 16 items for a 20 s chunk, one a thread. Tried before it was
written down as a hypothesis, which it would have been: more items than
threads let a thread that finishes early take another, at the cost of
the edge rows each item makes again.

| CO_SUB_BLOCK | encoder at 16 threads | at 1         |
| ------------ | --------------------- | ------------ |
| 16           | 0.135, 0.135 s        | 0.673, 0.678 |
| 8            | 0.126, 0.128          | 0.677, 0.680 |
| 4            | 0.124, 0.122          | 0.681, 0.693 |

8 kept: most of the gain, and nothing a single thread can see. The run
at 16 threads is 0.366, 0.365 s, where f365e25 was 0.411, 0.408; at 1
thread 1.068 where it was 1.091, 1.080.

## 2026-12-08 - Cohere nano's threads on the 12900HK, and which of its cores are fast (results: kept)

The hypothesis is backend/neon/CLIMB.md's of this day, from the M4 Pro:
the transcriber's pool a thread a core of every kind but the slowest.
The 12900HK (six P, eight E, Ubuntu's Linux 7.0.0-38, gcc 15.2,
avx2-vnni), e978b93, test.wav, `pktito-c bench -t N`, best of 3:

| threads         | whole   | encoder | tokens          |
| --------------- | ------- | ------- | --------------- |
| 1               | 2.423 s | 1.531   | 0.623 (3.46 ms) |
| 6               | 0.854   | 0.458   | 0.283 (1.57)    |
| 8               | 0.946   | 0.485   | 0.353 (1.96)    |
| 12              | 0.937   | 0.437   | 0.394 (2.19)    |
| 14, the default | 0.971   | 0.455   | 0.413 (2.29)    |
| 16              | 0.970   | 0.458   | 0.409 (2.27)    |
| 20              | 0.938   | 0.453   | 0.379 (2.10)    |

As on the M4 Pro, the tokens are quickest on the fast cores alone and
the encoder gains nothing past them.

With the pool pk_os_cores_but_slowest's, the default stayed 14: under
this kernel every one of the board's twenty CPUs says cpu_capacity 1024,
P and E alike, where the kernels before said none and core/os.c read the
cpufreq maxima (5.0 and 4.9 GHz for the P cores, 3.8 for the E), so
pk_os_fast_cores and pk_os_cores_but_slowest had been answering "one
kind" here for every model since the kernel changed. core/os.c now takes
the cpufreq maxima where every core's capacity is the same. After, three
runs each:

|                                           | before (14 threads)         | after                           |
| ----------------------------------------- | --------------------------- | ------------------------------- |
| Cohere nano, test.wav                     | 0.912, 0.969, 0.966 s       | 0.851, 0.852, 0.852 (6 threads) |
| Parakeet v2, --cpu, best of 5, two rounds | 0.739, 0.726                | 0.770, 0.728                    |
| Parakeet v3, the same                     | 0.748, 0.744                | 0.745, 0.745                    |
| the diarizer alone, bench --speakers      | 0.333, 0.332                | 0.332, 0.332                    |
| B2's embedding of 4 s, best of 20 (mean)  | 16.64 ms (17.22), 8 threads | 16.95 (17.48), 6 threads        |
| B4's                                      | 57.40 (57.97), 8            | 58.46 (59.56), 6                |

Parakeet and the diarizer race the fast kind against every core and keep
what they kept. The embedders' count goes from eight to the six P cores
and they are 2% slower by it (at -t 8 after: 16.88 and 57.01 ms), which
is the count's rule (backend/neon/CLIMB.md, 2026-12-06) meeting a board
it was not measured on. KEPT, both: nano's default is 12% quicker here.

Not done: the embedders' count on a board of six fast cores and eight
slow, where eight threads are 2% better than six.

## 2026-12-08: Qwen's threads on the 12900HK

Hypothesis, before the edit: Qwen's engine takes a thread a core of every
kind (core/qwen.c, pk_qwen_new: pk_os_cores, 14 here), and like Cohere's
(above, the same day) it is a decoder of one token at a time behind an
encoder, so the eight E cores cost its tokens more than they give its
encoder, and pk_os_cores_but_slowest, the six P cores, is quicker.

Before, Qwen3-ASR 0.6B in pk_asr, `pktito-c bench --no-align
tests/data/test.wav` (60 s, three chunks, 145 tokens), best of 5,
avx2-vnni, the board idle:

| `-t`    | default (14) | 20    | 14    | 8     | 6            | 4     |
| ------- | ------------ | ----- | ----- | ----- | ------------ | ----- |
| seconds | 4.191, 4.357 | 4.417 | 4.367 | 4.142 | 3.723, 3.719 | 4.094 |

After (core/qwen.c: pk_os_cores_but_slowest; `pktito-c info` says 6
threads by default for a Qwen file), the same command, three runs: 3.730,
3.711, 3.698 s, against 4.191 and 4.357 before: 12 to 15% quicker. The
`--json` document with the aligner is the one written before the edit
and the 9950X's and Pi 5's (the same bytes but for the engine's lines).
With the aligner, pktito-c whole, the files' load in it: 5.86, 5.79 s
(not timed before the edit). The 9950X has one kind of core and keeps 16
threads (2.193 s, was 2.188), the Pi 5 its four. KEPT.

Not measured: the M4 Pro, where the rule gives the ten performance cores
of fourteen, and the aligner's own count apart from the recognizer's.

## 2026-12-09 - Cohere Transcribe 2: cross-uarch x86 microkernel + engine climb (A1 rejected; A2, B1, B2, D1, D2, D4, D5 kept)

Profiled Cohere Transcribe 2 nano (`wonderland_ch_01.wav`, 640.5 s, 23 chunks, 2944 tokens) across `evo1` (Ryzen AI Max+ 395, 16c Zen 5, `avx512-vnni`), `storage1` (i9-12900HK, 6P+8E Alder Lake, `avx2-vnni`), and `orbot1` (Ryzen 7 7735HS, 8c Zen 3+, `avx2`). Key pass shares before changes: `cross.pack` (1 frame/item false sharing + 14.4 MB per-chunk `memset`) was 84.0% of cross keys on `evo1`, 39.8% on `storage1`, and 32.2% on `orbot1`; `dec.cross_att` was 27.5-49.0% of the decoder, already at ~85-90% of DRAM/IF read bandwidth (33.5 GB FP32 cross-KV read per run: 107 GB/s on `evo1`, 45-46 GB/s on `storage1`/`orbot1`); `dec.argmax` was 3.7-4.2% on x86 (18.5% on M4 Pro).

### Microkernel hypotheses and results (`backend/avx2/kernels.c`)

- **A1 (rejected)**: `k_gemm_f32` `T=1` multi-panel ZMM (`MP=8`) and YMM remainder (`MR=8/4/2`). Bit-exact (`kcheck` 3,352/3,352), but interleaved A/B was level on `evo1`, `storage1`, `orbot1`, and `gmk1` because `dec.cross_att` is DRAM/IF-bandwidth bound. Reverted.
- **A2 (kept)**: `avx512-vnni` 2-panel `q8_zmm_few` for `T = 2..16` (`PK_Q8_ZMM_XOFF = 17`) plus ZMM `k_glu` via `z_sigmoid`. `q8bench` on `evo1` jumped +53% to +69% on `T = 4..12` (`T=6`: 241.8 -> 407.8, `T=8`: 248.1 -> 378.9, `T=12`: 251.1 -> 392.2 GMAC/s) and +4-5% at `T=16` (378.9 -> 393.9). Won steady-state interleaved rounds on `evo1` 2B (`B=8`: 8.682 -> 8.631 s; `B=16`: 8.536 -> 8.480 s) and cut Intel Tiger Lake (`surface8.local`) `tokens` by -10.0% (1.452 -> 1.307 s).
- **B1 (kept)**: `avx2-vnni` `PK_Q8_XOFF = 25` (eliminates the `T=16` `wsum` cliff on Alder Lake `storage1`): `q8bench` at `T=16` jumped 189.5/182.7/200.4 -> 206.7/202.8/211.6 GMAC/s (+9.1% / +11.0% / +5.6%), `T=18` +9-11%, `T=24` +5-6%; level to +2% on Zen 5 `avx2-vnni`, zero regression at `T >= 30`.
- **B2 (kept; intermediate C 16x3 and C 16x4 rejected)**: `avx2` non-VNNI zero-spill 4-pointer inline-ASM `q8a_full4` (16x4) + 4-chain `q8_avx2_one` (`T=1`) + `q8_tile_full` (`T=2,3`). An intermediate C `16x3` tile regressed Zen 2 (`hopper0`) and Golden Cove (`storage1`) by 1-2% (worse `vpabsb` ratio), and C `16x4` spilled 143-193 times to stack under clang 21; zero-spill `q8a_full4` inline ASM eliminated the gcc/clang gap completely. `q8bench` `T=1` jumped +30% to +48% across every x86 CPU (`orbot1` 55.6 -> 76.0, `gmk1` clang 21 49.3 -> 72.9, `hopper0` 39.8 -> 56.9, `storage1` 51.7 -> 67.3 GMAC/s), and `T = 8..256` jumped +5.6% to +11.5% on Zen 3/3+ (`orbot1` 89.7 -> 95.3, `gmk1` clang 21 75.6 -> 81.8, `T=8` 76.7 -> 85.5).

### Cohere engine changes (`core/cohere*.c`, `core/env.c`, `core/asr.c`)

- **D1 (kept)**: 16-frame tiled `cross_item` + padding-only zeroing in `core/cohere_decoder.c` (removes 14.4 MB/chunk `memset` and false sharing): cross keys dropped 7.9x on `evo1` nano (0.220 -> 0.028 s) and 8.0x on 2B (0.449 -> 0.056 s), -44% on `storage1` and `hopper0`, -41% on `orbot1`.
- **D2 (kept)**: parallel + 64-float branchless block-vectorizable exact `argmax` in `core/cohere_decoder.c`: tokens -3.7% to -4.3% on x86 (-18.9% on M4 Pro).
- **D4 (kept)**: split hybrid-core tuning (`c->wide` for single-chunk encode, `c->dec_wide` raced in `co_slots_step` for batched decode and alignment; `fast <= 1` skips race and uses all cores). Fixes Wildcat Lake (1P+4E, `1t -> 5t`, 2.45x faster) and Strix Point (4 Zen 5 + 6 Zen 5c, `4t -> 10t`, +36.6% faster) while keeping fast P-cores for batched decoding on Alder Lake (`6P` decode + `14t` multi-lane encode).
- **D5 (kept)**: multi-chunk CPU encoder lanes (`PKTITO_COHERE_LANES`, 1..4; default 4 at >= 12 cores, 2 on 10-core hybrid, 1 at <= 8 cores). Eliminates cross-CCD and hybrid-core barrier stalls via chunk-level atomic work stealing: on `evo1` nano (sustained TDP) `L=1` 2.416 -> `L=2` 2.259 -> `L=3` 2.198 -> `L=4` 2.136 s; on `9950X` nano `L=1` 2.436 -> `L=4` 2.208 s; on `storage1` `L=1` 7.295 -> `L=4` 6.865 s; on single-CCD 8c `orbot1` `L=1` (7.813 s) beats `L=2..4` (7.883-8.121 s).

### Verification and cross-microarchitecture x86 results (`ch01.wav`, 640.5 s, nano unless noted)

Every host below passed `tests/kcheck` (3,352/3,352 per supported ISA), `tests/q8check` (385/385 at guard pages), and bit-exact JSON parity against `tests/data/test.cohere-nano.json` (Windows binaries cross-built via `llvm-mingw` clang and signed with Azure Trusted Signing; `gmk1` verified under both gcc 15 and clang 21).

| Host              | CPU / microarchitecture                   | OS    | Backend       | Before (`a4cf628`)   | After                                            | Speedup                |
| ----------------- | ----------------------------------------- | ----- | ------------- | -------------------- | ------------------------------------------------ | ---------------------- |
| `evo1`            | Ryzen AI Max+ 395 (16c Zen 5, sustained)  | Linux | `avx512-vnni` | 2.606 s (245.8x)     | 2.136 s (299.9x)                                 | +22.0%                 |
| `evo1` (2B)       | Ryzen AI Max+ 395 (16c Zen 5, sustained)  | Linux | `avx512-vnni` | 8.682 s (73.8x)      | 7.626 s (84.0x)                                  | +13.8%                 |
| `9950X`           | Ryzen 9 9950X (16c Zen 5)                 | WSL2  | `avx512-vnni` | 2.535 s (252.6x)     | 2.208 s (290.1x)                                 | +14.8%                 |
| `9950X` (2B)      | Ryzen 9 9950X (16c Zen 5)                 | WSL2  | `avx512-vnni` | 7.985 s (80.2x)      | 7.326 s (`L=2`: 7.265 s, 88.2x)                  | +9.0% (+9.9%)          |
| `vivobook`        | Ryzen AI 9 365 (4 Zen 5 + 6 Zen 5c)       | Win11 | `avx512-vnni` | 6.219 s (103.0x, 4t) | 4.552 s (140.7x, 10t)                            | +36.6%                 |
| `lenny.local`     | Ryzen 7 PRO 8840HS (8c Zen 4)             | Win11 | `avx512-vnni` | 4.838 s (132.4x)     | 4.899 s (130.7x; tokens -4.1%, 23% bg)           | level (2.0x vs `avx2`) |
| `lenny.local`     | Ryzen 7 PRO 8840HS (8c Zen 4, forced)     | Win11 | `avx2`        | 9.848 s (65.0x)      | 9.592 s (66.8x)                                  | +2.7%                  |
| `surface8.local`  | Core i7-1185G7 (4c Tiger Lake)            | Win11 | `avx512-vnni` | 8.197 s (78.1x)      | 8.221 s (77.9x; tokens 1.452 -> 1.307 s, -10.0%) | level total / -10% tok |
| `surface8.local`  | Core i7-1185G7 (4c Tiger Lake, forced)    | Win11 | `avx2`        | 17.722 s (36.1x)     | 17.360 s (36.9x; tokens -7.0%)                   | +2.1%                  |
| `storage1`        | Core i9-12900HK (6P+8E Alder Lake)        | Linux | `avx2-vnni`   | 7.486 s (85.6x, 6t)  | 6.865 s (93.3x, 14t enc / 6t dec)                | +9.0%                  |
| `desktop-9bulfme` | Core 3 304 (1P+4E Wildcat Lake)           | Win11 | `avx2-vnni`   | 25.593 s (25.0x, 1t) | 10.446 s (61.3x, 5t)                             | +145.0% (2.45x)        |
| `nucboxg5`        | Intel N97 (4c Gracemont, 12W; `test.wav`) | Win11 | `avx2-vnni`   | 3.493 s (17.2x)      | 3.481 s (17.2x; `ch01` thermally throttled)      | +0.3%                  |
| `orbot1`          | Ryzen 7 7735HS (8c Zen 3+)                | Linux | `avx2`        | 8.325 s (76.9x)      | 7.813 s (82.0x)                                  | +6.6%                  |
| `gmk1`            | Ryzen 7 7730U (8c Zen 3, 15W)             | Linux | `avx2`        | 13.960 s (45.9x)     | 12.973 s gcc / 12.952 s clang (49.5x)            | +7.8%                  |
| `hopper0`         | Ryzen 7 PRO 4750G (8c Zen 2)              | Linux | `avx2`        | 10.638 s (60.2x)     | 10.538 s (60.8x; cross -44%, tokens -3.4%)       | +0.9%                  |

Zen 4 note (`lenny.local`): Zen 4 does not expose `avx2-vnni` (`avxvnni` absent), so `avx512-vnni` (double-pumped 2x256-bit in hardware) is its only VNNI path and delivers 2.0x end-to-end speedup over `avx2` (4.84-4.90 s vs 9.59 s). Similarly, Intel Tiger Lake (`surface8.local`) lacks `avx2-vnni` and gains 2.1x from `avx512-vnni` over `avx2` (8.20 s vs 17.36 s).

## 2026-12-11 — Alder Lake and Tiger Lake, Cohere and Parakeet (hypotheses)

At a60f0b2 the 12900HK's three chunks of test.wav use three Cohere
encoder lanes. A lane takes a third of the threads whatever its chunk's
length. The lengths here are about 20, 28 and 12 seconds. A lane left
alone to finish the long one has five threads of fourteen. Time the
existing lane choices on both the minute and the 23 chunks of ch01 before
changing that split. Also time the decoder on six threads where a short
wave never reaches the race at six active slots (2026-12-10,
backend/neon-dp/CLIMB.md). On the four-core i7-1185G7, time the two
lanes and the second thread per core separately. A read of 256 MiB in
parallel measured 34 to 35 GB/s at four threads and 59 at eight. A
decoder step reads about 75 MB of weights for nano and 134 MB for 2B.

### AVX-VNNI, the offset as a starting sum (hypothesis)

On the 12900HK the feed-forwards alone are 52% of Parakeet v3's minute
in a PROFILE=1 run. For a long product the ymm tile accumulates from
zero and subtracts the same two vectors of corrections from three pairs
of sums at each block's end. The zmm pair (2026-11-09) starts each
sum at the negative correction. Try that in the ymm tile too. For 32
inputs the six subtracts follow 48 dot products. Starting with the
correction could take them off the chain at the cost of register moves
and two negations per block shared by all tiles. The int32 result fits
in either order. Inspect both compilers for spills and check the
whole run against a60f0b2.

A first test giving each spare thread to the lane with most audio
per thread left, with one chunk per lane, took 2.466 and 2.467 s
on 2B at 14 threads, against 2.62 to 2.67. Verify at other lengths.
Where a wave is too small to race the decoder, try narrowing its
pool once for the whole decode. Returning to all fourteen threads
after each step only to set it to six again wakes eight threads
with no work for them. Leave a larger wave's race and any result
from it alone. Also test capping the prefill at each lane's share
instead of reactivating its whole pool.

### Scheduling and the product's items (hypotheses)

On a 14-thread multi-lane run a step may pick six fast threads and
put the other eight back after each token, even though the next step
is another token. Keep the chosen width until the wave ends. Try
at most one lane per substantial chunk and use the queue for a short
tail, against giving the longest chunks more threads. Try the
smaller of a lane's share and its prompt width separately.

The encoder tiles get a 192 KiB copy of the activations per thread.
The 2B feed-forward has 3840 inputs on the way down, just 48 frames
per copy. Try longer and shorter blocks to trade the repeated weight
sums against cache pressure. In the caller try a different split
between rows and frames for these shapes. The decoder has only a few
frames but hundreds of jobs a token. Measure the cost of the queue
by assigning each worker its first item without contending for the
counter. That may lose when the caller can finish a small job before
a worker starts.

On Tiger Lake try the lone-panel tile (one panel by 12 columns)
throughout instead of the two-panel tile picked on Zen 5 (two by
six). That doubles the activation broadcasts but halves the weight
traffic and leaves the arithmetic alone. On Alder Lake look at what
both compilers made of the inner loop. Try keeping the three columns'
activations together in the offset copy to simplify addressing, and
making the copy in larger units than the 32-byte broadcast group.

### Filling the last wave (hypothesis)

The three lengths above were a guess. The JSON for Cohere on test.wav
gives 28.6, 28.9 and 2.3 s. Equal shares leave 4 of 14 threads idle
for most of that wave. On a two-chunk recording the helper pool's
seven-thread capacity limits the benefit of sharing, and on longer
ones the last wave can have five to seven chunks for four lanes.
Try using fewer lanes where they divide the work evenly and compare
to the queue. Also try giving each lane a share for a whole number
of chunks when the count falls just short of a multiple of four.
Test on prefixes from a different recording. A simple policy that
only lends to long chunks in a one-chunk-per-lane wave is preferable
if the extra scheduling buys little.

The 1185G7 sustains about 220 GMAC/s on a single thread with a
long column tile. The 8-column decode cases are a different problem.
Check whether the offset copy used in the long tile also pays for
itself on the medium widths of the Cohere decoder. Likewise on the
12900HK. Try the crossover on the real widths with their changing
active counts. Check both encoders for regressions before keeping it.

### Sixteen channels for the first convolution (hypothesis)

Tiger Lake uses zmm for SiLU but ymm for conv3x3s2. C is a multiple
of 16. Try the same eight columns at 16 channels, so a store covers
a whole cache line. It halves the broadcasts in the first convolution.
For the depthwise stages the loads double in width too. Try 4, 8 and
16 columns to see how much the overlap at the right edge costs. Also
try leaving the depthwise stages alone. On Alder Lake compare 4, 6
and 8 columns and try sharing an input column between two neighboring
outputs. Keep the nine taps in order including at the edges. Measure
the whole run since convolution is a small part of these models.

### The whole feed-forward, a run of frames at a time (hypothesis)

On the Pi the two feed-forward matrices and the gate in one job per
output tile were level (backend/neon-dp/CLIMB.md, 2026-12-08). The
other experiment proposed there suits these two CPUs. Each of the
14 threads on Alder Lake gets about 70 frames of a 28 s chunk in a
three-lane run, and about 90 on Tiger Lake's four threads. For 48
frames of nano each of the gate and up outputs is 432 KiB. Both fit
in a core's 1.25 MiB L2. The two products, activation, requantization
and down product for those frames could be one job and use the
activations before they cool. That costs another read of the weights
for each job, and a shorter int8 product. Measure both costs across
frame counts. Each sum and each 32-input scale stays as it is.

Also try keeping the gate and up output for only a slice of the
rows at a time, for the whole run of frames, in this case a few
hundred. A compact output per thread could let the SiLU run on the
whole slice and the quantize on one slice at a time. Compare with
the simpler split by frames. Check the bit-for-bit greedy output in
addition to the kernel checks.

### What didn't carry through to the recognizer

a60f0b2, i9-12900HK on Linux with GCC 15.2 and clang 21, and
i7-1185G7 on Windows with LLVM-MinGW clang 23.1.7. AC power,
one job per machine. The product trials use seven matrix shapes
on a single core. The recognizer times below are seconds from
`pktito-c bench` on test.wav with the default thread count,
unless the input or count is given. The two controls are the
same build without the change, before and after the trial.

- **AVX-VNNI.** Starting sums at the correction bought 0–1% on
  250 and 348 frames with GCC and under 0.5% with clang. Neither
  nano nor Parakeet v3 consistently improved. Packing the three
  columns together cost about 1%. Making larger copies and
  making the weight sums constant came within 1%. At eight
  frames the two-column loop cost 10.9% with GCC and 10.7% with
  clang. The shorter tile does spill registers with clang, but
  switching earlier to the long tile still lost, by 9.8% at
  eight frames and 3.2% at sixteen. GCC lost 17.4% and 8.3%.
- **AVX512-VNNI.** On the 1185G7 using just one panel at a time
  cost 7% at 64 frames and came within 1% at 250 and 348.
  Switching to the offset copy for 12 to 16 columns lost 13–31%.
  Kept the crossovers.
- **Jobs.** Tried 96, 384 and 768 KiB in place of the 192 KiB
  block, first item per worker without the counter, 32 to 512
  rows per job, one to three groups of frames, and two, four
  or six rounds. No consistent gain on the two machines.
  The short block needed a separate setting for the loop bound
  in the test. The scratch still has to fit the largest copy.
- **Convolution.** Median rate change over seven shapes, five
  runs per shape. With ymm, four and six columns gave −3.6% and
  −6.9% on GCC and +4.0% and +0.8% on clang. Reusing the input
  shared by two adjacent outputs gave +10.9% and −3.8%. With
  zmm on Tiger Lake, four, eight and sixteen columns all gave
  about +31%, though sixteen lost 13% on the last depthwise
  stage. At eight the whole nano bench took 0.743 s between
  0.760 and 0.764, winning three of three. But v3 took 1.031 s
  between 1.000 and 1.001, winning none of three. Left it out.
- **Cohere feed-forward.** Giving a worker 36 to 108 frames
  for the whole feed-forward took 0.716–0.797 s on nano on the
  12900HK, controls 0.662–0.674 s. On the 1185G7 it took
  0.793–0.876 s, controls 0.744–0.762 s. Joining just gate
  and up for 24 to 96 frames also lost. Taking 64 to 384 rows
  at a time, all the frames, got back to about even at best.
  The three versions gave the original transcript and times.
- **Lanes.** A fixed two lanes on either board and a two-slot
  decoder on the 1185G7 failed to beat the existing choices.
  On the 12900HK, reserving a single thread for the shortest
  chunk and leaving the tail to the queue both lost to giving
  it two. Capping prefill at the lane width also lost. Trying
  fewer lanes or an unequal split with more than four chunks
  per wave on 118, 143, 183 and 310 s prefixes was mixed.
  At 183 s the split by whole chunks took 1.981 s on nano
  between 1.789 and 1.852. Kept the queue there.

### The zmm panel's starting sums on Tiger Lake (hypothesis)

In q8z_starts the correction for the offset copy is minus 128
times the sum of each block's weights. It reads the whole panel
once for every column block, with a serial dot product per block.
For 3840 inputs the copy holds 48 frames. Try computing the
corrections in several independent chains for the usual blocks
of 32, and using an unsigned 128 in the dot itself to save the
shift. On the first column tile the weights are typically already
in cache from this pass. Check whether moving more than one panel
through it together helps. The one-thread test in 64-row slices
should show the cost best on the widest matrices. Also test
making the offset copy in 64-byte units, keeping the 32-byte tail.
Keep the accumulations and scaling of every product unchanged.

### The starting sums (rejected)

On the 1185G7, four rounds per shape with a control at the
start, middle and end of each round. At 64, 250 and 348 frames,
the best change in the median of seven rates for any of the
six trials was +0.4%. Splitting the eight groups across two
chains gave −0.1%, −0.9% and +0.4%. Doing four blocks together
cost 0.4%, 0.4% and 3.4%. Taking two panels together cost
about 0.5% throughout. Using 128 instead of a shift, unrolling
the blocks of 32 and copying with zmm lost up to 6.5%, 5.8%
and 3.0%. All six passed kcheck and q8check.

### Parakeet on four physical cores (hypothesis)

The two logical threads per core on Tiger Lake gave an early
win on Parakeet v3. But eight workers also allow test.wav to
use two encoder lanes instead of one (core/asr.h). Two lanes
of two instead of one lane of four were level on the Pi 5 in
the November 2 trials. Try that split on the 1185G7, and one
lane of eight, to separate the effects. Look at the actual CPU
time and at sustained throughput. Eight threads using much
more CPU for a short run's gain alone would be a poor default.
Also try six workers, which allow a three-thread share between
the two lanes. Use unchanged lane assignment and VAD rules.

### Streaming the decoder's short products on Intel (hypothesis)

The 2026-11-09 one-column trial read the weights 4 KiB ahead.
It won on 8208 rows, broke even at 2560 and lost on 32. In
Cohere the head has 16384 rows, each of 1024 inputs. Each
step reads some 75 or 134 MB even before it gets to the
attention caches. On the 1185G7 an independent stream on each
of the four physical cores read 34 GB/s together, against
59 GB/s with eight workers. Can four in the shorter products
get closer to the eight, without adding any workers? Measure
one, two, three and eight columns over matrices too big to stay
in cache, with the engine's own pool and row slices. Try reading
one, two and four KiB ahead inside a panel, one or more lines
per block, and compare prefetch to L1 and L2. Also try breaking
up the short zmm tile's dot product dependency chains. Keep
the same integer sums and scaling order. Check short, hot
matrices as well as a full run before keeping anything.

### Decoder batch on a chapter (hypothesis)

A wave of 16 slots won on the M5 Ultra's nano with ANE
(backend/neon-dp/CLIMB.md, 2026-12-09). The x86 CPUs have
different short tiles. On 310 s and 640 s of speech, try a
smaller wave on nano to reduce the number of short tiles in
each step. With 2B try 12 instead of eight to take a 23-chunk
chapter in two waves, and 16 as well. How much extra memory
does a shorter wall time take, where it is shorter?

### Cohere's CPU lanes on the 12900HK (kept)

The chunk lengths were an estimate. Cohere actually sends 28.6, 28.8 and 2.3 s through the encoder on
test.wav. With three lanes each taking one chunk on 14 threads,
5, 5 and 4 workers become 6, 6 and 2. Give each lane two, then
give each extra worker to the lane with most audio per worker,
up to the number its pool holds. The first chunk on each lane
is the one it was sized for. With more chunks than lanes use
the same equal division as before, and the queue for the rest.

Before, if several lanes ran, the encoder hadn't timed the two
widths and a batch of fewer than six slots couldn't time them
in the decoder either. Such a batch now starts on the fast
cores. After a larger batch has timed the two choices, keep its
choice between steps. Restore the encoder width for alignment.
An explicit thread count makes the two widths the same.

Separation on nano, GCC 15.2, one trial each on test.wav between
two controls. Changing the lane shares alone gave 0.650 s against
0.675, the decoder alone 0.659 against 0.680. With both, generation
took 142 ms against 164. A fresh build of the two together gave
the following six trials per row. Seconds from `pktito-c bench`,
the medians of the twelve controls and the six trials. The last
column counts trials that beat **both** immediate controls. Each
invocation takes the best of three. No change to any product.

| Compiler | Model | a60f0b2 |   Both | Generate before | Generate after | Wins |
| -------- | ----- | ------: | -----: | --------------: | -------------: | ---: |
| GCC 15.2 | nano  |   0.671 | 0.6455 |           0.163 |         0.1395 |  6/6 |
| clang 21 | nano  |   0.669 |  0.652 |           0.165 |          0.144 |  6/6 |
| GCC 15.2 | 2B    |  2.6225 |  2.505 |           0.310 |          0.285 |  5/6 |
| clang 21 | 2B    |   2.622 |  2.434 |           0.342 |         0.2855 |  6/6 |

Earlier tests with the two changes on another recording,
prefixes of the first chapter of Alice. GCC, one trial between
two controls at each length. Nano beat both at 34, 63, 75,
85, 102, 118 and 143 s, by 1 to 6% against the mean of the
two. At 183 and 310 s the difference was under 1% either way.
2B at 63, 85 and 102 s took 2.668, 3.683 and 4.082 s against
2.932, 3.747 and 4.275. No reason here to expect the gain on
every recording. A full wave already gets to race the decoder.

The two widths here are worker counts. The operating system
places the threads. Nano on the M4 Pro, also a hybrid, gave
the same JSON as a60f0b2 on 15 files in one process with the
default, three lanes with batch three, and one lane with batch
eight. The machine was in use. The tiny fixture also agreed
with one worker on 48 runs of four files at a time, varying the
pool, lane and batch sizes and the chunk limit.

### Giving Parakeet both threads of each core (1185G7)

Eight workers win on test.wav, but at substantial CPU cost.
With 4bd2854 and the same Windows compiler, six trials at
`-t 8` between controls at the default four. Wall seconds from
`bench` (best of five), CPU seconds over each whole invocation.
The speedup is the median of the mean of the neighboring times
divided by the trial's time.

| Model |   Four |  Eight | Speedup | CPU s, four | CPU s, eight | Beat both |
| ----- | -----: | -----: | ------: | ----------: | -----------: | --------: |
| v2    |  1.035 |  0.955 |  1.086× |       21.64 |        40.65 |       6/6 |
| v3    | 1.0605 | 0.9675 |  1.101× |       22.71 |        40.65 |       6/6 |

v3 on 118, 310 and 640 s of Alice, this time with a60f0b2,
from starting a fresh process to getting the JSON document,
one trial between controls at each length. Eight took 2.203,
5.984 and 12.125 s against 2.383, 6.407 and 13.039. CPU time
on the chapter went from 51.08 to 92.45 s. Same document in
each comparison. Left the physical-core default alone.

The second lane helps at eight. Disabling it gave 0.985 and
0.997 s between controls at 0.945 and 0.955 s on v2 and v3,
two trials each. At six, three lanes of two against a single
lane of six gave 0.984 vs 0.983 on v2 and 0.980 vs 1.012 on
v3. At four, two lanes of two instead of one lane of four
on 118, 310 and 640 s of Alice gave 2.375, 6.187 and 12.765 s
against 2.383, 6.329 and 13.094 on v3, one trial each.

Six more trials of two lanes of two on test.wav, each between
controls at one lane of four. v2 went from 0.9855 to 0.9740 s,
v3 from 1.0130 to 0.9895. Only three of six on each model beat
both controls. Another lane needs another encoder's workspace.
Kept one at four workers.

The Cohere changes passed check-c with GCC 15 and Clang 21
on the 12900HK, llvm-mingw on the 1185G7, and the native CPU
build on the M4 Pro. The latter also passed check-tsan with
the three unequal chunks on three lanes. It now gets to the
end of the speaker checks too, with --diarizer for the second
model instead of a second -m.

### Streaming the short products (rejected)

A pass over 72 MiB of packed weights, shaped as four layers
and the head of nano, through 37 calls to pk_gemm_on. Warm
activations, 32 inputs per scale, six workers on the 12900HK
and four on the 1185G7. Median of 19 passes after two
warmups. Six rounds with controls at the start, in the
middle and at the end. In the last column, the median ratio
to the middle of the three controls in the same round, for
prefetching all eight lines of a 512-byte block to L1 two
KiB ahead. The GB/s counts weight bytes divided by wall
time. It includes cache hits.

| Machine | Columns | Control ms | GB/s | Prefetch |
| ------- | ------: | ---------: | ---: | -------: |
| 12900HK |       1 |      1.634 | 46.2 |    −1.9% |
| 12900HK |       2 |      1.383 | 54.6 |    +2.0% |
| 12900HK |       3 |      1.446 | 52.2 |    +6.0% |
| 12900HK |       8 |      1.756 | 43.0 |   +15.9% |
| 1185G7  |       1 |      1.243 | 60.7 |    +2.9% |
| 1185G7  |       2 |      1.238 | 61.0 |    +3.3% |
| 1185G7  |       3 |      1.265 | 59.7 |    +4.9% |
| 1185G7  |       8 |      1.474 | 51.2 |    +1.0% |

Reading two lines one, two or four KiB ahead lost as much
as 10.7% on the 1185G7 at three columns. Sending two to L2
lost 7.8%. One line was close to level on the 1185G7 and
+1.1 to +7.0% here on the 12900HK. Splitting short zmm dots
into independent sums gave −0.2, +0.7 and −0.5% in the first
three widths, −5.0% at eight. Every version passed kcheck
and q8check and the checksums matched at all four widths.

Back in the engine at a60f0b2, three trials between pairs of
controls, all eight lines on the 1185G7. On test.wav nano
went from 0.767 to 0.775 s, 2B from 3.479 to 3.488. None beat
both controls. On 12 s of speech only one of three did on each
model. On the 12900HK all three did on nano, 0.683 to 0.649 s.
But generation took 163 ms either way. In six more trials only
two beat both controls, 0.676 to 0.669 s, paired speedup
1.006× (95% resampled range 0.988–1.021). On 183 s it went
from 1.832 to 1.860 s and 2B on test.wav went from 2.630 to
2.651 s. Kept the hardware prefetcher alone.

### Cohere on the 1185G7's eight logical processors

With the new schedule, six trials of `-t 8` between controls
at the default four. Nano took 0.746 s against 0.764 and
2B 3.312 against 3.345. Four of six trials on each beat
both controls. Median paired speedups 1.020× and 1.013×,
with 95% resampled ranges 0.987–1.034 and 0.993–1.020.
Process CPU seconds per invocation of `bench` went from
9.48 to 18.40 on nano and 40.89 to 79.14 on 2B. Kept four.

### Decoder batch on a chapter (results)

On CPU, at b2d6216, a new process for each transcription with
JSON output and retry on, caches warm. The first 310 s of
Alice gave 11 chunks, the whole 640.5 s gave 23. The chunk
count itself caps the batch, so a limit of 12 or 16 means
the same thing on the shorter recording. Each trial ran once
between controls at the default (16 on nano, eight on 2B).
The table gives the median of all controls on the recording,
then the individual trials. Times in seconds.

| Host    | Model | Audio | Default |     6 |       8 |     12 |      16 |
| ------- | ----- | ----: | ------: | ----: | ------: | -----: | ------: |
| 12900HK | nano  | 640.5 |   6.139 | 6.988 |   6.722 |  6.037 | default |
| 1185G7  | nano  | 640.5 |   8.235 | 8.468 |   8.344 |  8.219 | default |
| 12900HK | 2B    |   310 |  12.890 |       | default | 12.157 |         |
| 1185G7  | 2B    |   310 |  17.336 |       | default | 17.031 |         |
| 12900HK | 2B    | 640.5 |  25.884 |       | default | 24.636 |  24.370 |
| 1185G7  | 2B    | 640.5 |  35.110 |       | default | 35.000 |  35.015 |

On the shorter cut six and eight also lost on nano, 3.237 and
3.227 s against about 3.0 on the 12900HK, 4.047 and 4.062
against 3.9 on the 1185G7. Largest working set samples for
2B on the whole chapter, eight, twelve and sixteen in turn,
2,679, 2,728 and 2,802 MiB on Linux and 2,381, 2,467 and
2,552 MiB on Windows. Same JSON at every width.

Repeated the 2B CPU test on the 12900HK with the diagnostic fix
and checks off. On 310 s, all six runs with
`PKTITO_COHERE_BATCH=12` beat both their controls. Median wall
time fell from 12.936 to 12.116 s, paired speedup 1.065×
(95% resampled range 1.042–1.081). Process CPU time fell from
163.2 to 151.2 s. Same JSON, including all 1,408 token IDs.
This lets all eleven chunks fit in one wave. Worth trying
for offline 2B on this CPU. Keep eight by default given the
extra memory, possible wait for the first result and little
gain on the 1185G7.

## 2026-12-12 — finish the work without waiting for an idle worker

The smaller jobs on the M5 Ultra paid for workers that arrived after
all the items had been dealt. Tried counting finished items instead.
See `backend/neon-dp/CLIMB.md` for the protocol and the alternatives.
An x86 pause can cost much more than an Arm yield. For example,
`tests/spinbench` at `305788e` put the 20,000 empty polls at about
282 µs on the Vivobook and 6 µs on the Windows RTX Spark. Left the
count alone and checked the new pool on each family.

Pool alone against `305788e`, `pktito-c bench --cpu` on the minute
`tests/data/test.wav`. Linux gcc 15 on the i9-12900HK (14 physical
cores, avx2-vnni), Windows LLVM-MinGW clang 23.1.7 on the i7-1185G7
(four) and Vivobook (ten Zen 5 and 5c), both avx512-vnni. Six triples
per comparison, alternating which binary ran in the middle. Average
the outside two, take the ratio in each triple, report the median.
The millisecond columns are separate medians of the best of three
passes in each Cohere process and five in each Parakeet process.
All CPU documents still matched, including token and word times.

| Host     | Model |  Old ms |  New ms | Speedup | Wins over both controls |
| -------- | ----- | ------: | ------: | ------: | ----------------------: |
| 12900HK  | nano  |  642.50 |  647.25 |  0.993× |                       0 |
| 12900HK  | 2B    | 2496.75 | 2462.75 |  1.018× |                       3 |
| 12900HK  | v2    |  745.25 |  734.25 |  0.998× |                       1 |
| 1185G7   | nano  |  758.25 |  765.75 |  0.990× |                       1 |
| 1185G7   | 2B    | 3300.00 | 3306.50 |  0.997× |                       2 |
| 1185G7   | v2    | 1011.00 |  998.50 |  1.015× |                       3 |
| Vivobook | nano  |  455.25 |  455.75 |  1.002× |                       1 |
| Vivobook | 2B    | 1822.00 | 1800.00 |  0.998× |                       2 |
| Vivobook | v2    |  532.00 |  528.75 |  1.004× |                       2 |

No consistent gain here on this recording. Kept it for the larger
machines and the diarizer. `tests/poolcheck` changes the width between
jobs, repeats the same item count, lends and takes back the last
worker and frees each job immediately on return.

### The pool on an early exit

With `PKTITO_GPU=0`, `--gpu` correctly reported the device was off.
On the Vivobook the Windows process sometimes then ended with
0xc0000409 instead of exit status 1, also at `a60f0b2`. Repeated
the error on the two pools, with v2, nano and the tiny diarizer.
The control stopped at two failures or ten calls in each case.
All six default-thread controls reached two failures, 12 failures
in 28 calls. At one thread all 30 calls ended 1.

Freeing the just-created engine joins its workers before the error
ends the process. All 150 default-thread calls and all 30 at one
thread ended 1 and named the variable, on each of the Vivobook and
the 1185G7. The 1185G7 also passed all 90 controls. The three
frees covered only a refused GPU.

A second screen on the Vivobook included a missing WAV, a
missing encoder and `--npu` on a build without one. With the
new pool alone, 15 failures in 40 automatic calls and none in
24 one-thread calls. Stop each automatic case after two failures
or 12 calls. Joining workers when a device failed covered the
device cases, but still gave four failures in 13 missing-file
calls. Waiting for the workers to start before returning from
`pk_pool_new` also failed. No Vulkan driver is needed to see this.

Instead, during device and input setup, the CLI keeps track of
the engines it can safely free on a fatal error. They are idle
and the pointers are cleared before any inference. No extra
wait on the successful path. On the Vivobook all 512 automatic
calls (64 per model and error) and 24 one-thread calls now returned
status 1. On the 1185G7 all 192 automatic and 24 one-thread calls
did too. Both check-c scripts exercise failed opens including the
standalone Cohere benchmark and the embedder. The underlying
Windows failure was not identified.

### Diarization on the 1185G7

With the same pool comparison as on Arm, on the 1185G7 the
diarizer's first pass on conv2.wav went from 422 to 420.5 ms
(0.996× paired), the best of five from 398.25 to 399.25 ms
(1.003×). On ten copies of test.wav joined into a ten-minute
file the first and best were 4737.75 and 4696 ms (1.009×
first and 1.007× best). No clear gain. All 6,000 and 60,000
probability rows matched the old pool and the Arm hosts.

## 2026-12-12 — when do the other cores help a small Cohere batch?

The Intel change at `305788e` used the count of fast cores for
a small group of chunks after encoding on several lanes. The lanes
use all the workers between them. There is no measurement of which
width helps the decoder, and below six streams its large batch
comparison never starts. On a Ryzen AI 9 365 that default took the
decoder from ten workers down to four.

On the new pool (`0bd7039`), forced the two widths and timed each
number of active streams separately. A German 2B recording took
518 ms to decode on six workers and 630 ms on fourteen on the
i9-12900HK. On the Vivobook, 428 ms on four workers and 329 ms
on ten. Medians of six processes. On Windows these are the first
of three passes. The first trial on real work, one warm-up then
narrow, full, full, narrow, chose fourteen seven times in nine
on this Intel recording. A 5% win on the totals did not hold.

Looked at the first 128 steps of the Russian 2B comparison with
the same three streams still present. Median step times in ms
over six processes. The first step includes the cost of changing
width when the pool starts at the other width.

| Host     | Workers | First | Steps 21–40 |
| -------- | ------: | ----: | ----------: |
| 12900HK  |       6 |  4.53 |        3.45 |
| 12900HK  |      14 |  4.76 |        4.49 |
| Vivobook |       4 |  3.36 |        2.92 |
| Vivobook |      10 |  2.83 |        2.23 |

Use one warm-up step on the smaller group. Take the better of
its next two. Require **both** of the next two steps on all
workers to take less than 90% of that time, the same margin as
for the cross keys. Stop at the first miss. Keep the smaller
group on an invalid time or any change in stream count during
the comparison. Keep the result for this wave only. The one-stream
tail still makes its own choice. Restore the saved width from the
pool's actual count, since a wave can end just after choosing a
different count for the next step. The decoder already records
both elapsed time and tokens. No extra model work or clock calls.

Two sets of eight rotating blocks for each of six cases. Nano on
English and French, 2B on German and Russian, both on test.wav.
Count the full group at step ten. Compare with staying narrow in
the same block, median over blocks, geometric mean over cases.
The five-step rule above chose fourteen on the 12900HK in 0/48
and 0/48 trials, ten on the Vivobook in 37/48 and 39/48. The
Vivobook ran at 1.034× and 1.054× for the whole process, 1.242×
and 1.238× in the decoder, spending 8% and 7% more CPU time.
The 12900HK ran at 1.001× and 0.998× for the whole process.

Alternating widths with the two-win rule picked the full group
twice on Intel, 30 times on AMD. A warm-up also on the full group
picked it three times on Intel and 47 on AMD. In the second set
an eight-step trial, one warm-up and three measured steps on each
side, picked it once on Intel and 31 times on AMD. It missed all
16 AMD trials on test.wav. The third stream finishes after six
steps there. Kept five steps. The decision uses only these times,
the number of running streams and the two widths already available.

### Fresh processes and other recordings

Three builds. Stock a60f0b2, the pool alone (305788e with
core/pool.c from 0bd7039) and this change on 0bd7039.
Public FLEURS sets put together from 18 different utterances
kept out of the timing trials above. Spanish 41 s, Italian
92 s and German 113 s, two, four and four chunks. One command
at a time with --cpu --json, warm file cache, including start,
model load and exit. For the launch order see the N1X note in
backend/neon-dp/CLIMB.md on this date.

Six blocks for each model and file. Run the three builds once
each and again in reverse order. Use every permutation in the
first half once. Divide the two reference commands' sum by
this change's sum within each block, take the median over
blocks, then the geometric mean over the three files. Above
1× is faster. CPU is the change in process CPU seconds, all
threads together, against the same reference.

| CPU            | Model | vs stock |    CPU | vs pool alone |   CPU |
| -------------- | ----- | -------: | -----: | ------------: | ----: |
| i9-12900HK     | nano  |   1.039× | -14.2% |        0.999× | -1.1% |
| i9-12900HK     | 2B    |   1.031× |  -7.5% |        0.997× | -2.2% |
| Ryzen AI 9 365 | nano  |   0.967× |  -2.7% |        1.006× | +3.9% |
| Ryzen AI 9 365 | 2B    |   0.997× |  -0.7% |        1.014× | +3.0% |

On the Vivobook the new choice gives back only part of the
gain from ten workers. On the Spanish recording, nano has
42 multi-stream steps followed by 58 steps at one stream.
Always using ten rather than four for the multi-stream part
gave 1.280× on those steps and 1.018× on the whole command.
The trial widened in three of eight calls on that file. It
leaves single-stream steps to the existing policy.

The existing -t 10 on this machine also takes the encoder from
two lanes to one. In four mirrored blocks per file on the three
new files and test.wav the geometric mean against automatic
was 0.853× for nano and 1.000× for 2B. With -t 10 and
PKTITO_COHERE_LANES=2, 1.025× and 1.007× at 8.5% and 3.1%
more process CPU. No new settings. No change to a one-lane
encoder, a fixed worker count or GPU decoding.

On five hosts, including test.wav, all 1,440 mirrored commands
matched the corresponding outputs in the 1,560 document checks
from the first comparison. Compared tokens, text and times, omitting only
engine and run metadata. Additional short, large batch and
fixed count controls in the first set. Ran the default tiny
Cohere case also under ThreadSanitizer.

## 2026-12-12 — Windows CPU, first use of a mapped model

Several workers may first need the same pages of a new mapping
at the same time. See backend/neon-dp/CLIMB.md on this date for
the N1X controls. On the Ryzen AI 9 365 one early reader
experiment looked good on test.wav. The same policy lost
time on a shorter recording.

For the first full implementation compare six mirrored blocks
per file with 76335fa and stock a60f0b2. On the Spanish case,
27.9 and 10.7 s in two chunks, both teams have five workers.
The first team gave up one of its five slots to the reader
until it had finished its chunk. Against 76335fa this gave
0.960× on nano and 0.922× on 2B. On a full-width team the pool
already allows the last worker back on the next job when the
side call is done. Try that for a team with fewer workers.

Repeat the Spanish case and add four new two-chunk sequences
from 16 other public utterances (Polish, English, French and
German). Run all six orders of three builds followed by the
reverse of each order. Use the median paired ratio per file,
then the geometric mean of the five ratios. Count a win only
when both new calls beat both reference calls in a block.

| Model | Hold slot vs no read | Return vs no read | Return vs hold | Wins / losses vs hold |
| ----- | -------------------: | ----------------: | -------------: | --------------------: |
| nano  |               1.000× |            1.027× |         1.027× |                14 / 0 |
| 2B    |               0.924× |            0.980× |         1.055× |                25 / 0 |

A gain against holding the slot can still be a loss to no
reader. Returning it promptly used 12.4% and 6.7% less CPU time
than no reader, respectively. Forcing three lanes on this
machine was expensive too. Comparing the first implementation
to no read with the same forced width gave 0.917× and 0.895×
on test.wav. Automatic uses two lanes there. With two lanes,
1.105× and 1.067×. No change to automatic lane counts.

The next trial lends from the lane with the least audio per
remaining worker when all the chunks fit at once. For this
comparison both versions return the slot promptly. Keep
the first lane when the work queue can refill a lane.
Alongside the five two-chunk cases use the public minute,
the longer Italian and German recordings above and 18 separate
utterances in four new sequences (35 s Russian, 44 s Italian,
53 s Spanish and 71 s English). Use the same six orders.

Before changing which lane lends, repeat the full comparison
using the first lane and returning the worker promptly.
Times include launch and exit with a warm file cache. Six
mirrored blocks per test.wav case, both calls of each build
averaged within a block, then medians. Speed is the median of
the six ratios against 76335fa. Stock is a60f0b2.

| Windows CPU         | Stock ms | 76335fa ms | Reader ms |  Speed |
| ------------------- | -------: | ---------: | --------: | -----: |
| Ryzen AI 9 365 nano |    594.5 |      614.5 |     551.3 | 1.113× |
| Ryzen AI 9 365 2B   |   2144.0 |     2162.2 |    1996.6 | 1.086× |
| Ryzen AI 9 365 v2   |    678.1 |      677.2 |     605.3 | 1.108× |
| i7-1185G7 nano      |    952.1 |      954.0 |     913.5 | 1.033× |
| i7-1185G7 2B        |   3788.9 |     3736.6 |    3647.8 | 1.027× |
| i7-1185G7 v2        |   1226.4 |     1238.2 |    1284.1 | 0.978× |
| i7-1185G7 v3        |   1291.6 |     1316.9 |    1272.4 | 1.044× |

For v2 on the i7 kernel CPU time fell from 0.37 to 0.23 s
against 76335fa but user CPU time rose from 4.29 to 4.55 s.
On the three Spanish, Italian and German samples the reader
gave 1.014× and 1.031× on the i7, 1.043× and 1.024× on AMD
(nano and 2B respectively). On Spanish alone AMD 2B dropped
to 0.966×, six losses. That is the case for the next trial.

Across these machines and the Windows N1X, 2520 commands
including 304 benchmarks. All 2216 documents matched within
a device after removing run metadata, including 112 Vulkan
commands. Same inputs and chunk settings for each comparison.

## 2026-12-12 — which Cohere team can lend a worker?

On the Ryzen AI 9 365 with two encoder teams of five, the
41 s Spanish example above has 27.89 s and 10.70 s of speech.
Taking a worker from the first team gives the longest chunk
the fewest workers. When one chunk is ready per team, try
the team with the least audio per worker after lending one.
Leave at least two workers. With a queue the teams already
pick up chunks as they finish. Keep taking the first there.

Windows x64, normal CPU command, warm files, new process.
Compare 76335fa (no reader), 5815ace (first team) and the
choice above. Use all six orders followed by their reverses,
average the two runs of each build per block and take the
median of six ratios. Give each file equal weight by taking
the geometric mean. A win requires both new times to beat
both old ones. CPU time sums the work of all threads.

| 8 two-chunk files | First vs none | By load vs none | By load vs first | CPU time vs first | Wins / losses of 48 |
| ----------------- | ------------: | --------------: | ---------------: | ----------------: | ------------------: |
| Cohere nano       |        1.025× |          1.063× |           1.035× |             +2.1% |              31 / 0 |
| Cohere 2B         |        0.977× |          1.016× |           1.040× |             +1.0% |              32 / 0 |

On Spanish 2B the three medians were 1689, 1746 and 1682 ms.
The direct gain over lending from the first team was 1.042×.
With 26.29 and 16.88 s in new Italian speech the times were
1667, 1750 and 1623 ms. On the four new sequences together,
including one with three chunks, the direct gains were 1.030×
on each model. On the four files with more than two chunks
the gains were 0.997× and 0.988×. The policy on these longer
queues stayed the same.

### Does the shorter chunk just come second?

It did on all eight two-chunk files. Take 26 s of test.wav
from 30 s in and an opening 6, 12, 18 or 23 s, in both orders.
Put 26 s of silence between them so the VAD separates them.
Compare fixed first and fixed second with the load rule.
Same six mirrored orders. Each row covers four lengths.

| Model | Shorter chunk | Second vs first | By load vs heavier | By load vs lighter | Wins / losses vs heavier of 24 |
| ----- | ------------- | --------------: | -----------------: | -----------------: | -----------------------------: |
| nano  | first         |          0.971× |             1.038× |             1.010× |                         14 / 0 |
| nano  | second        |          1.026× |             1.022× |             0.994× |                         11 / 0 |
| 2B    | first         |          0.955× |             1.043× |             1.000× |                         16 / 0 |
| 2B    | second        |          1.050× |             1.043× |             0.995× |                         19 / 0 |

On 2B lending from the second team gave 0.955× when it
had the longer chunk and 1.050× when it had the shorter.
The estimated load picked the shorter in either order.

The same test on Windows N1X gave the same direction
(backend/neon-dp/CLIMB.md). Use the estimated load. Only
one lane may pass the owner's read state to its encoder.
Return its worker when the read ends, including on error.
The two Windows hosts ran 1728 commands on the 12 files
and 1152 in the order test. All documents including word
times agreed for each input and model after removing run
metadata. The order test compares each input with itself.

## 2026-12-12 — choose the Cohere encoder width once without the reader

On a Ryzen AI 9 365, Windows, the first 12 seconds of
test.wav with nano gave 1.393× at ten workers over four,
the encoder 1.472×. Explicit counts on 76335fa, four
mirrored blocks, best pass of the usual three. The first
automatic comparison of widths runs on real encoder layers.
On Windows a worker can be reading the rest of a mapped
model at the time. This can leave a short first call's
choice in effect long after the worker has returned.

Try the usual comparison once more, on the next unbatched
CPU encode, only if a reader actually started during an
automatic comparison. No extra layer, pass or worker.
Compare this with 09f951a, which decides once. Use six
mirrored blocks of four launches per clip, three starting
each way. Use the ratio of the two means per block, then
the median, then the geometric mean across the clips.

| Three passes | First 4, 12, 24 s or new clips | Best pass | Whole command | CPU time |
| ------------ | ------------------------------ | --------: | ------------: | -------: |
| nano         | test.wav                       |    1.025× |        0.985× |    +9.8% |
| nano         | new                            |    1.031× |        1.003× |    +6.9% |
| 2B           | test.wav                       |    1.086× |        1.024× |    +5.3% |
| 2B           | new                            |    1.098× |        1.031× |    +6.0% |

The new recordings are Spanish, French and Italian FLEURS
utterances of 5.76, 12.12 and 23.88 s. Out of 72 launches
per model, nano ended with all ten workers 49 then 71
times, 2B 47 then 71. On the N1X the same rule instead
favored the smaller team (backend/neon-dp/CLIMB.md).

### Different files on one engine

To see what the best pass hides, transcribe six different
recordings in one command. Rotate their order by one each
block. Compare stock, 09f951a and the second decision,
all six orders followed by the reverse. Use the language of
the group. On 3–10 s English LibriSpeech, the second choice
over one gave 1.071× on nano and 1.208× on 2B. CPU seconds
rose 37% and 27%. The 8–21 s Italian FLEURS group gave
0.998× and 0.986×. A longer first file may leave less to
correct.

Keep the last four files the same and exchange just the
first two. For English use the first 4 and 24 seconds of
test.wav. For Italian use the 8.34 and 21.06 s clips.
Rotate the last four within each group across eight
mirrored blocks per order and model. Wide counts commands
ending at ten workers out of sixteen, deciding once and
then twice. Speed is for the whole six-file command,
later for just the recognition of files three to six.

| Model | Start       |    Wide |  Speed |  Later | CPU time | Wins / losses of 8 |
| ----- | ----------- | ------: | -----: | -----: | -------: | -----------------: |
| nano  | 4 then 24 s |  1 → 16 | 1.095× | 1.135× |   +36.8% |              8 / 0 |
| nano  | 24 then 4 s | 15 → 16 | 1.004× | 0.993× |    +0.3% |              2 / 2 |
| nano  | 8 then 21 s | 13 → 16 | 1.013× | 1.051× |    +2.1% |              2 / 2 |
| nano  | 21 then 8 s | 16 → 16 | 0.988× | 0.994× |    +1.3% |              0 / 4 |
| 2B    | 4 then 24 s |  0 → 16 | 1.334× | 1.468× |   +29.0% |              8 / 0 |
| 2B    | 24 then 4 s | 16 → 16 | 1.002× | 1.014× |    -2.1% |              1 / 1 |
| 2B    | 8 then 21 s |  8 → 16 | 1.222× | 1.285× |   +12.9% |              2 / 0 |
| 2B    | 21 then 8 s | 16 → 16 | 0.981× | 0.984× |    +0.1% |              0 / 3 |

The second choice helped most after the shortest first
file. The 4 s start gave eight wins in eight blocks on
each model. The 24 s start gave little change. Starting
with the longer Italian clip cost 1–2%. Keep the second
comparison for the short starts. It spends more CPU time
where more workers help. There is no clip duration test.
Keep explicit thread counts, accelerator inference and
multi-lane encoding out of this decision.

## 2026-12-12 — which work a warm pass leaves out

A review on the Ryzen AI 9 365 found 0.99×, 0.99× and
0.98× on the 60 s file. Its measurement was the best pass
of `pktito-c bench --cpu`. An earlier comparison here
included the start and first use of the transcriber. Test
both on the reviewer's pair of binaries, and check the next
files in one command separately. Stock is `a60f0b2`, new
here is `96ce834`. Neither includes the live stream change.

Vivobook on AC and Balanced, test.wav, ten physical cores,
avx512-vnni. Six mirrored blocks per comparison. One launch
of each executable each way round in a block, alternating
which goes first. Medians of the within-block means. Speed
is the median of the paired time ratios. CPU seconds are
user plus kernel for the whole fresh command. Loaded is
the best of three (Cohere) or five (v2) in a separate
benchmark. Warm file cache for both. The reviewer's pair
was clang 23.1.4. The last column repeats the fresh command
with the earlier 23.1.7 pair.

| Model |    Fresh ms |  Speed |         CPU s |   Loaded ms |  Speed | Fresh 23.1.7 |
| ----- | ----------: | -----: | ------------: | ----------: | -----: | -----------: |
| 2B    | 2166 → 2016 | 1.075× | 17.97 → 16.48 | 1655 → 1648 | 1.001× |       1.097× |
| nano  |   650 → 551 | 1.168× |   5.20 → 3.84 |   393 → 399 | 0.989× |       1.186× |
| v2    |   698 → 618 | 1.127× |   5.69 → 5.03 |   461 → 453 | 1.020× |       1.134× |

Every fresh comparison won six of six blocks on both pairs.
360 processes across the comparisons. With the same file
three times in one `--cpu --json -v` command, the 2B first
transcription took 1895 → 1714 ms on the reviewer's pair.
The two following files averaged 1639 → 1643 ms, 1.000×
by paired medians. Same document including word times on
each file per model after removing engine and run.

The mapped read runs once. The three chunks still run on
two teams of five. With more chunks than teams the lending
rule above uses the first team in both cases. And on this
chip the six smaller cores can help. On the reviewer's
loaded 2B comparison the encoder took 1382 → 1380 ms,
generation 204 → 213 ms. Little changed there. Keep first
use and later calls separate when reporting this board.

### A wave that loses a stream early

The live stream trial is described in `backend/neon-dp/CLIMB.md`
under the same date. Compared with `96ce834`, eight mirrored
blocks of fresh `--cpu --json -v` commands on the 53.55 s
test.wav construction with `--max-chunk 10`. Live streams
alone on this Ryzen gave 1.027× on 2B (7/8, CPU -3.6%)
and 0.970× on nano (1/8, CPU +2.2%). The smaller group
does not always win. Recheck with other chunk lengths and
the same teams with six streams throughout.

Twelve more blocks, same comparison, on the Ryzen.
With nano, 0.969× at 53.55 s (4/12), 0.977× at 142.55 s
(2/12). In both, six fell to five. Five copies of 14 s
with `--max-chunk 15` actually gave seven streams. Six
remained long enough for the existing comparison. 1.000×.
Keeping six busy throughout the comparison gave 0.994×,
the unchanged three-chunk minute 0.978×. On 2B the short
construction gave 0.999×. On the Surface 8 with four
cores the multi-lane choice is out. Eight blocks of the
53.55 s comparison gave 0.993× for nano and 1.000× for 2B.

Allow for a few percent lost on the Ryzen when five streams
could make good use of all ten workers. Making an exception
for five would lose the large wins on the GB10 and Studio.
Keep the existing comparison on the actual work. The next
entry checks the changes together.

## 2026-12-12 — live streams and polling again after a wake

See `backend/neon-dp/CLIMB.md` for why a worker that
missed its job might still help with the next one.
Check the two changes together against `96ce834`. Same
whole-command method as above. Each row covers the public
53.55 s case that loses a stream after one step, the 161 s
case with six streams and the 60 s `tests/data/test.wav`.
Speed above one favours the candidate. Six mirrored blocks
on the 12900HK, eight on each Windows machine.

| CPU            | 53 s nano | 53 s 2B | 161 s nano | 161 s 2B | 60 s nano | 60 s 2B | 60 s v2 |
| -------------- | --------: | ------: | ---------: | -------: | --------: | ------: | ------: |
| 12900HK        |    1.000× |  1.006× |     1.022× |   0.997× |    0.997× |  0.999× |  1.003× |
| Surface 8      |    1.011× |  1.009× |     0.982× |   0.989× |    1.000× |  1.004× |  1.010× |
| Ryzen AI 9 365 |    0.968× |  1.013× |     0.981× |   1.001× |    1.008× |  0.999× |  0.998× |

On the 12900HK the smaller group spent 8.5% and 4.7% less
process CPU time on the 53.55 s cases at about the same
elapsed time. On the Surface 8 the largest CPU increase
was 1.7% (161 s nano). On the Ryzen, 4.4% on the minute
with nano. In the Ryzen repeat of twelve blocks the minute
gave 1.001× at the same CPU cost. 53.55 s nano gave 0.990×,
CPU -0.9%, and 142.55 s nano gave 0.980× (3 wins in 12),
CPU +0.8%. Allow for a small loss there. 53.55 s 2B gave
1.006× in the repeat, CPU -0.7%. Kept the same rule on
both families.

Ryzen, another six blocks against stock `a60f0b2`, clang
23.1.7 on both builds, the 60 s file three times in one
process. Ratios for the first transcription, the mean of
the next two, and the best loaded time in a separate
`bench --cpu` command. Six wins in six on every first file.

| Model | First file | Files two and three | Best loaded |
| ----- | ---------: | ------------------: | ----------: |
| 2B    |     1.090× |              1.005× |      1.002× |
| nano  |     1.200× |              1.002× |      0.987× |
| v2    |     1.111× |              1.000× |      1.000× |

Forced Vulkan on the minute against `96ce834`, six mirrored
blocks, same driver per machine. 12900HK (Iris Xe, Linux)
gave 1.007× nano, 1.002× 2B, 1.001× v2. Surface 8 (Iris Xe,
Windows) 1.001×, 0.995× and 1.000×. Each document matched
the earlier branch on the same device including word times.
The `check-c` comparisons to CPU are separate. With forced
GPU both Intel machines passed 127 Vulkan cases on both
builds. The Vivobook passed 136 on the Radeon 880M. The
default there still declines the GPU.

## 2026-12-14 — threads under a cgroup's CPU quota

pk_os_cores counted the physical cores in the process's mask. A cgroup v2
cpu.max quota limits CPU time, not the mask, so a container given 23 CPUs'
time on a 96-core machine got 96 threads, which spent each period's quota
in about a quarter of it and then all waited out the rest.

A vast.ai container on an H100 80GB and two Xeon Platinum 8568Y+ (96 cores
in its mask, `cpu.max` 2304000 100000: 23.04 CPUs), Ubuntu 24.04, gcc 13.3,
cbfa9bf, `amx-int8`. AliceBench (the twelve chapters, 10,731.4 s), best of
three rounds:

| Path          | Threads | nano          | 2B           | Ultra        |
| ------------- | ------: | ------------- | ------------ | ------------ |
| the CPU       |      96 |               |              | 42.26 (254x) |
| the CPU       |      23 | 25.13 (427x)  | 72.24 (149x) | 25.65 (418x) |
| the GPU, CUDA |      96 | 11.04 (972x)  | 17.80 (603x) | 12.81 (838x) |
| the GPU, CUDA |      23 | 8.88 (1,208x) | 14.18 (757x) | 12.07 (889x) |

The CPU's rounds were within 6.4% of their best, the GPU's within 22%
(other tenants on the host). Its cpu.stat had counted 2,851 throttled
periods by the end. Ultra's CPU transcript was the same bytes at 96 and 23
threads, and the fourteen machines' (`45c5e167c819`; nano `af661622ee69`,
2B `cc349e4ccb85`); CUDA's were the RTX 5090's, nano included
(`c2210bf8d4b0`, `7f0ed297a0b9`, `93f5ee2255cf`).

Change: core/os.c's quota_cpus reads cpu.max on the process's cgroup and
each above it (the path from /proc/self/cgroup's `0::` line; `/` inside a
container's own namespace, where /sys/fs/cgroup is its own), takes the
least, and rounds it to the nearest CPU, at least 1. pk_os_cores,
pk_os_fast_cores and pk_os_cores_but_slowest give no more than that, and
pk_os_on_fast_cores's probe runs on no more cores than a transcription
would have. cgroup v1's cpu.cfs_quota_us is not read.

The rounding, on the i9-12900HK (Ubuntu 26.04, Linux 7.0, gcc 15.2,
`avx2-vnni`): its six P-cores (`taskset -c 0-11`), Ultra's CPU on
wonderland_ch_12 (772.3 s) under `systemd-run --user --scope -p
CPUQuota=`, two rounds each, in seconds:

| Quota (CPUs) | 3 threads    | 4 threads    | nearest |
| -----------: | ------------ | ------------ | ------- |
|          3.2 | 17.55, 17.65 | 17.96, 17.95 | 3       |
|          3.5 | 17.63, 17.64 | 16.45, 16.43 | 4       |
|          3.8 | 17.51, 17.57 | 15.14, 15.15 | 4       |

The nearest was the faster each time. The next CPU up loses 2.3% at 3.2;
the last whole one loses 7% at 3.5 and 16% at 3.8.

Main (de51540) against the change, the same chapter on every core, three
rounds:

| Quota | main                         | the change                   |
| ----- | ---------------------------- | ---------------------------- |
| 4.0   | 36.77, 37.20, 37.74 (14 thr) | 14.53, 14.52, 14.50 (4 thr)  |
| none  | 10.75, 10.33, 10.60 (14 thr) | 10.30, 10.39, 10.65 (14 thr) |

In Docker 29 on the 9950X (WSL, `archlinux:latest`), `piquito-c info`'s
count: no limit 16; `--cpus 4` 4; `--cpus 2.5` 3; `--cpus 0.5` 1; `--cpus
23.04` 16 (the cores are fewer); `--cpuset-cpus 0-7 --cpus 8` 4 (eight
CPUs are four cores).

pktito-server (ac45d79) takes its default `-t` from this count and a
worker for each 4 of it. Built against main's libpktito.a and the
change's on the 12900HK, its `/health` under `CPUQuota=`: at 4 CPUs main
had 3 workers (5, 5 and 4 threads), the change 1 of 4; at 2.5 CPUs 1 of
3; at 0.5, 1 of 1; with no quota 3 of 5, 5 and 4, as before.

check-c passed on the 12900HK, and the server's cargo test (33 tests)
against the change's libpktito.a, with `pktito-c` linked to piquito-c,
the name its tests still run.

## 2026-12-14 — pktito is now Piquito (a note)

The project is Piquito from 1.0, and the library libpiquito: its header is
core/piquito.h, its archive libpiquito.a, its converter
tools/piquito-tools, and every environment variable's prefix `PIQUITO_`
(PKTITO_KERNELS is PIQUITO_KERNELS). The records above keep the names they
were written under.

## 2026-12-16 — Cohere on the CPU: chunks join the batch as slots free

core/cohere.c's CPU path now admits each chunk to a slot when one frees,
instead of in waves of B. The hypothesis and result, for every board, are
in backend/neon-dp/CLIMB.md under this date. On the 12900HK (storage1, gcc
15.2, four lanes), `piquito-c bench --cpu`, main (ddca376) against the
change, means of eight alternating runs in seconds: nano on ch01 6.072 and
6.071; 2B on ch01 25.331 and 25.447; nano on test.wav 0.648 and 0.656; 2B
on test.wav 2.481 and 2.448. Before the final admission rule, an earlier
version that took four chunks at a time onto the four lanes took 6.391 s
for nano on ch01 against main's 6.171. `make check-c` passed.

## 2026-12-20 — GigaAM's swishes and gates as kernels (hypothesis)

core/gigaam.c runs GigaAM's two learned swishes (`swish_l`, `swish_r`: u =
a x + b, then u sigmoid(u) + c x + d) and its sigmoid gates (the value
gate in q k v, the attention output's, the convolution module's) in core/,
a float at a time through core/vmath.h's `pk_sigmoidf`. core/ is built
for the family's baseline, x86-64 without `-mfma`, so `FP_FAST_FMAF` is
not defined there and each of the eight `pk_fmaf` in a sigmoid (two in
the reduction, six in the polynomial) is `pk_fmaf_soft`, 2.55 ns in a
chain on this board against the instruction's 0.79 (core/vmath.h).
Parakeet and Cohere run theirs in the kernels (`pk_k_silu`, `pk_k_glu`),
which are built with `-mavx2 -mfma`.

Measured on the 12900HK (gcc 15.2, avx2-vnni, 14 threads), release/1.1.0
(1942ccd), `piquito-c bench --cpu` on test.wav (60 s), best of 5, three
runs each:

| build                                                       | GigaAM            | Ultra (control) |
| ----------------------------------------------------------- | ----------------- | --------------- |
| as it is                                                    | 26.2, 25.8, 26.1x | 74.7, 76.5x     |
| core/gigaam.o alone built `-mavx2 -mfma`                    | 37.9, 38.6, 38.7x | 74.8, 77.7x     |
| the same, the explicit `acc = pk_fmaf` loops forced to soft | 37.8, 38.0, 37.9x |                 |
| all of core/ built `-mavx2 -mfma`                           | 38.7, 37.5, 38.7x | 76.2, 79.4x     |

Every `--json` transcript is the first build's, byte for byte (GigaAM and
Ultra on test.wav; Cohere nano and the 2B too, which all of core/ with
FMA leaves at 90-94x and 23-25x, within the spread). So about a third of
GigaAM's CPU time on this board is the soft FMA, and 96% of that is in
the sigmoids, not in the convolution and mel loops that call `pk_fmaf`
themselves. Those builds cannot ship: the binary has to run on an x86-64
without FMA.

Hypothesis: two kernels, GigaAM's affine swish in place and a gate (out =
a sigmoid(g)), on the family's `v_sigmoid` and `z_sigmoid`, bring core's
share to the instruction's at 8 lanes (16 in the AVX-512 builds), so at
least the 38.5x above, and more on the AVX-512 builds, where GigaAM runs
at 0.23 of Ultra's speed on a Surface Pro 8 against 0.345 here
(docs/GIGAAM.md). ref's definitions are the scalar ones, so the
transcripts keep their bytes. The convolution and mel loops stay in core
(2% of the gain above).

## 2026-12-20 — GigaAM's swishes and gates as kernels (result: kept)

`pk_k_swish` and `pk_k_gate` (backend/kernels.h) in ymm, and in zmm on the
AVX-512 builds, on `v_sigmoid` and `z_sigmoid`; core/gigaam.c calls them
for SwishL and SwishR, the value gate, the attention output's and the
convolution module's (now frame by frame over a block of channels, each
channel's sum and taps in the order they had). `piquito-c bench --cpu`,
best of 5, three runs alternating with feat/gigaam 6827c95:

| Board                                           | test.wav before   | after             | Alice chapter 1 before | after             |
| ----------------------------------------------- | ----------------- | ----------------- | ---------------------- | ----------------- |
| Surface Pro 8, i7-1185G7, avx512-vnni, gcc 16.2 | 12.3, 12.3, 11.6x | 29.8, 27.6, 27.7x | 12.2, 12.0, 11.7x      | 28.6, 27.6, 27.7x |
| 12900HK, avx2-vnni, gcc 15.2                    | 26.0, 26.2, 25.2x | 43.6, 43.7, 43.9x | 25.6x                  | 42.0x             |

Past the hypothesis's 38.5x on the 12900HK: the instruction and then the
lanes. Ultra, the control, runs none of it: 51.6, 51.7x and 52.2, 51.5x on
the Surface, 75.5, 78.9x and 80.6, 80.2x here. GigaAM's `--cpu --json` on
28 recordings (test.wav, chapter 1, two each of thirteen of its languages)
is the build before's byte for byte on both, and the M4 Pro's, the Pi 5's
and the GB10's. tests/kcheck: every case ref's bits on avx2, avx2-vnni and
avx512-vnni; `make check-c` passed on the 12900HK and the Surface. Each
board has one compiler; the Arm boards' second is in backend/neon/CLIMB.md
under this date. KEPT.

## 2026-12-22 — Haas-ja-v1.5 KDA prediction step (`pk_k_kda_step`) in AVX2 / AVX-512 (hypothesis)

Haas-ja-v1.5 (`haas-tdt`) runs two Kimi Delta Attention (KDA) recurrent layers
per emitted token (`H = 5, kh = 64, vh = 64, W = 4`): `960` channels of
ShortConv + SiLU (`960` sigmoids), `10` L2 norms of width `64`, five `64 x 64`
decay + delta-rule state updates (`81,920` FMAs + `20,480` muls per layer), and
five `64`-wide gated RMSNorms (`320` sigmoids). On x86-64, `backend/ref` is
compiled without `-mfma`, so falling back to `ref`'s `k_kda_step` pays
`pk_fmaf_soft` on all `85,760` FMAs plus scalar `pk_sigmoidf` (`1,280`
sigmoids × 8 soft FMAs = `10,240` more soft FMAs) per layer per token!

**Hypothesis:** Implement `k_kda_step` in `backend/avx2/kernels.c` using
hardware FMA + 8-wide `__m256` (`avx2`, `avx2-vnni`) and 16-wide `__m512`
(`#ifdef __AVX512F__` on `avx512-vnni`, `amx-int8`):

- Shift and accumulate `conv_state` with hardware `pk_fmaf` (`-mfma` active in
  `backend/avx2/`), then vectorize the `960` SiLUs via `k_silu(qkv, C)`
  (`z_silu` / `v_silu`).
- Run `q`, `k`, and `oh` 16-lane unfused squared norms in two `__m256`
  accumulators (`lanes_sum`), matching `(q * rq) * q_scale` and
  `((oh * ro) * o_norm) * sigmoid(gate)` rounding lane-for-lane.
- Precompute `dec[0..kh-1]` once per head, then keep the state-matrix
  accumulators register-resident:
  - On AVX-512 (`vh == 64`): 4 `__m512` hold all 64 columns of `ks`, `delta`,
    and `oh` in one pass per `i` (only 11 of 32 ZMMs live, zero stack traffic
    for `ks`/`delta`); general `vh % 32 == 0` runs 32-column (2-ZMM) strips.
  - On AVX2: 32-column (`4 x __m256`) strips keep `ks[0..31]`, `delta[0..31]`,
    and `oh[0..31]` in 11 of 16 YMM registers with zero spills and zero stack
    loads.

**Predict:**

- `tests/kcheck` passes 100% bit-for-bit on `avx2` and `avx2-vnni` (i9-12900HK
  under GCC and Clang) and on `avx512-vnni` where available.
- `k_kda_step` microbenchmark speeds up by **8x–15x** over `backend/ref` on
  x86-64 (eliminating ~192,000 `pk_fmaf_soft` calls per emitted token plus
  8-wide SIMD across the `64 x 64` state recurrence), measurably accelerating
  both CPU and Vulkan-encoded Haas transcription on the i9-12900HK.

## 2026-12-22 — Haas-ja-v1.5 KDA prediction step (`pk_k_kda_step`) in AVX2 / AVX-512 (result: kept)

Implemented in `backend/avx2/kernels.c` with both the 32-column (`4 x __m256`)
AVX2 path and the 64-column (`4 x __m512`, `#ifdef __AVX512F__`) AVX-512 path.

**Measured on Core i9-12900HK (`storage1`, Ubuntu, GCC 15.2, 14 threads):**

- **`tests/kcheck tests/data/tiny-haas.pkf`:** `3,502` cases on `avx2-vnni` and
  `3,502` cases on `avx2` (`amx-int8` and `avx512-vnni` skipped cleanly by
  CPUID), **every one `ref`'s bits**.
- **`k_kda_step` microbenchmark (`H=5, kh=64, vh=64, W=4`, 1 P-core):**
  - `backend/ref` (baseline x86-64, `pk_fmaf_soft`): **`114.855 us/step`**
  - `avx2` / `avx2-vnni` (hardware `-mfma` + `4 x __m256` strips + `v_silu`):
    **`9.377 us/step` (12.25x speedup!)** — dead center in the predicted
    `8x–15x` band. (For a 312-token minute of Japanese speech, `624` KDA layer
    steps drop from `71.7 ms` of single-thread scalar soft-FMA down to
    `5.85 ms`.)
- **End-to-end `piquito-c bench --cpu` on `ja_bench60.wav` (60.0 s, 312 tokens):**
  - `avx2-vnni` (14 threads): **`0.754 s` (`79.6x` real time)**
  - `avx2` (`PIQUITO_KERNELS=avx2`, 14 threads): **`1.373 s` (`43.7x` real time)**
  - Iris Xe Vulkan (`auto` GPU encoder + overlapped `avx2-vnni` CPU KDA
    decoder): **`0.537 s` (`111.8x` real time, `1.40x` CPU)**
- **Cross-architecture bit-exactness:** `--cpu --json` on `ja_bench60.wav` gives
  SHA-256 `ac1cdfe4ddb269ac` (verbatim, 279 words) and `23c0a6ca12b5914b`
  (`--max-chunk 10 --clean`, 256 words), byte-for-byte identical to M4 Pro,
  DGX Spark GB10, and Raspberry Pi 5. **KEPT.**
