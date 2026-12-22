# tools/qnn: the climb

Dated records of what was measured, on which machine, for the encoder on
Qualcomm's Hexagon NPU (npu/qnn.c's graph, built with QNN=1): append-only.
A later section may supersede an earlier one, but the earlier one stays,
rejected hypotheses included.

The entries dated before 2026-11-08 were measured on pktito's ane fork. Its
history was squashed into the commit that brought this file to main, so the
commits they name are the fork's and are not in this repository. The
fork kept the graph's builder in core/qnn.c, as they name it; it is
npu/qnn.c here.

# 2026-11-02 - the first graph

## The machine and the tools

|            |                                                                                                                                                                                                                                         |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| machine    | Galaxy S24 Ultra (SM-S928U1): Snapdragon 8 Gen 3 for Galaxy (SM8650), Hexagon V75; Android 16, One UI build S928U1UES6DZI2; plugged in, 29.6 to 43.8 °C over the runs                                                                   |
| QNN        | Qualcomm AI Runtime 2.51.0.260929 (QNN API 2.40.0): libQnnHtp.so, libQnnHtpV75Stub.so and libQnnHtpPrepare.so from adb's /data/local/tmp, libQnnHtpV75Skel.so (the unsigned PD's) by ADSP_LIBRARY_PATH; the graph compiled on the phone |
| toolchain  | NDK r30's clang 21.0.0, API 29                                                                                                                                                                                                          |
| model      | parakeet-tdt-0.6b-v2.pkf                                                                                                                                                                                                                |
| whole runs | `pktito-c --qnn -v` a chapter a process, the compiled graph from PKTITO_QNN_CACHE; AliceBench v1's WAVs                                                                                                                                 |

## Can it run there at all

`qnn-platform-validator --backend dsp --testBackend` from adb's shell:
the DSP backend supported, Hexagon Architecture V75, its unit test passed.
libcdsprpc.so, which the stub reaches the NPU through, is in the vendor's
/vendor/etc/public.libraries.txt: an app's code may load it. That an app,
rather than adb's shell, gets the unsigned PD is not yet tried.

## What the matrices cost

Before any of the encoder was written: a scratch program (not kept) built
24 layers' worth of FullyConnected ops, 25 M random weights a layer
(Parakeet's 24 M, less GLU, plus 1 M), on 384 frames, a 30.72 s chunk's;
best and mean of 10 after one untimed, the HTP's clocks voted up (DCVS
off, the bus and core at their highest corners):

| activations, weights              | best ms | mean ms | compiled in |
| --------------------------------- | ------- | ------- | ----------- |
| float32 given, fp16 math; fp16    | 41.2    | 46.2    | 11.6 s      |
| fp16; int8, a scale an output row | 45.8    | 50.5    | 32.4 s      |
| uint16 (static scales); int8      | 21.5    | 25.3    | 4.7 s       |

One layer in fp16: 1.85 ms, 5.4 T multiply-adds a second. The int8
weights with fp16 activations cost 11% more than fp16 weights, at half
their size; the fully quantized form is twice as fast but needs every
activation's range fixed beforehand, calibrated, and is not tried here.
Kept: int8 weights against fp16 activations, which are the .pkf's own
matrices and tools/ane/encoder.py's numerics on the Neural Engine.

## The graph's first numbers, and two faults

The check (PKTITO_QNN_CHECK=1, core/encoder.c) runs the CPU's encoder
beside the NPU's on each chunk of tests/data/test.wav (60 s, three chunks
of 383, 375 and 40 encoder frames) and compares each frame:

| graph                                                | cosine to the CPU's, mean | worst   | transcript                              |
| ---------------------------------------------------- | ------------------------- | ------- | --------------------------------------- |
| the frames past the end zeroed after the subsampling | -                         | -       | empty                                   |
| not zeroed; the matrices in the file's panel order   | 0.018 to 0.028            | -0.071  | none of it                              |
| the matrices unpacked a row at a time                | 0.99970 to 0.99988        | 0.99084 | the CPU's but for a comma and a capital |

- A frame of zeros has no variance: its layer norm, its epsilon 1e-5 /
  64 = 1.6e-7 for the stream carried at 1/8 (below fp16's smallest normal),
  is 0 / 0, and every query's attention took the NaN in. The padding is
  now left as the subsampling makes it, as tools/ane/encoder.py leaves it.
- A .pkf's int8 matrix is in panels of 16 rows, four inputs of each row
  together (core/pkf.h, PK_Q8), the shape SDOT multiplies; QNN's weights
  are a row at a time. Unpacked when the graph is made.

## Whole runs

AliceBench chapter 1 (640.5 s, 23 chunks), `pktito-c bench`, best of 5:

| encoder                 | s      | x real time | tokens |
| ----------------------- | ------ | ----------- | ------ |
| CPU, neon-dp, 8 threads | 21.695 | 29.5        | 3945   |
| NPU                     | 4.961  | 129.1       | 3903   |

Compiling the graph on the phone took 135 s in a run of its own and 267 s
in the one that also wrote the cache, 736 MB for the English model; a run
from the cache read it back and transcribed test.wav in 2 s.

All twelve chapters (2:58:51), a process each, `-v`'s times (with the
VAD), the NPU's first, then the CPU's (the phone 41.4 °C at its start and
43.8 at its end, so the CPU's ran warmer):

| encoder | s     | x real time |
| ------- | ----- | ----------- |
| CPU     | 529.0 | 20.3        |
| NPU     | 91.6  | 117.2       |

Against the CPU's transcripts through the same pktito-c (AliceBench's
references are pktito-cli's, which spaces a quote after a full stop where
pktito-c does not, so pktito-c's own CPU transcripts are 46 words from
them by this measure): 17 words of 27114 changed, added or removed, 0.063%,
case and punctuation aside; chapter 11 identical. The words: "were" and
"was", "tale" and "tail", "Dormouse" and "door mouse", "griffin" and
"griffon", "Put, put" and "Put Pot", and the LibriVox notices of chapters 6
and 12, where the NPU's "Librivox dot org" is nearer the recording than
the CPU's "librac". The rest is commas and capitals.

# 2026-11-02 - where a chunk's time goes

## The profile

PKTITO_QNN_PROFILE=1 (core/qnn.c) prints QNN's detailed profile, each
op's cycles, the ops named for their block and type. tests/data/test.wav's
three chunks, the same graph and so the same work, took 198.9 to 199.7 ms
on the accelerator, 1241 to 1251 M of the profile's cycles (6.3 a ns, its
own unit), which the 1336 ops QNN compiled the graph to sum to. The second
chunk's, by what the ops do:

| ops                                                           | M cycles | share | ms   |
| ------------------------------------------------------------- | -------- | ----- | ---- |
| the position term: u0 and u1, the turn's products and sum, bd | 601.1    | 48.0% | 95.7 |
| every matrix (FullyConnected)                                 | 224.7    | 18.0% | 35.8 |
| the feed-forwards' SiLU, the sigmoid folded into its multiply | 118.3    | 9.5%  | 18.8 |
| the convolution module's GLU, mask, depthwise and SiLU        | 87.1     | 7.0%  | 13.9 |
| the attention's adds: bias_u, bias_v, ac + bd, the keys' bias | 68.6     | 5.5%  | 10.9 |
| the layer norms, five a layer                                 | 48.4     | 3.9%  | 7.7  |
| the subsampling but its matrices                              | 36.5     | 2.9%  | 5.8  |
| softmax                                                       | 25.6     | 2.0%  | 4.1  |
| transposes and reshapes                                       | 21.2     | 1.7%  | 3.4  |
| ac and pv                                                     | 17.0     | 1.4%  | 2.7  |

A layer is 49.0 M cycles (7.8 ms), its position term 24.5 M of it: u0 and
u1 5.3 and 4.7 M, their products with the turn's tables 6.7 and 7.0 M,
qr's sum 0.4 M and bd 0.4 M. Those four take in or give out [8][384][1024]
tensors, 6.3 MB each in fp16; bd, a product of 1.2 G multiply-adds, costs
less than either turn's product of 0.4 G.

The HTP's own linting level (QNN_HTP_PROFILE_LEVEL_LINTING), which adds
each op's waits, crashed the NPU's process on this graph in both runs
tried ("SSR detected"). QNN recovered, and pktito transcribed those chunks
on the CPU, silently. The option is not kept.

## Hypothesis: NeMo's form of the position term

The turn (2026-11-02's first graph, from tools/ane/encoder.py) is there
because the Neural Engine has no cheap way to shift each row of a matrix
by a different amount. The HTP has slices and reshapes, so NeMo's own form
fits: P = W_pos pe(r) for the 2T - 1 relative positions r, a constant of
each layer made with the graph (in double, rounded once, 1/sqrt(dk) folded
in and its mean over r taken out, which the softmax doesn't see); bd_full =
(q + v) P^T, a head at a time, [8][384][767]; then rel_shift: a column of
zeros in front, viewed as [8][768][384], the first row dropped, viewed as
[8][384][767], the first 384 columns kept, which is bd. That is 0.3 G
multiply-adds a layer where the turn has 2.0 G, and no [8][384][1024]
tensor. If the shift's three moves of 2.4 M elements cost what the heads'
transposes do (0.49 M cycles for 0.4 M elements), the position term goes
from 24.5 M cycles a layer to about 10 M, the chunk from 199 ms to about
140; if they cost what the bias adds do (1 cycle an element), to about 8
M and 135 ms. The numbers should stay as near the CPU's (PKTITO_QNN_CHECK):
P is rounded to fp16 once, where the turn rounds u0, u1, their products and
qr, and bd is a sum of 128 products where it was 1024.

## The shift, two ways: rejected

| position term                    | accelerator ms a chunk | M cycles | compiled in | cache MB | mean cosine to the CPU's, a chunk |
| -------------------------------- | ---------------------- | -------- | ----------- | -------- | --------------------------------- |
| the turn (the first graph)       | 199.1                  | 1250     | 248 s       | 736      | 0.99970 to 0.99988                |
| rel_shift by reshapes and slices | 264.3                  | 1003     | 85 s        | 649      | 0.99968 to 0.99988                |
| rel_shift by GatherElements      | 232.8                  | 905      | 105 s       | 654      | 0.61 to 0.73                      |

(The compile is QNN's finalize alone, from the profile.) The reshapes' two
views cross the innermost axis, which the HTP does as a move of its own,
5.9 M cycles each for 2.4 M elements, 28% of the chunk's cycles. The time
rose though the cycles fell: the profile's cycles are summed over the
HTP's threads (6.3 a ns in the first graph, 3.8 here), and those moves, by
the time they took, ran on few of them. The transcript of test.wav was the
turn's. GatherElements, with one index tensor for the 24 layers, was
quicker than the reshapes, but its output was not what the indices asked
for: the cosine says the scores were wrong, and the transcript changed in
places. Without the four [8][384][1024] tensors a layer the graph compiles
in a third of the time, which a way of keeping the turn may also find.

## Hypothesis: the turn a head at a time

In the first graph the turn's sum over three [8][384][1024] tensors cost
0.4 M cycles and bd, reading one, 0.4 M, while the two multiplies, which
broadcast a [384][1024] table over the eight heads, cost 6.7 and 7.0 M, and
u0 and u1, batched products against [8][128][1024] constants, 5.3 and 4.7
M. So it is the broadcast and the batched constant, not the tensors' size,
that cost. A head at a time: its 128 columns of q + v sliced out of the
[384][1024] tensor (no transpose), one FullyConnected against [W0; W1],
[2048][128] (u0 and u1 together), one multiply by [cos | sin], [384][2048],
nothing broadcast, one FullyConnected against [pe | pe], [384][2048], which
is the sum and bd together; the eight heads' [384][384] then concatenated.
Each head's tensors are 1.5 MB, which the HTP's 8 MB of VTCM can hold. If
the products run as fast as the graph's other FullyConnected ops (the
matrices' 35.8 ms for 230 G multiply-adds a chunk: 0.16 ms a G) and the
multiplies as fast as the sum did, the position term goes from about 95 ms
a chunk to some 15 to 20 (3.2 G multiply-adds a layer, as the sum is now
twice as long: 12 ms; the multiplies about 3) and the chunk to about 120
ms; and the numbers stay the turn's, as the arithmetic is.

## The turn a head at a time: kept

| graph                                | accelerator ms a chunk | test.wav | chapter 1, bench, best of 5 | AliceBench, a process a chapter | compiled in | cache MB |
| ------------------------------------ | ---------------------- | -------- | --------------------------- | ------------------------------- | ----------- | -------- |
| the heads together (the first graph) | 199.1                  | 90.8x    | 4.961 s, 129.1x             | 91.6 s, 117.2x                  | 248 s       | 736      |
| a head at a time                     | 125.6                  | 135.6x   | 3.113 s, 205.8x             | 64.6 s, 166.2x                  | 86 s        | 718      |

(The compile is QNN's finalize, from the profile; a whole run of test.wav
that compiled the graph and wrote the cache took 94 s with the phone at
34.8 °C and 114 s at 38.9 °C, and a run from the cache 1.2 s. Two compiles
wrote the same bytes.) The position term is 5.3 M cycles a layer, from
24.5: QNN folded its slices, multiplies, reshapes and concatenation into
its 384 FullyConnected ops, which have every cycle of it. A layer is 29.9
M cycles, from 49.0, and a chunk 778 M, at 6.2 a ns again. The check's
cosines are the turn's (0.99970 to 0.99988 a chunk, the worst frame
0.99116), and test.wav's transcript is. Of AliceBench's 27118 words, 2
changed against the first graph ("I daresay" for "I dare say", chapter
2), seven chapters identical and the other four in capitals and commas;
against the CPU's transcripts, 19 words of 27114, 0.070% (the first
graph: 17, 0.063%). The phone went from 35.9 to 39.1 °C over the run.
Chapter 1's NPU encoder is 7.0 times the CPU's (21.695 s, 29.5x).

A chunk now, by the profile's cycles: the matrices 29%, the position
term's products 17%, the feed-forwards' SiLU 15%, the convolution module
11%, the attention's adds 8%, the layer norms 6%, the subsampling 5% and
softmax 3.5%.

## Hypothesis: two adds folded, and the convolution's SiLU on [T][D]

A layer of the graph above is 29.9 M cycles. Two of its adds are the
attention's biases, q + u and q + v on [384][1024], 0.45 and 0.44 M; the
Q product can take u as its own bias, and each head's turn product then
W (v - u) as its, made with the graph, which leaves neither add. The
convolution module's SiLU takes the depthwise convolution's output as it
comes, [1][384][1][1024], and costs 2.0 M, where the feed-forwards' takes
2.4 M for four times the elements on [384][4096]: a width of 1, which the
HTP's tiles pad. The SiLU after the view back to [384][1024], which the
view before the convolution says costs 0.24 M, should be about 0.6 M. If
so a layer is about 27.9 M cycles, and a chunk about 118 ms from 125.6.
Neither changes the arithmetic but for where v - u is rounded.

## The adds folded, the SiLU moved: rejected

| graph, from the turn a head at a time                         | accelerator ms a chunk | M cycles a layer |
| ------------------------------------------------------------- | ---------------------- | ---------------- |
| as kept                                                       | 125.6 to 126.7         | 29.9             |
| u into Q's product, v - u into the turn's; the SiLU on [T][D] | 138.7 to 140.2         | 32.3             |
| u into Q's product, v - u into the turn's                     | 125.1 to 127.9         | 29.1             |

The SiLU after the view back to [384][1024] cost 4.9 M cycles, a sigmoid
QNN no longer folded into the multiply, against 2.0 M on the
convolution's [1][384][1][1024]: the HTP's sigmoid costs what the tensor
it is given makes it, which the shapes alone don't say. The folded biases
took both adds away, 0.9 M, but q + u's transpose then stood alone, 0.39
M where it had been folded into the add, and the 0.8 M of cycles a layer
left did not show in the time.

## What a SiLU costs, alone and after a product

A scratch program (not kept) timed chains of SiLUs (x times sigmoid x,
as the graph writes it) on one tensor of 384 x 4096, the accelerator's
time from QNN's basic profile, best of 10:

| shape             | us a SiLU, the high-precision sigmoid | without |
| ----------------- | ------------------------------------- | ------- |
| [384][4096]       | 259.5                                 | 258.6   |
| [1][1][384][4096] | 259.2                                 | 259.6   |
| [1][384][1][4096] | 303.3                                 | 303.4   |
| [1][16][24][4096] | 244.6                                 | 244.7   |
| [1][8][48][4096]  | 253.5                                 | 253.6   |

and four FullyConnected 4096 to 4096 on int8 weights, each with or without
a SiLU after it: 1447 us a product alone, 1455 with its SiLU (1464 without
the high-precision sigmoid). The shape is worth 6% at most but for a width
of 1 (17% worse); the high-precision option changed neither the time nor
the output's bits; and a SiLU after a product costs next to nothing, as
the HTP's vector units do it while its matrix unit does the next product.
The profile's cycles count that SiLU all the same, so its 15% of a chunk's
cycles are not 15% of the time. A 1x1 Conv2d on the same int8 weights,
which QNN's documentation says can fold an activation into itself, does
not compile with fp16 activations ("no properties registered for
q::QNN_Conv2d_w_scale").

# 2026-11-02 - the same graph on a Galaxy S25 Ultra

|         |                                                                                                                  |
| ------- | ---------------------------------------------------------------------------------------------------------------- |
| machine | Galaxy S25 Ultra: Snapdragon 8 Elite for Galaxy (SM8750), Hexagon V79; plugged in, 30.5 to 36.2 °C over the runs |
| QNN     | as the S24's, with libQnnHtpV79Stub.so and libQnnHtpV79Skel.so                                                   |
| code    | d2b78b3's pktito-c, the binary of the S24's numbers in "The turn a head at a time: kept"                         |

|                                              | S24 Ultra, V75               | S25 Ultra, V79               |
| -------------------------------------------- | ---------------------------- | ---------------------------- |
| HVX threads the graph used, by the profile   | 4                            | 6                            |
| the compile, QNN's finalize                  | 85.8 s                       | 59.2 s                       |
| accelerator ms a chunk                       | 125.6 to 126.7               | 131.1 to 131.6               |
| M cycles in a chunk's ops                    | 778                          | 959                          |
| of them FullyConnected                       | 356                          | 450                          |
| ElementWiseMultiply                          | 197                          | 288                          |
| ElementWiseAdd                               | 66                           | 62                           |
| LayerNorm                                    | 48                           | 43                           |
| test.wav's chunks, mean cosine to the CPU's  | 0.999863, 0.999702, 0.999886 | 0.999864, 0.999699, 0.999877 |
| chapter 1, `pktito-c bench --qnn`, best of 5 | 3.113 s, 205.8x              | 3.113 s, 205.7x              |
| chapter 1, `pktito-c bench`, the CPU's       | 21.695 s, 29.5x              | 16.573 s, 38.6x              |
| AliceBench, a process a chapter              | 64.6 s, 166.2x               | 60.8 s, 176.6x               |
| words not the CPU's, of 27114                | 19, 0.070%                   | 17, 0.063%                   |

The two NPUs' transcripts differ in 2 words of 27119 (0.007%), four
chapters identical. V79 ran the graph 4% slower a chunk with two HVX
threads more, at 7.3 of the profile's cycles a ns to V75's 6.2: as the
cycles are summed over the HTP's threads, more of them in about the same
time is threads running that do not finish the work sooner. The products'
cycles rose 27% and the element-wise multiplies' 46%, the adds', the
norms' and the softmaxes' not at all; that the one waits on the matrix
unit and the other on memory is a reading of the counters, not anything
Qualcomm documents. The S25's whole runs are the quicker for its CPU,
which does the rest of a transcription.

# 2026-11-02 - the graph compiled on a PC

|         |                                                                                                                                                                                                     |
| ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| machine | Ryzen 9 9950X (WSL2, Ubuntu 26.04): QAIRT 2.51.0.260929's x86_64-linux-clang libQnnHtp.so and libHtpPrepare.so, with LLVM's libc++ 22 and libunwind 18; the graph run on the Galaxy S24 Ultra above |
| code    | qnn's working tree on 96b16a3: PKTITO_QNN_TARGET, PKTITO_QNN_LOG's description of the chip (core/qnn.c)                                                                                             |

The S24's QNN describes its chip (PKTITO_QNN_LOG) as one device of one
core, SoC model 57 (SM8650), V75, 8 MB of VTCM, DLBC and no signed PD:
PKTITO_QNN_TARGET=57,75,8,1,0, which the PC's QNN is given as a platform
description and as the HTP device's SOC and ARCH options, the two that
Qualcomm's qnn-context-binary-generator sets. Given the description
alone, the PC's QNN compiled the graph for itself ("RouterX86 graph
prepare"), its activations fp32, which a FullyConnected on int8 weights
does not take there ("no properties registered for
q::QNN_FullyConnected_w_scale").

| the graph               | compiled on | in             | bytes     | accelerator ms a chunk, the S24 | AliceBench, the S24 | words not the S24's own graph's |
| ----------------------- | ----------- | -------------- | --------- | ------------------------------- | ------------------- | ------------------------------- |
| the S24's own (d2b78b3) | the S24     | 85.8 s         | 718086584 | 125.6 to 126.7                  | 64.6 s, 166.2x      |                                 |
| the PC's                | the 9950X   | 49.2 s, 4.5 GB | 717939128 | 125.3 to 126.1                  | 60.7 s, 176.9x      | 0 of 27119                      |

(The compile is QNN's finalize, from the profile.) Both caches have the
same key, the same QNN build (v2.51.0.260929181845), and the S24 read the
PC's as its own, compiling nothing; two compiles on the PC wrote the same
bytes. The two graphs are not the same bytes, 147456 fewer in the PC's,
and test.wav's check differs in the fourth digit (mean cosines 0.999864,
0.999699, 0.999877 against the S24's own 0.999863, 0.999702, 0.999886):
the S25's own graph's, to the last digit. Against the CPU's transcripts,
19 words of 27114 (0.070%), as the S24's own graph. The whole run's
difference in time, with the chunk's the same, was not looked into. Run
on the PC itself, its QNN emulating the NPU, the graph took 366 s for
test.wav's 60 s; pk_qnn_encode now leaves a graph made for another chip
to the CPU.
That emulated run's transcript of test.wav was, byte for byte, the S24's
NPU's from the same graph: the PC can say what a graph for a chip
nobody here has will write, at a sixth of real time, though not how fast
the chip writes it.

# 2026-11-03 - the PC's graph on the S25

|         |                                                                                                                                                                             |
| ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| machine | the 9950X above for the compile; the Galaxy S25 Ultra above (SM8750, V79) for the run, on its charger, with libQnnHtp.so, the V79 stub and skel, and no libQnnHtpPrepare.so |
| code    | qnn 4e48aee (core/qnn.c as ff1baff); the phone's pktito-c built with the NDK r30's clang                                                                                    |

The S25's QNN describes its chip as PKTITO_QNN_TARGET=69,79,8,1,0: SoC
model 69 (SM8750), V79, 8 MB of VTCM, DLBC and no signed PD. Without the
prepare library its QNN builds no graph ("HTP Prepare backend loading
failed", graphCreate's error 1009), so the graph it ran was the PC's or
none.

| the graph               | compiled on | in             | bytes     | accelerator ms a chunk, the S25 | chapter 1, bench, best of 5 | AliceBench, the S25 | words not the S25's own graph's |
| ----------------------- | ----------- | -------------- | --------- | ------------------------------- | --------------------------- | ------------------- | ------------------------------- |
| the S25's own (d2b78b3) | the S25     | 59.2 s         | 715526584 | 131.1 to 131.6                  | 3.113 s, 205.7x             | 60.8 s, 176.6x      |                                 |
| the PC's                | the 9950X   | 46.2 s, 4.5 GB | 715403704 | 130.7 to 132.9                  | 3.173 s, 201.8x             | 62.1 s, 172.7x      | 0 of 27119                      |

(The PC's 46.2 s is the whole process's wall time; the V75 graph's
above was 52.2 s of it, 49.2 s QNN's finalize.) The S25 read the PC's
cache as its own, the file's time and size the same after the run, and
test.wav's check against the CPU's encoder gave the S25's own graph's
numbers to every digit it prints: mean cosines 0.999863, 0.999702,
0.999886, worst 0.989012, 0.992689, 0.999466, max |diff| 0.04297,
0.06538, 0.009942. The twelve chapters' transcripts are the S25's own
graph's byte for byte; against the S24's NPU they differ in 2 words of
27119, as the S25's own do, and against the CPU's in 17 of 27114
(0.063%).

The whole run took 1.4 s longer with the chunk's time the same: chapters
1 to 3 and 5 to 7 within 0.04 s of the S25's own graph's run, the others
0.09 to 0.46 s slower. Run again, the PC's graph took 6.22 and 6.49 s
for chapter 4 (7.00 s in the run, 6.54 s with the S25's own graph) and
7.32 and 7.61 s for chapter 10 (7.49 and 7.26 s): the phone's spread
from one run to the next is as wide as the difference.

A correction to the two sections above. The S25 section's row of
test.wav's mean cosines has the phones swapped: by the runs' logs the
S24's own graph gives 0.999864, 0.999699, 0.999877 and the S25's
0.999863, 0.999702, 0.999886. The PC's graph for the S24 gave the S24's
own graph's numbers to every printed digit (worst 0.992759, 0.991163,
0.999035, max |diff| 0.03516, 0.05894, 0.01287), not the S25's, as the
PC section says. On both phones the PC's graph computes what the
phone's own does.

# 2026-11-03 - the PC's graph on a Snapdragon X Elite

|         |                                                                                                                                                                                                                          |
| ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| machine | a Dell XPS Googlebook: X1E80100 (Snapdragon X Elite, Hexagon V73, 12 Oryon cores), Android 17, on its charger; QNN 2.51's libQnnHtp.so, V73 stub and skel, and its prepare library for the Googlebook's own compile only |
| code    | as the S25's above                                                                                                                                                                                                       |

Its QNN describes the chip as PKTITO_QNN_TARGET=60,73,8,1,1: SoC model
60 (SC8380XP, the X1E80100's), V73, 8 MB of VTCM, DLBC, and the signed
PD the phones lack. The vendor partition carries QNN 2.44
(/vendor/lib64/libQnnHtp.so, libQnnHtpPrepare.so, the V73 stub and
skel), and only libcdsprpc.so of them is in its public.libraries.txt.
With no 2.51 prepare library in LD_LIBRARY_PATH, 2.51's backend finds
the vendor's and refuses it ("Prepare lib id mismatch: expected
(v2.51.0.260929181845), detected (v2.44.0.260225143659)", graphCreate's
error 1008), so the PC's graph ran with nothing here able to compile
another.

| the graph                     | compiled on    | in             | bytes     | accelerator ms a chunk | chapter 1, bench, best of 5 | AliceBench     | words not the Googlebook's own graph's |
| ----------------------------- | -------------- | -------------- | --------- | ---------------------- | --------------------------- | -------------- | -------------------------------------- |
| the Googlebook's own          | the Googlebook | 61.6 s         | 716468664 | 182.0 to 183.5         | 4.389 s, 145.9x             | 79.2 s, 135.4x |                                        |
| the PC's                      | the 9950X      | 48.2 s, 4.5 GB | 716317112 | 181.4 to 182.5         | 4.314 s, 148.5x             | 77.7 s, 138.2x | 0 of 27118                             |
| the CPU's encoder, 12 threads |                |                |           |                        | 4.985 s, 128.5x             |                |                                        |

(The Googlebook's compile is QNN's finalize, from the profile; the PC's
is the process's wall time. The accelerator's ms are from four runs of
test.wav that alternated the two graphs from their caches; the run that
compiled the Googlebook's own took 188.1 to 188.4 in that process.) The
PC's cache was the same file, time and size, after its run, and
test.wav's check gave the Googlebook's own graph's numbers to every
printed digit: mean cosines 0.999865, 0.999685, 0.999885, worst
0.993358, 0.990308, 0.999265, max |diff| 0.03369, 0.05955, 0.01116.
Both graphs use 4 HVX threads. The twelve chapters' transcripts are the
Googlebook's own graph's byte for byte; against the S24's NPU 2 words of
27119 differ, against the S25's 4, and against the CPU's 17 of 27114
(0.063%).

Chapter 1 on this NPU is 1.16 times this CPU's 12 threads, where it is
7.0 times on the S24 and 5.3 times on the S25 (16.573 s, 38.6x, above):
a V73's chunk is 182 ms to the V75's 126, and the X Elite's CPU is the
fastest of the three by 3.3 times.

# 2026-11-03 - the slim model file with the PC's graph

|         |                                                                                                                                                                                                                                                                                                                                  |
| ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| machine | the Googlebook above, with QNN 2.51's libQnnHtp.so, V73 stub and skel and no prepare library; the 9950X for the compiles                                                                                                                                                                                                         |
| code    | qnn's working tree on 118b50d: a build with QNN=1 takes the slim file (pktito-tools slim), its encoder the graph in the cache alone; the cache's key the model's checkpoint and conversion (source_sha256, converter) and not its file's SHA-256, the QNN that compiled a graph kept beside the key and not in it (pktito-qnn 6) |

The slim v2 file is 12,115,524 bytes to the full file's 624,480,196, its
source_sha256 and converter the full file's, so the graph the PC compiles
from the full file is the slim file's too: 716,317,176 bytes for the
Googlebook, the 64 more than the section above's the QNN's build.

| model file     | the graph                      | test.wav, mean cosines to the CPU's   | accelerator ms a chunk | chapter 1, bench, best of 5 | AliceBench     | words not the full file's with the same graph |
| -------------- | ------------------------------ | ------------------------------------- | ---------------------- | --------------------------- | -------------- | --------------------------------------------- |
| full, 624.5 MB | the PC's, pktito-qnn 5 (above) | 0.999865, 0.999685, 0.999885          | 181.4 to 182.5         | 4.314 s, 148.5x             | 77.7 s, 138.2x |                                               |
| full, 624.5 MB | the PC's, pktito-qnn 6         | 0.999865, 0.999685, 0.999885          | 181.7 to 182.3         |                             |                |                                               |
| slim, 12.1 MB  | the PC's, pktito-qnn 6         | none: no CPU encoder to check against | 181.8 to 182.1         | 4.337 s, 147.7x             | 77.6 s, 138.3x | 0 of 27118                                    |

The twelve chapters' transcripts from the slim file are the full file's
byte for byte, and test.wav's too; the graph's file had the same time and
size after the runs. Where the slim file can't run, pktito-c says so and
writes nothing:

- with no graph's file: "the model leaves its encoder out: give its
  compiled graph's file";
- with the S25's V79 graph, QNN refuses it ("Request feature arch with
  value 79 unsupported; Failed to register context to device and backend;
  Failed to create context from binary"), as QNN_CONTEXT_ERROR_CREATE_FROM_BINARY
  (5005), not the BINARY_CONFIGURATION QnnContext.h names for a binary not
  configured for the device; pktito-c names the file and both QNNs' builds;
- with --max-chunk 60, a chunk past the graph's 3072 frames has no encoder
  (pk_asr_run -1): "the encoder could not run: parakeet-tdt-0.6b-v2 leaves
  its own out, and the accelerator's failed or takes no chunk this long".

On the PC, the x86 QNN took the V79 graph for a device described as the
Googlebook's V73 without complaint: only the chip refuses another's graph.

# 2026-11-03 - pktito-qnn-graph 1, the graphs the app downloads

|         |                                                                                                                                                                                                                                                                                          |
| ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| machine | the 9950X for the compiles (QNN 2.51.0.260929's x86_64 prepare library); the Googlebook (X1E80100, V73), the Galaxy S25 Ultra (SM8750, V79) and the S24 Ultra (SM8650, V75), each through pktito dev 0.9.5 targeting Android 17 (API 37), from a server on the 9950X through adb reverse |
| code    | qnn on c0a17e8: the graph's file "pktito-qnn-graph 1", its 616-byte header the chip it was compiled for and the pktito (made) and QNN (built) that made it; then 4249d28, a graph of another Hexagon's refused before QNN and one of another SoC of the same Hexagon given to QNN        |

The six, each compiled from the full file in a process of its own
(make clean first, so that made names c0a17e8):

| model | chip (PKTITO_QNN_TARGET) | bytes       | SHA-256                                                          | compile, wall | peak RSS (GNU time) |
| ----- | ------------------------ | ----------- | ---------------------------------------------------------------- | ------------- | ------------------- |
| v2    | SM8650, 57,75,8,1,0      | 717,939,304 | f12c6b55f288c515f11f9e63fa06c230424f23b7b39b39f474a38b2ab91b16f3 | 53.38 s       | 4.34 GiB            |
| v2    | SM8750, 69,79,8,1,0      | 715,403,880 | b2293ca9d91cade115af956dadf3fcc495e24db5b17c6aab60a002d841eadad6 | 43.17 s       | 4.24 GiB            |
| v2    | X1E80100, 60,73,8,1,1    | 716,317,288 | 48ccb9089cce638ed0555dfbf1dbcff805e17a0a657fb270d05d795ed8de5bd4 | 47.54 s       | 4.27 GiB            |
| v3    | SM8650, 57,75,8,1,0      | 717,939,304 | 589170fab8e81f64334d4b3fc7ea3dfcaf8fbd1758b07e43d628b9468d298429 | 54.14 s       | 4.35 GiB            |
| v3    | SM8750, 69,79,8,1,0      | 715,403,880 | 725c8414d6bbeeca26e2fbb5ac161cc076df3dc707f12878236d6b5eabdc9556 | 44.47 s       | 4.28 GiB            |
| v3    | X1E80100, 60,73,8,1,1    | 716,317,288 | 02a6cd893573211484344d9f4ca2adc9e7728012ce92cbd47d8fb0e59ce3ae61 | 48.71 s       | 4.30 GiB            |

QNN's binary in each, against pktito-qnn 6's of the same model and chip
from the same QNN: the SM8650's and the X1E80100's are byte for byte the
same; the SM8750's are not, v2's in 7,786,869 bytes, all in its first
11 MB or so, v3's in 1,449, in its first 1.3 MB. The V79's compile is not
the same from one run to the next where the V75's and V73's are.

Through the app, pktito dev 0.9.5 with its own download of the NPU's
edition (the slim file and the graph), chapter 1 of Alice in Wonderland:

| graph        | phone            | graph loaded | chapter 1           |
| ------------ | ---------------- | ------------ | ------------------- |
| v2, SM8650   | Galaxy S24 Ultra | 0.84 s       | 112 segments, 3.5 s |
| v2, SM8750   | Galaxy S25 Ultra | 0.91 s       | 112 segments, 3.6 s |
| v2, X1E80100 | Googlebook       | 0.92 s       | 112 segments, 4.6 s |
| v3, SM8650   | Galaxy S24 Ultra | 0.65 s       | 117 segments, 3.5 s |
| v3, SM8750   | Galaxy S25 Ultra | 0.94 s       | 117 segments, 3.5 s |
| v3, X1E80100 | Googlebook       | 0.91 s       | 117 segments, 4.6 s |

v2's 2194 words are the same on the three NPUs and one from the CPU's
(152.62 s: "Why" for "Why,"); the S24's (from its pktito-qnn 6 graph,
the same binary) and the S25's are the same to the hundredth of a
second, and the Googlebook's has one end time 0.08 s from them (436.66 s
for 436.74). v3's 2199 words are the same on the S24 and the
Googlebook, two times 0.08 s apart. The SM8750's compile, not the same
twice, gave the S24's V75 transcript.

On the PC, 4249d28's check: QNN 2.51's x86 HTP backend opened the
SM8650's graph under PKTITO_QNN_TARGET 12,75,8,1,0 as under its own
57,75,8,1,0, the slim v2 file with it (pktito-c quits "--qnn: ..." where
the graph doesn't open, and didn't); no chunk then ran, a graph for
another chip being the cache's alone on a PC ("the encoder could not
run: parakeet-tdt-0.6b-v2 leaves its own out"). Under 57,75,8,1,0 the
SM8750's graph is refused before QNN: "parakeet-tdt-0.6b-v2-sm8750.qnn
is the graph of the NPU 69,79,8,1,0, and this one is 57,75,8,1,0". A
graph of another SoC of the same Hexagon is untried on a phone, each
Hexagon here being one SoC's.

# 2026-11-03 - the VTCM and the DLBC a graph asks for

## Hypothesis: the whole VTCM, and DLBC

compile() sets two of the HTP's graph options, the compiler's
optimization (3) and the sigmoid's high precision, and leaves the rest
at QNN's defaults. qnn-context-binary-utility on pktito-qnn-graph 1's
three v2 graphs (QNN's binary, after the 616-byte header) says what that
came to: each graph was given 4 MB of VTCM (vtcmSize 4, the HTP
backend's default for a graph that names none) where each of the three
chips has 8 (PKTITO_QNN_TARGET's third number); DLBC off (htpDlbc 0),
which each of the three has (the fourth); and a spill-fill buffer of
100.5 MB for the SM8650, 102.3 for the SM8750 and 99.8 for the X1E80100,
the DDR the graph moves tensors out to and back from where its VTCM
can't hold them.

About half of the S24's 125.6 ms a chunk is the matrices: the layers'
231 G multiply-adds and the position term's 77 G would take 61 ms at
the rate of the FullyConnected chain above (2026-11-02, 45.8 ms for
230 G). The other 65 ms are the vector ops and the moves, which the
profile's cycles, summed over the HTP's threads, can't place in time. A
feed-forward's hidden tensor, [384][4096], is 3.1 MB in fp16, and the
stream 0.8 MB: in 4 MB the hidden tensor and the tiles of the weights
that make it or take it can't be held together, and what the VTCM can't
hold goes out to DDR and comes back.

So, with QNN_HTP_GRAPH_CONFIG_OPTION_VTCM_SIZE at
QNN_HTP_GRAPH_CONFIG_OPTION_MAX (the SoC's whole VTCM, the SoC named by
QNN_HTP_DEVICE_CONFIG_OPTION_SOC, which the PC's compile does already),
the spill-fill buffer and the bytes the graph spills and fills should
fall, and the chunk with them: if a third of those 65 ms is the moves
and twice the VTCM halves them, by some 11 ms, to about 115. The compile
reports the bytes itself, on the PC, before a phone runs the graph: QNN's
profile of the finalize gives each HTP's input fill, intermediate fill
and intermediate spill, and a simulated time.

DLBC is two options, both for a graph compiled ahead of time, as ours
are: QNN_HTP_GRAPH_OPTIMIZATION_TYPE_ENABLE_DLBC_WEIGHTS, the weights
compressed in DDR and read so, and ENABLE_DLBC, which the HTP backend's
guide calls the inputs' and QnnHtpGraph.h calls reserved. The matrices
read 600 M int8 weights a chunk, 4.8 GB/s at 126 ms, where the chain
above read them at 28 GB/s (21.5 ms with 16-bit activations): they are
not waiting on their weights, and DLBC for the weights should buy little
time. If the binary keeps them compressed, the graph's file shrinks, and
it is the download. DLBC on the spills and fills should buy what the
moves cost less what the VTCM already saved.

The ops are the same in each graph, so the numbers should be the graph's
before, but for where a new tiling changes the order of a sum
(test.wav's cosines to the CPU's, and AliceBench's words against the
graph before, say). Each graph is measured on the S24: the accelerator's
ms a chunk, chapter 1's bench (best of 5), and the size of its file.

## The whole VTCM, and DLBC: rejected

The S24's v2 graph compiled on the 9950X four ways (core/qnn.c's
compile() with the options given; the knobs that set them not kept). What
QNN's description of each says, and each one's QNN binary against the
shipped graph's:

| graph                                             | vtcmSize, htpDlbc | spill-fill buffer | constants | QNN's binary not the shipped graph's | finalize |
| ------------------------------------------------- | ----------------- | ----------------- | --------- | ------------------------------------ | -------- |
| as shipped (pktito-qnn-graph 1)                   | 4, 0              | 100.5 MB          | 672.1 MB  |                                      | 49.9 s   |
| VTCM_SIZE at QNN_HTP_GRAPH_CONFIG_OPTION_MAX      | 8, 0              | 100.5 MB          | 672.1 MB  | 75,632 bytes, all in its first MB    | 50.0 s   |
| the same, and ENABLE_DLBC                         | 8, 1              | 100.5 MB          | 672.1 MB  | 6,677 bytes more, in its first MB    | 50.4 s   |
| the same, and ENABLE_DLBC_WEIGHTS for ENABLE_DLBC | 8, 0              | 100.5 MB          | 674.8 MB  | the file 2,945,024 bytes longer      | 68.9 s   |

The whole VTCM gave the same ops, the same spill-fill buffer and the same
constants; DLBC on the weights made the constants 2.7 MB longer, so the
int8 weights don't compress and there are no fewer bytes to read: that
graph wasn't run. The finalize's profile has no performance estimate for
this SoC (only its phases), so the phone decides.

On the S24 (the binaries spliced on the phone from 2026-11-02's graph,
whose QNN binary is the shipped one byte for byte, and checked against
the PC's SHA-256s), test.wav checked against the CPU's encoder and
profiled, then chapter 1's bench, the three in turn, twice, on AC, from
26.6 to 32.4 °C:

| graph                   | accelerator ms a chunk, test.wav's three, two rounds | chapter 1, bench, best of 5, two rounds |
| ----------------------- | ---------------------------------------------------- | --------------------------------------- |
| as shipped              | 125.5, 126.5, 125.8; 126.8, 124.9, 125.8             | 3.060 s, 3.166 s                        |
| the whole VTCM          | 124.4, 125.1, 124.6; 126.1, 125.7, 124.8             | 3.159 s, 3.219 s                        |
| the whole VTCM and DLBC | 126.3, 124.7, 126.2; 126.3, 126.0, 125.8             | 3.238 s, 3.251 s                        |

All three are within a graph's own spread, and test.wav's cosines are
the same to every digit in all six runs (0.999864, 0.999699, 0.999877).
The bench's times rose in the order the runs were made, with the phone's
temperature, and the accelerator's didn't: the bench has the CPU's
decoder in it. The profile below says why the VTCM changed nothing: the
graph as shipped already has 7.9 MB of VTCM in use at its peak.

# 2026-11-03 - QNN's optrace of a chunk

## How

The finalize with a detailed profile and QNN_PROFILE_CONFIG_OPTION_ENABLE_OPTRACE
writes the schematic, encoder_schematic.bin (383 MB), to the working
directory; the context binary is the shipped graph's byte for byte. On the
S24, Qualcomm's qnn-net-run ran that binary (the graph's file less its
616-byte header) three times on zeros, all frames valid, with
--perf_profile burst --profiling_level detailed --profiling_option optrace:
127.0 and 127.9 ms of the accelerator a run, test.wav's chunks' 125 to 127. No subsystem restart, unlike the HTP's linting level. On the PC,
qnn-profile-viewer with libQnnHtpOptraceProfilingReader.so and the
schematic made the timeline (chrometrace.json, 298 MB, for Perfetto) and
QNN's analysis summary, QHAS (its JSON and HTML), in 45 s.

## What a chunk is

127.5 ms, 246.2 M cycles at 1.93 GHz. The HMX is busy 70.1% of it; the
four HVX threads 66.3, 58.0, 57.8 and 66.2%. DRAM: 1.33 GB read and 0.55
GB written a chunk; the VTCM 7.9 MB at its peak.

QHAS's dominant path gives each moment of the timeline to one op, the one
on the highest of the HMX, an HVX thread, a DMA read, a DMA write, a
checkpoint and a sync that is busy then. By what QNN calls the ops:

| HTP's op                    | ms of the 127.5 | what it is                                                           |
| --------------------------- | --------------- | -------------------------------------------------------------------- |
| q::ConvLayer.fp16.s1.tcm    | 54.5            | the matrices on the HMX, every product of the graph                  |
| q::packed_quant_to_fp16     | 12.6            | the int8 weights made fp16 for the HMX, on the HVX                   |
| q::Mul.fp16                 | 10.9            | the multiplies                                                       |
| q::DilatedConvLayer_s1.fp16 | 9.4             | the convolution module's depthwise, on the HVX                       |
| q::Concat                   | 7.4             | the compiler's own: 3.0 in the subsampling, 2.2 in each feed-forward |
| q::Swish_fp16               | 5.0             | the SiLUs                                                            |
| @Fill, @Spill               | 4.0, 4.0        | DRAM and back: 568 MB in, 545 MB out                                 |
| the layer norms' three      | 5.9             |                                                                      |
| q::Add.fp16                 | 3.4             |                                                                      |
| q::Reshape                  | 2.5             |                                                                      |
| q::Softmax                  | 2.0             |                                                                      |
| everything else             | 6.0             |                                                                      |

And by the graph's own blocks (core/qnn.c's op names), ms of the 127.5:

| block                          | ms   | of which                                                                                                                             |
| ------------------------------ | ---- | ------------------------------------------------------------------------------------------------------------------------------------ |
| ff1                            | 24.7 | its two matrices 18.7, the SiLU's multiply 4.5, the norm 1.3                                                                         |
| ff2                            | 24.6 | its two matrices 18.8, the SiLU's multiply 4.6, the norm 0.9                                                                         |
| pos, the turn a head at a time | 22.5 | in its 384 FullyConnected ops, which QNN folds the rest into: the products on the HMX 13.9, the multiply by the tables 8.4           |
| att, the rest of the attention | 21.7 | the five adds 6.9, Q, K, V and O 6.5, ac and pv 2.6, the heads' transpose 2.4, softmax 2.0, the norm 1.2                             |
| conv                           | 19.0 | the depthwise 9.5, pw1 and pw2 5.2, the GLU's sigmoid 2.2, the norm 1.2                                                              |
| sub                            | 13.3 | its matrices 7.6 (131 MB from DRAM, 127 MB to it), the masks' multiplies 2.4, the ReLUs 1.6 (52 MB in, 50 MB out), the depthwise 1.2 |
| out, the layers' last norms    | 1.4  |                                                                                                                                      |

So the HMX's products are 54.5 ms and the rest of the chunk, 73 ms, is
the HVX's work and the moves that the HMX waits on. The feed-forwards'
products run at 0.24 ms a G multiply-adds (77.3 G each), the turn's at
0.29 (77.3 G, fp16 weights), against 0.20 for 2026-11-02's chain of
FullyConnected ops with int8 weights. Where the HMX waits: the weights'
conversion to fp16, which 16-bit activations would not need (the chain
with them: 21.5 ms to 45.8); the depthwise convolution, 18.8 M cycles
busy and 18.3 M of the dominant path, so on one thread with nothing
beside it, on [1][384][1][1024], a width of 1; the turn's multiply by its
tables; the compiler's own concatenations; and the subsampling's
tensors, 50 MB after its first convolution, which go out to DRAM and
back.

## Hypothesis: a P point

The HTP backend's guide has P points: settings of the compiler at O=3
(QNN_HTP_GRAPH_CONFIG_OPTION_FINALIZE_CONFIG, key "P", one of 1 to 6, 8,
13, 15 to 17 and 19 to 23), "for example, tradeoffs between latency and
DRAM bandwidth", each "bit-accurate with a graph compiled without P
points", and none better than another in general. What the profile says
the HMX waits on is the compiler's to arrange - what runs beside what,
what goes out to DRAM and comes back - so some P point may take part of
the 73 ms that aren't the HMX's products; the numbers should be the
shipped graph's to every digit. Each P point is compiled on the PC, and
each that compiles is run on the S24 (the accelerator's ms a chunk on
test.wav, and its cosines); the quickest then on chapter 1's bench and
AliceBench.

## Hypothesis: the attention a head at a time

The heads' reshapes and transposes of K, V and q + u into [8][384][128],
and of pv back, are 2.4 ms of the chunk's dominant path, and the eight
heads' bd are concatenated into [8][384][384] for the adds and the
softmax (the profile puts no q::Concat in pos, so QNN has folded that
one). A head at a time, from the
stream's columns as the turn already takes q + v's: q + u's, K's and V's
128 columns sliced out; ac, the two adds, the softmax and pv on [384][384]
and [384][128]; and the eight heads' pv concatenated along the columns
into [384][1024], which O's product takes. That leaves no [8][384][384]
concatenation and no transpose, and a concatenation of [384][128]s in
whole 32-column blocks of the HTP's layout. If the slices and that
concatenation cost nothing, the chunk is some 2 ms quicker, the
transposes' time. The arithmetic is the same op for op (products' sums of 128
and 384, the softmax of a row), so the numbers should be the graph's
before but for where a new tiling changes the order of a sum.

## Hypothesis: the depthwise convolution on the HMX, or wide

The convolution module's depthwise, 9 taps on [1][384][1][1024], is 9.5
ms of the dominant path and 18.8 M cycles busy: one HVX thread with
nothing beside it (q::DilatedConvLayer_s1.fp16), on a width of 1, which
the HTP's tiles pad. Two other forms of the same sums. A Conv2d of G
groups (the HTP supplement allows groups with fp16 weights), each D/G
input channels to D/G output channels, its filter [9][1][D/G][D] zero
but for each output channel's own input channel: the HMX's, if the HTP
runs a grouped convolution there, 384 x 9 x (D/G) x 1024 multiply-adds a
layer, 2.7 G a chunk at G = 32, some 0.6 ms at the feed-forwards' rate;
the zeros add nothing to the sums. Or the DepthWiseConv2d as it is but
with time along the width, [1][1][384][1024] and the filter [1][9][1][1024],
for whatever the HTP's tiles make of a height of 1. Either should take
most of the 9.5 ms, the chunk some 6 to 8 ms quicker; the numbers the
graph's before but for the order of the sums.

## A P point, a head at a time, the depthwise: measured

|         |                                                                                                                                                                                                                                                                      |
| ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| machine | the S24 Ultra (SM8650, V75), the S25 Ultra (SM8750, V79) and the Googlebook (X1E80100, V73), each on its charger, with QNN 2.51's libQnnHtp.so, its Hexagon's stub and skel and its prepare library; the 9950X for the S24's first graphs                            |
| code    | qnn on 681bea0, core/qnn.c with knobs for the experiment (not kept): PKTITO_QNN_P, the P point, a uint32 (as an int32 the graph was the same); PKTITO_QNN_ATT, the attention a head at a time; PKTITO_QNN_DW, the depthwise along the width or as a Conv2d of groups |

Each graph compiled from the full v2 file in a process of its own - the
S24's P points 1 to 6, its P2 a head at a time and grouped, and its P6
wide on the 9950X, the rest on the phone that ran them - then test.wav
checked against the CPU's encoder and profiled, twice, each run a process
reading the graph from its file. Below, the accelerator's ms a chunk, the
lowest and highest of the two runs' three chunks. The batteries were at
26.6 to 37.5 °C (the S24), 33.7 to 37.7 (the S25) and 29.0 to 35.0 (the
Googlebook). The Googlebook's graph as shipped, compiled there for these
runs, took 188.3 to 188.9 where the sections above have 181.4 to 183.5
for the same graph: each table here holds one evening's runs.

The P points, the graph otherwise as shipped:

| P                | the S24                                           | the S25        | the Googlebook |
| ---------------- | ------------------------------------------------- | -------------- | -------------- |
| none, as shipped | 124.9 to 126.8                                    | 132.8 to 137.4 | 188.3 to 188.9 |
| 1, 3             | the shipped graph but for 2 and 10 bytes: not run |                |                |
| 2                | 115.0 to 116.1                                    | 127.4 to 132.8 | 183.8 to 185.1 |
| 4                | 175.4 to 183.3                                    |                |                |
| 5                | 124.2 to 125.6                                    |                |                |
| 6                | 114.8 to 116.4                                    | 100.0 to 101.5 | 175.9 to 181.2 |
| 8                | the compile stopped after 31 minutes              |                |                |
| 13               | 115.3 to 116.4                                    | 101.0 to 102.2 | 178.7 to 179.5 |
| 15               | 124.3 to 125.5                                    | 136.3 to 140.6 | 183.1 to 185.3 |
| 16               |                                                   | 129.3 to 133.6 | 183.3 to 184.4 |
| 17               |                                                   |                | 182.0 to 183.0 |
| 19               |                                                   |                | 184.7 to 186.0 |
| 20               |                                                   |                | 186.3 to 187.2 |

Every P point's cosines are the graph's without one to every digit
pktito prints, on each chip, as QNN's guide has it ("bit-accurate"). P15's
and P16's graphs are the size of the phone's own compile of the graph
without one, 715,526,760 bytes on the S25 and 716,468,840 on the
Googlebook, so likely the same graph, and their times the graph's own at
the phone's temperature then. P6 and P13 are the quickest on all three,
P2 as quick on the S24: 8% off the S24's chunk, 25% off the S25's and 5%
off the Googlebook's.

The attention a head at a time:

| graph                                    | the S24        | the S25        | the Googlebook |
| ---------------------------------------- | -------------- | -------------- | -------------- |
| P2                                       | 115.0 to 116.1 | 127.4 to 132.8 | 183.8 to 185.1 |
| P2, a head at a time                     | 112.4 to 113.5 | 133.5 to 138.2 | 178.2 to 180.0 |
| P6                                       | 114.8 to 116.4 | 100.0 to 101.5 | 175.9 to 181.2 |
| P6, a head at a time                     | 114.3 to 115.2 | 100.6 to 101.6 | 177.5 to 181.7 |
| P6, the depthwise wide                   | 109.6 to 111.2 | 97.1 to 99.5   | 171.9 to 173.4 |
| P6, the depthwise wide, a head at a time | 107.9 to 109.7 |                |                |

A head at a time is quicker at P2 on the S24 and the Googlebook and
slower on the S25; at P6, within each chip's spread. Its cosines are the
graph's without it to every digit. Rejected.

The depthwise, wide (time along the width, [1][1][384][1024], the filter
[1][9][1][1024]) or as a Conv2d of 32 groups, and the P points with it
wide:

| graph                     | the S24        | the S25        | the Googlebook |
| ------------------------- | -------------- | -------------- | -------------- |
| as shipped                | 124.9 to 126.8 | 132.8 to 137.4 | 188.3 to 188.9 |
| P2, a Conv2d of 32 groups | 149.8 to 150.9 |                |                |
| wide                      | 110.6 to 112.5 | 131.8 to 135.7 | 169.8 to 173.7 |
| wide, P2                  | 132.5 to 133.9 |                |                |
| wide, P6                  | 109.6 to 111.2 | 97.1 to 99.5   | 171.9 to 173.4 |
| wide, P13                 | 109.7 to 111.2 | 93.8 to 95.6   | 172.1 to 173.4 |
| wide, P17                 | 133.0 to 133.8 | 119.3 to 125.0 | 202.7 to 207.9 |
| wide, P19                 | 111.3 to 112.3 | 109.2 to 111.2 | 174.0 to 174.4 |
| wide, P20                 | 121.2 to 122.9 | 109.9 to 112.5 | 182.0 to 184.7 |
| wide, P21                 | 113.8 to 116.5 | 99.5 to 101.7  | 180.3 to 180.9 |
| wide, P22                 | 120.1 to 121.2 | 129.5 to 133.8 | 171.1 to 171.7 |
| wide, P23                 | 121.4 to 121.9 | 139.4 to 139.6 | 181.3 to 182.8 |

The grouped Conv2d took 25 min 52 s to compile on the 9950X, its ops
65 MB in QNN's description of the graph to the shipped graph's 29.1, and
the chunk 35 ms longer than P2's: rejected. Wide, the depthwise is the
quickest on the S24 and the Googlebook with or without a P point, 11%
and 9% off their chunks alone (its graph's ops 19.9 MB at P6); on the
S25 it takes nothing off alone and 7 ms at P13, and P13 with it is the
S25's quickest by 3.6 ms, 30% off the chunk as shipped. The P points
interact with it: P2, as quick as P6 on the S24 without it, is 23 ms
slower than P6 with it.

Wide, the depthwise's numbers are not the same: its sums in another
order of the HTP's. test.wav's mean cosines, the S24's 0.999856,
0.999685, 0.999882 to the shipped graph's 0.999864, 0.999699, 0.999877;
the S25's 0.999871, 0.999708, 0.999889 to 0.999863, 0.999702, 0.999886;
the Googlebook's 0.999866, 0.999699, 0.999876 to 0.999865, 0.999685,
0.999885. Every P point with it gives its numbers to every digit.

The S24's profile of a chunk (PKTITO_QNN_PROFILE=1, an op's cycles
summed over the HTP's units), as shipped and wide, says where the time
went: a layer's SiLU after the depthwise, the same 393,216 values either
way, took 1.83 M cycles on [1][384][1][1024] and 0.42 on [1][1][384][1024];
the depthwise 0.79 and 0.60; the reshape into it 0.23 and none. The
convolution module's ops took 117.9 M cycles of a chunk's 776.3 as
shipped and 74.9 of 699.3 wide; at P13, 120.0 and 72.9 (the SiLU 1.96
and 0.41 a layer). On a width of 1 the SiLU's multiply took four times
the cycles, as if the HTP's layout padded the width out to a tile's.

## The depthwise wide and P13: kept

core/qnn.c's layer() has the depthwise along the width, compile() P13,
the knobs are gone, and the graph's file is "pktito-qnn-graph 2", so that
a graph 1 is downloaded or compiled again, not run. Against the graph as
shipped, a chunk is 12% quicker on the S24 (109.7 to 111.2 ms), 30% on
the S25 (93.8 to 95.6) and 8% on the Googlebook (172.1 to 173.4).

# 2026-11-03 - pktito-qnn-graph 2's six graphs

|         |                                                                                                                                                                                                                                                                                           |
| ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| machine | the 9950X for the compiles (QNN 2.51.0.260929's x86_64 prepare library); the S24 Ultra, the S25 Ultra and the Googlebook for the runs, each on its charger, with QNN 2.51's libQnnHtp.so and its Hexagon's stub and skel, and no prepare library on the library path, as the app has none |
| code    | qnn e3416a8: the depthwise along the width, P point 13, the graph's file "pktito-qnn-graph 2"                                                                                                                                                                                             |

The six, each compiled from the full file in a process of its own, two at
a time (make clean first, so that made names e3416a8):

| model | chip (PKTITO_QNN_TARGET) | bytes       | SHA-256                                                          | compile, wall | peak RSS (GNU time) |
| ----- | ------------------------ | ----------- | ---------------------------------------------------------------- | ------------- | ------------------- |
| v2    | SM8650, 57,75,8,1,0      | 714,506,856 | f687a98383c956863c049381945097c8f059dfd37e86bb421963f9896065308d | 51.88 s       | 4.37 GiB            |
| v2    | SM8750, 69,79,8,1,0      | 713,568,872 | b2181d0606b6d865fcddf020bb840e26db21dcceafab20427ec6aa111ec7d2c2 | 50.87 s       | 4.21 GiB            |
| v2    | X1E80100, 60,73,8,1,1    | 714,523,240 | 37679e4c0ebc11820300529acb192bfb297ee6f26dd90a32d812a935ec97b40a | 55.18 s       | 4.34 GiB            |
| v3    | SM8650, 57,75,8,1,0      | 714,506,856 | e5b4e142297c8f73e0f441878eff53c1581bcbf077de2b3c3165e22ea542474f | 51.97 s       | 4.39 GiB            |
| v3    | SM8750, 69,79,8,1,0      | 713,568,872 | 770baa635f7d6083f42866ce78f0ffede7220ceee95a325e1efff7c45bcc2b36 | 51.12 s       | 4.21 GiB            |
| v3    | X1E80100, 60,73,8,1,1    | 714,523,240 | 765f16df8830c9c419ed88cb325f93d1d76873a5e65bb751a86879d854d52443 | 55.45 s       | 4.35 GiB            |

Each is 3.4, 1.8 and 1.8 MB smaller than graph 1's for its chip.

On each phone, its chip's graph 2 and graph 1 (the files the app
downloads now, their SHA-256s checked on the phone), each read from its
file, by e3416a8's pktito-c for graph 2 and 681bea0's (its experiment's
knobs unset) for graph 1, both built by the NDK r30's clang: test.wav
checked against the CPU's encoder and profiled; chapter 1's bench, best
of 5, twice, the graphs alternating; then AliceBench's twelve chapters a
process each; v2, then v3.

| model | phone      | graph | accelerator ms a chunk | test.wav's mean cosines      | chapter 1, bench, best of 5, two rounds | AliceBench                |
| ----- | ---------- | ----- | ---------------------- | ---------------------------- | --------------------------------------- | ------------------------- |
| v2    | S24        | 1     | 125.6 to 126.9         | 0.999864, 0.999699, 0.999877 | 3.193 s, 3.353 s                        | hung in chapter 5 (below) |
| v2    | S24        | 2     | 113.9 to 114.8         | 0.999856, 0.999685, 0.999882 | 2.938 s, 3.100 s                        | 60.5 s, 177.5x            |
| v2    | S25        | 1     | 130.3 to 131.4         | 0.999863, 0.999702, 0.999886 | 2.956 s, 3.432 s                        | 66.8 s, 160.7x            |
| v2    | S25        | 2     | 91.8 to 92.9           | 0.999871, 0.999708, 0.999889 | 2.412 s, 2.552 s                        | 50.1 s, 214.4x            |
| v2    | Googlebook | 1     | 183.6 to 184.0         | 0.999865, 0.999685, 0.999885 | 4.382 s, 4.362 s                        | 78.7 s, 136.4x            |
| v2    | Googlebook | 2     | 172.0 to 173.1         | 0.999866, 0.999699, 0.999876 | 4.094 s, 4.077 s                        | 73.9 s, 145.2x            |
| v3    | S25        | 1     | 135.0 to 139.0         | 0.999825, 0.997701, 0.999708 | 3.377 s, 4.128 s                        | 80.9 s, 132.6x            |
| v3    | S25        | 2     | 107.8 to 109.4         | 0.999839, 0.997674, 0.999713 | 3.165 s, 3.351 s                        | 64.3 s, 166.9x            |
| v3    | Googlebook | 1     | 183.5 to 183.9         | 0.999838, 0.998727, 0.999707 | 4.367 s, 4.314 s                        | 78.7 s, 136.4x            |
| v3    | Googlebook | 2     | 169.2 to 173.2         | 0.999843, 0.998755, 0.999712 | 4.057 s, 4.055 s                        | 74.1 s, 144.8x            |

Graph 2 takes 9% off the S24's chunk, 29% off the S25's and 6% off the
Googlebook's; 25% off the S25's AliceBench and 6% off the Googlebook's.
On the S24, chapters 1 to 4 took 20.20 s with graph 2 to graph 1's 21.61
in the same run, both slower than graph 1's 19.79 s on 2026-11-02: the
S24 was slower that evening. The S25 ran from 35.2 to 42.2 °C, v3 after
v2 and hotter, both of its graphs slower for it; the S24 from 32.7 to
39.1, the Googlebook from 29.0 to 33.0. The Googlebook's graph 1 took
183.6 to 184.0 here, near the 181.4 to 183.5 of the sections before the
sweep above, whose 188.3 to 188.9 was the Googlebook's own compile of it
that evening: against graph 1, graph 2 takes 6% off the Googlebook's
chunk, not the sweep's 8%.

AliceBench's words (score.py's count: lowercased, the punctuation off,
against the first named) and its tokens as written:

| model | phone      | graph 2's words not graph 1's             | as written | graph 1's not the CPU's | graph 2's not the CPU's |
| ----- | ---------- | ----------------------------------------- | ---------- | ----------------------- | ----------------------- |
| v2    | S24        | 2 of 27,119 (graph 1's run of 2026-11-02) | 7          | 19 of 27,114            | 17                      |
| v2    | S25        | 3 of 27,119                               | 12         | 17                      | 20                      |
| v2    | Googlebook | 0 of 27,118                               | 9          | 17                      | 17                      |
| v3    | S25        | 10 of 27,155                              | 25         | 65 of 27,529            | 61                      |
| v3    | Googlebook | 6 of 27,162                               | 18         | 48                      | 48                      |

Graph 1's runs of v2 were their 2026-11-02 runs' to the word (the S25's
and the Googlebook's whole, the S24's chapters 1 to 4). v3's CPU
transcripts are the Googlebook's CPU's (148.5 s, 72.2x), the same bits as
any CPU's. With either graph v3 strays from the CPU about three times as
far as v2, and test.wav's second chunk has a frame of v3's at 0.62 cosine
on the S25 and 0.81 on the Googlebook: v3's, not this change's.

The S24's run of graph 1 hung in chapter 5: after 9,364 bytes of the
chapter's transcript (graph 2's whole is 11,775) its process waited in
the kernel's fastrpc_wait_for_completion from 21:18 on, and SIGTERM left
it there, uninterruptible, the phone cooling and drawing the power it
does at rest; nothing in logcat. The rest of the S24's run, graph 1's
chapters 5 to 12 and v3, waits behind it. The only hang in the evening's
runs on the three phones.

## Hypothesis: the graph's ops in the order the code reads

The S24's graph 2 from the PC took 113.9 to 114.8 ms a chunk here, where
the phone's own compile of the same configuration in the sweep above
(wide, P13) took 109.7 to 111.2; the S25's 91.8 to 92.9 here to its own
compile's 93.8 to 95.6; the Googlebook's 172.0 to 173.1 to 172.1 to
173.4; the cosines the same in each pair. Two things differ between the
compiles. The prepare library, the PC's x86_64 build or the phone's
aarch64 one; and the graph: make_graph adds the ops as layer()'s calls
are evaluated, and C leaves the order of a call's arguments unspecified.
gcc (the PC's) evaluated them last first and clang (the phones') first
first, so that the GLU's mul(b, fc(.. first half ..), sigmoid(b, fc(..
second half ..))) is conv_FullyConnected_230, conv_Sigmoid_232,
conv_FullyConnected_235 in the PC's graph and conv_FullyConnected_230,
conv_FullyConnected_233, conv_Sigmoid_235 in the phone's, and the
reshape into the depthwise conv_Reshape_243 and conv_Reshape_241. Both
change what QNN makes. From e3416a8 for the X1E80100, v2: the PC's gcc
build's QNN binary (the graph file less its 616-byte header) is SHA-256
b5cd0c5b04474576... and 714,523,240 bytes in its file; the PC's clang
21 build's, compiled the same way, 9dfab7f178035ae7..., the same length;
the Googlebook's own compile from the NDK's clang build, d4bcbff3157276f5...
and 122,880 bytes longer, the difference of the S24's own compiles from
the PC's. A graph should be its source's whatever compiler builds it:
with each op's value named before the call that takes it, in the order
the code reads, a gcc build and a clang build write the same graph. Then
the S24 says which of the two moved its 4 ms: the PC's compile of that
graph runs as the phone's own does if it was the order, and doesn't if it
was the prepare library's host.

## The ops in the order the code reads: the 9950X's builds

|         |                                                                                                                                                            |
| ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| machine | the 9950X: gcc 15.2.0 and clang 21.1.8 building pktito-c, QNN 2.51.0.260929's x86_64 prepare library compiling                                             |
| code    | qnn on 0f8385b: no call in core/qnn.c's builder takes more than one argument that adds to the graph, the others made before it in the order the code reads |

The X1E80100's v2 graph (60,73,8,1,1), compiled from the full file by a
gcc build and by a clang build, each in a process of its own, the two at
once: both QNN binaries (the file less its 616-byte header) are
9dfab7f178035ae7a03b18268cd8516d81eafc08945cc7f50d96c2f013bbf1da, the
file 714,523,240 bytes, and test.wav's transcript is the same. That is
e3416a8's clang build's binary, where e3416a8's gcc build's was
b5cd0c5b04474576...: the order the code reads is clang's, and one graph
compiled in three processes by three builds of two compilers was one
binary. Each compile took 100.4 and 101.2 s, the 9950X busy with another
job besides. make check-c QNN=1 passes.

# 2026-11-03 - pktito-qnn-graph 2's six graphs at 88f5a6d

|         |                                                                                                                                                                                                                                                                     |
| ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| machine | the 9950X for the compiles (QNN 2.51.0.260929's x86_64 prepare library); the S24 Ultra for the runs, on its charger, with QNN 2.51's libQnnHtp.so and V75's stub and skel, and no prepare library on the library path, as the app has none, but for its own compile |
| code    | qnn 88f5a6d: the ops in the order the code reads                                                                                                                                                                                                                    |

The six, each compiled from the full file in a process of its own, two at
a time (make clean first, so that made names 88f5a6d):

| model | chip (PKTITO_QNN_TARGET) | bytes       | SHA-256                                                          | compile, wall | peak RSS (GNU time) |
| ----- | ------------------------ | ----------- | ---------------------------------------------------------------- | ------------- | ------------------- |
| v2    | SM8650, 57,75,8,1,0      | 714,506,856 | 3f690d2cdd0ad6dc3b805f627f5c8e0b7701af20135bc275ebcc8f55877263a1 | 64.00 s       | 4.38 GiB            |
| v2    | SM8750, 69,79,8,1,0      | 713,568,872 | 40a5b75f37954b528f04944c57096ba0215783cea23b50ef659a981b5995456c | 61.36 s       | 4.22 GiB            |
| v2    | X1E80100, 60,73,8,1,1    | 714,523,240 | dab2d4d69028caba976c0b82316f83ad49bd3d4bac01b39992cd66904d216513 | 67.81 s       | 4.31 GiB            |
| v3    | SM8650, 57,75,8,1,0      | 714,506,856 | 84aae2af7273132997bb71af73550f1a9a037de35b3d45d9e95a9390a796324e | 63.97 s       | 4.35 GiB            |
| v3    | SM8750, 69,79,8,1,0      | 713,568,872 | d5cf8b7659ea176f66937a94e72c80bb11caac60d18811b0f500b6b1eaa73113 | 61.84 s       | 4.24 GiB            |
| v3    | X1E80100, 60,73,8,1,1    | 714,523,240 | 1208ddc1b2c63e68568d692780297d142ad5f57ee3bb05dd86218347edd7809f | 67.40 s       | 4.35 GiB            |

Each is e3416a8's size for its chip, and the X1E80100's v2 QNN binary is
the one of the section above, 9dfab7f1..., a fourth time.

## The ops in the order the code reads: on the S24

The S24, rebooted at 22:30 for its CDSP (the section before), ran v2's
graph 2 compiled from 88f5a6d on the 9950X (the table's) and on the S24
itself (QNN's aarch64 prepare library on the library path for it: 75 s,
714,629,736 bytes, 122,880 more than the 9950X's), e3416a8's from the
9950X (its gcc build's order, f687a983...), and graph 1, by 88f5a6d's
pktito-c (the NDK r30's clang) and 681bea0's for graph 1: test.wav
checked against the CPU's encoder and profiled, three rounds alternating
the four; chapter 1's bench, best of 5, two rounds alternating; then v3's
graph 2 (88f5a6d, the 9950X's) and graph 1 the same way; then
AliceBench, graph 2's v2 and v3 first and graph 1's after. The battery
went from 32.9 to 39.1 °C over v2's checks and bench, to 41.3 over v3's,
to 43.7 over graph 2's AliceBench and 45.8 over graph 1's.

| model | graph | compiled                       | accelerator ms a chunk, 9 chunks | test.wav's mean cosines      | chapter 1, bench, best of 5, two rounds |
| ----- | ----- | ------------------------------ | -------------------------------- | ---------------------------- | --------------------------------------- |
| v2    | 2     | the 9950X, 88f5a6d             | 110.4 to 111.0                   | 0.999856, 0.999685, 0.999882 | 2.896 s, 3.147 s                        |
| v2    | 2     | the S24, 88f5a6d               | 110.6 to 114.4                   | 0.999856, 0.999685, 0.999882 | 3.038 s, 3.194 s                        |
| v2    | 2     | the 9950X, e3416a8's gcc build | 109.8 to 111.5                   | 0.999856, 0.999685, 0.999882 | 3.095 s, 3.199 s                        |
| v2    | 1     | the 9950X                      | 121.9 to 124.8                   | 0.999864, 0.999699, 0.999877 | 3.363 s, 3.461 s                        |
| v3    | 2     | the 9950X, 88f5a6d             | 110.5 to 113.2                   | 0.999841, 0.998942, 0.999703 | 2.961 s, 3.274 s                        |
| v3    | 1     | the 9950X                      | 122.9 to 125.2                   | 0.999839, 0.998883, 0.999737 | 3.440 s, 3.543 s                        |

The three of v2's graph 2 take the same time to their spreads, and their
checks say the same to every digit pktito prints, the worst frame's
cosine and the largest difference too: neither the order of the ops nor
the host of the prepare library moves the S24's chunk or its numbers.
The 4 ms of the hypothesis was the evening's: graph 1 took 125.6 to
126.9 then (the section before) and 121.9 to 124.8 here. The order the
code reads is kept for what it was made for, a graph that is its
source's whichever compiler builds the pktito that makes it.

AliceBench, a process a chapter (score.py's words against the first
named, and the tokens as written):

| model | graph 2        | graph 1        | graph 2's words not graph 1's | as written | graph 2's not the CPU's | graph 1's not the CPU's |
| ----- | -------------- | -------------- | ----------------------------- | ---------- | ----------------------- | ----------------------- |
| v2    | 64.2 s, 167.1x | 69.6 s, 154.1x | 2 of 27,119                   | 7          | 17 of 27,114            | 19                      |
| v3    | 65.5 s, 163.9x | 72.2 s, 148.6x | 6 of 27,161                   | 20         | 27 of 27,157            | 25                      |

Graph 1's AliceBench ran 2 °C hotter than graph 2's (each ended 2.1 °C
above it); the chunks and the benches above alternated the graphs. Graph 2 takes 10% off the S24's
chunk here, v2's and v3's. Graph 1's run did not hang this time.

## The ops in the order the code reads: on the S25

The S25 the same way, but with no e3416a8 graph (its file gone): v2's
graph 2 compiled from 88f5a6d on the 9950X (40a5b75f...) and on the S25
itself (74 s, on its battery, 713,675,368 bytes, 106,496 more than the
9950X's), and graph 1; v3's graph 2 and graph 1. It ran on its charger,
the battery from 31.9 to 36.0 °C over v2's checks and bench, to 38.2 over
v3's, to 40.5 over graph 2's AliceBench and 41.9 over graph 1's.

| model | graph | compiled           | accelerator ms a chunk, 9 chunks | test.wav's mean cosines      | chapter 1, bench, best of 5, two rounds |
| ----- | ----- | ------------------ | -------------------------------- | ---------------------------- | --------------------------------------- |
| v2    | 2     | the 9950X, 88f5a6d | 94.0 to 97.7                     | 0.999871, 0.999708, 0.999889 | 2.357 s, 2.498 s                        |
| v2    | 2     | the S25, 88f5a6d   | 94.4 to 98.2                     | 0.999871, 0.999708, 0.999889 | 2.452 s, 2.518 s                        |
| v2    | 1     | the 9950X          | 123.5 to 135.5                   | 0.999863, 0.999702, 0.999886 | 3.267 s, 3.378 s                        |
| v3    | 2     | the 9950X, 88f5a6d | 96.1 to 100.2                    | 0.999839, 0.997674, 0.999713 | 2.390 s, 3.443 s                        |
| v3    | 1     | the 9950X          | 125.6 to 139.4                   | 0.999825, 0.997701, 0.999708 | 3.310 s, 3.632 s                        |

As on the S24, the PC's graph and the phone's own take the same time to
their spreads and their checks say the same to every digit, each of
them as e3416a8's graph said on the S25 in the section before. Graph 2
takes 26% off the S25's chunk here, v2's and v3's.

| model | graph 2        | graph 1        | graph 2's words not graph 1's | as written | graph 2's not the CPU's | graph 1's not the CPU's |
| ----- | -------------- | -------------- | ----------------------------- | ---------- | ----------------------- | ----------------------- |
| v2    | 52.0 s, 206.3x | 68.5 s, 156.6x | 3 of 27,119                   | 12         | 20 of 27,114            | 17                      |
| v3    | 60.0 s, 178.9x | 78.3 s, 137.0x | 10 of 27,155                  | 25         | 25 of 27,157            | 29                      |

Graph 2's words against graph 1's are e3416a8's on the S25 above, to
the count. Graph 1's AliceBench ran 1.4 to 2 °C hotter than graph 2's.

## A correction: v3's words against the CPU

The section before's v3 counts against the CPU (on the S25 graph 1's 65
and graph 2's 61 of 27,529, on the Googlebook 48 and 48) counted the
CPU's logs with its transcripts: its folder held each chapter's .err
beside its .txt, score.py scores every file two folders share, and the
logs' times differed as words. From the transcripts alone, the S25's
graph 1 has 29 of 27,157 and graph 2 25, the Googlebook's 24 and 24.
v2's folder held transcripts alone, and its counts stand. So with either
graph v3 strays from the CPU about as far as v2 (17 to 20 of 27,114), not
three times as far.

## The ops in the order the code reads: on the Googlebook

The Googlebook the same way, on its charger: v2's graph 2 compiled from
88f5a6d on the 9950X (dab2d4d6...) and on the Googlebook itself (72 s,
714,646,120 bytes, 122,880 more than the 9950X's), e3416a8's from the
9950X (its gcc build's order, 37679e4c...), and graph 1; then v3's graph
2 from 88f5a6d and from e3416a8 (765f16df...), and graph 1. The battery
went from 29.0 to 31.0 °C over v2's checks and bench, to 32.0 over v3's,
and stayed there.

| model | graph | compiled                       | accelerator ms a chunk, 9 chunks | test.wav's mean cosines      | chapter 1, bench, best of 5, two rounds |
| ----- | ----- | ------------------------------ | -------------------------------- | ---------------------------- | --------------------------------------- |
| v2    | 2     | the 9950X, 88f5a6d             | 170.0 to 171.8                   | 0.999866, 0.999699, 0.999876 | 4.073 s, 4.079 s                        |
| v2    | 2     | the Googlebook, 88f5a6d        | 169.9 to 172.1                   | 0.999866, 0.999699, 0.999876 | 4.060 s, 4.082 s                        |
| v2    | 2     | the 9950X, e3416a8's gcc build | 170.8 to 172.1                   | 0.999866, 0.999699, 0.999876 | 4.066 s, 4.059 s                        |
| v2    | 1     | the 9950X                      | 181.9 to 183.6                   | 0.999865, 0.999685, 0.999885 | 4.317 s, 4.327 s                        |
| v3    | 2     | the 9950X, 88f5a6d             | 169.2 to 172.1                   | 0.999843, 0.998755, 0.999712 | 4.065 s, 4.046 s                        |
| v3    | 2     | the 9950X, e3416a8's gcc build | 169.6 to 171.8                   | 0.999843, 0.998755, 0.999712 | 4.069 s, 4.059 s                        |
| v3    | 1     | the 9950X                      | 178.4 to 182.8                   | 0.999838, 0.998727, 0.999707 | 4.329 s, 4.333 s                        |

As on the phones, v2's three graphs 2 take the same time to their
spreads and check the same to every digit, and so do v3's two. Graph 2
takes 6% off the Googlebook's chunk, v2's and v3's.

| model | graph 2        | graph 1        | graph 2's words not graph 1's | as written | graph 2's not the CPU's | graph 1's not the CPU's |
| ----- | -------------- | -------------- | ----------------------------- | ---------- | ----------------------- | ----------------------- |
| v2    | 73.5 s, 146.1x | 78.1 s, 137.4x | 0 of 27,118                   | 9          | 17 of 27,114            | 17                      |
| v3    | 74.1 s, 144.9x | 78.8 s, 136.3x | 6 of 27,162                   | 18         | 24 of 27,157            | 24                      |

88f5a6d's graph 2 wrote e3416a8's AliceBench transcripts of the section
before to the token, v2's and v3's.

## Two of the hashes above

88f5a6d and 0f8385b, cited above, are 2f99f29 and 3f80cd1 before their
commit messages were corrected (2026-11-04); the trees are the same. The
six graph-2 files on models.pktito.net were compiled at 88f5a6d, and
their headers' made says so.

## Hypothesis: the clock vote for each run, not the transcriber's life

burst() has voted the HTP's clocks up once, in pk_qnn_open before the
graph is read, and never destroyed the vote. From the first open to the
process's end the CDSP is held with DCVS off, sleep disabled and the bus
and core at their highest corners, through an app's idle time between
transcriptions and after a failed open (libpktito's review, 2026-11-04).
The values are QAIRT 2.51's HTP backend guide's burst profile: its sample
app's vote (DCVS off, sleep disabled at a sleep latency of 40 us, the
highest corners) and qnn-net-run's defaults for --perf_profile burst (an
RPC control latency of 100 us, polling for 9999 us). None was measured
here. The guide's HIGH_PERFORMANCE profile votes up for each run and
falls to a relaxed state between runs.

To be measured on the S24 with graph 2's v2 SM8650 file: chapter 1's
bench (best of 5) and the process's time, two rounds alternating:

- open: the vote cast before the graph is read and held to the free, as
  burst() has it (now destroyed at the free);
- run: cast before the read and before each graphExecute, and lowered
  after each to the guide's released state (DCVS on, a 65535 us sleep
  latency, the lowest corners, no polling);
- destroy: cast the same way, the power config destroyed after each;
- off: no vote.

Expected: run and destroy within open's spread, so the vote need not
outlast a run, and off slower by DCVS's ramp on each chunk.

## The clock vote, measured

2026-11-04, with graph 2's v2 file for each chip (models.pktito.net's,
compiled at 88f5a6d) and the CLI with the review's fixes, the modes above
in a trial build of their own; chapter 1 of Alice (640.5 s, 23 chunks),
each phone on its charger.

On the S24, the two rounds in the order above ran from 29.6 to 35.4 °C
and came out in that order, each mode slower than the one before it
(open 2.833 and 3.042 s, best of 5; off 3.016 and 3.119). Four more
rounds followed, from 35.0 to 43.8 °C, the order reversed every other
round, with nopoll (run's vote, polling 0) beside the rest:

| vote    | best of 5, s, rounds 3 to 6 | mean  | system s     |
| ------- | --------------------------- | ----- | ------------ |
| open    | 3.197, 3.168, 3.302, 3.348  | 3.254 | 1.89 to 2.15 |
| run     | 3.156, 3.278, 3.366, 3.391  | 3.298 | 2.18 to 2.43 |
| destroy | 3.096, 3.248, 3.285, 3.370  | 3.250 | 1.97 to 2.35 |
| nopoll  | 3.046, 3.330, 3.356, 3.417  | 3.287 | 0.87 to 1.65 |
| off     | 2.869, 3.225, 3.267, 3.340  | 3.175 | 0.63 to 0.92 |

Profiled (PKTITO_QNN_PROFILE=1) on test.wav's three chunks, three
rounds alternating off, run, open and off again, at 41.8 °C: the
accelerator's time (QNN's event 3004) was 110.7 to 113.5 ms a run in
every mode. The first run's HVX and HMX power-up (3011) was 8.4 to
8.6 ms without a vote and 3.9 to 4.9 ms with one.

The Googlebook, profiled the same way at 28 to 32 °C: the accelerator's
time was 503.8 to 552.0 ms a run without a vote (27 runs) and 168.9 to
171.7 ms with any of them (54). Its bench, best of 5, in rounds whose
order turned each time, ran beside f, the vote to be kept (DCVS's config
alone, up for each run and down after):

| vote                           | best of 5, s                      | system s         |
| ------------------------------ | --------------------------------- | ---------------- |
| f                              | 4.158, 4.158, 4.158, 4.155, 4.169 | 0.97 to 1.55     |
| run                            | 4.152, 4.164                      | 2.82, 2.10       |
| nopoll                         | 4.191, 4.191                      | 1.96, 1.32       |
| open                           | 4.050, 4.057, 4.046               | 0.90, 1.55, 0.87 |
| opennp: open's vote, polling 0 | 4.070, 4.055, 4.060               | 0.93, 0.93, 1.48 |
| off                            | 12.354, 12.343                    | 1.11, 1.71       |

open is the vote burst() cast, now destroyed at the free; on 11-03 it
took the same graph 4.073 and 4.079 s (the Googlebook's section above).
f, timing its own vote calls in another trial build, took 4.165, 4.154
and 4.153 s: 230 calls a bench, 46 a pass, in 212.3 to 215.2 ms, 0.93 ms
each. With the graph's read timed as well (test.wav, three rounds), a
vote for the read read it in 0.752 to 0.759 s, and no vote in 0.771 to
0.796.

So, without the vote, the Googlebook's accelerator took three times as
long over each run: its DCVS left the clocks low through a run, where
the S24's had them up (its runs took the same with a vote and without).
Neither the latency nor the polling made a run faster on either phone.
A run takes over 100 ms, and the polling waits 9999 us at most. What
the polling cost in system time:

- on the S24, 0.6 to 1.6 s a bench (run, open and destroy against nopoll
  and off, round by round);
- on the Googlebook, 0.6 and 1.4 s in run's two rounds against f's,
  and nothing to its spread in open's against opennp's.

Held from the open, the vote took the Googlebook 0.10 to 0.11 s less
than f (open and opennp against f, 2.4 to 2.6%). f's own calls are
0.04 s of that, and the rest is in the runs. On the S24, open and run
differ by less than a round's spread. An app keeps its transcriber for
the process's life (pktito-app's Transcriber.model: "loaded once for the
process"), so a vote held to the free would keep the DSP from sleeping
through all of the app's idle time. f lets the vote go after each run.

Taken: f, as core/qnn.c's vote(). Not taken: a vote for the read, which
saves 0.03 s of the Googlebook's 0.78.

Profiling slows each run by more than the vote does. Profiled, f's bench
took the Googlebook 11.32 s, best of 5. The time QNN gives the HTP's
side of each call (3002) was then 382 to 492 ms after the first run,
where the accelerator's was 164.1 to 171.6 ms. A profile's times are for
comparing with other profiles.

Not run: f's bench on the S24, which left adb before it (its wireless
debugging port refused connections). The nearest is run: f's vote with
the latency and the polling added.

## A header's ids and names, on the NPU

2026-11-04, on the S24, with graph 2's v2 SM8650 file and the CLI at
d2ccda1 (b2dac6c's header checks). The full model ran test.wav with the
file's header patched in turn. Each run was checked against the CPU's
encoder (PKTITO_QNN_CHECK=1), with QNN's log on (PKTITO_QNN_LOG=1).
check_head holds the names and the ids to being there and all different,
and nothing more, so each patched header passes it, and QNN has the ids:

| header                         | QNN                                                           | words                       |
| ------------------------------ | ------------------------------------------------------------- | --------------------------- |
| as compiled (ids 1 to 5, 3398) | ran each chunk                                                | the NPU's, 3 chunks checked |
| input 0's id 99                | "Expected Tensor ID: 1 not found in user-provided tensors"    | the CPU's                   |
| inputs 1's and 2's ids swapped | "Tensor ID 2 dim 1 mismatch. 1536 != 768"                     | the CPU's                   |
| inputs 3's and 4's ids swapped | "Tensor ID 4 batch (dim[0]) incompatible. (1, 384)"           | the CPU's                   |
| the output's id 99             | "Expected Tensor ID: 3398 not found in user-provided tensors" | the CPU's                   |
| every name another (x0 to x5)  | ran each chunk                                                | the NPU's, 3 chunks checked |

QNN holds each run's tensors to the binary's own ids and shapes, and
refuses any run where they differ. It did so at every chunk, and the
full model's encoder ran each chunk instead, as core/encoder.c has it,
so the transcript was the CPU's. QNN matches nothing by the names.

The slim model, with the binary's first byte (offset 616) set from 0 to
0xFF: QNN read the binary. With its first 32 bytes set to 0xFF, QNN
refused it at the read: "Serializer failed to get context blob", error 30001.

## Hypothesis: the turn's tables from vmath, for graph 3

tables() makes the position tables a graph holds from libm's sin and cos
of j w, in double, each rounded once to float. CLAUDE.md has core/vmath.h's
functions as the only transcendentals that reach a transcript, because
libm's are not the same bits on every platform. core/encoder.c takes the
CPU's angles as float32(pos \* freq) and gives them to pk_sincosf
(libpktito's review, 2026-11-04). With tables made through pk_sincosf
from the CPU's angles, a graph compiled on any PC would hold the same
tables, and they would be the CPU's.

The tables are a graph's constants, so the change waits for the next
change to the graph: graph 3, a new "pktito-qnn-graph" format, and a new
compile for every chip, as graph 2 had. To be measured then:

- the tables' bits against graph 2's: the entries that differ, and by how
  much;
- test.wav's cosines against the CPU's encoder;
- AliceBench's words against the CPU's, on the S24 (graph 2: 17 to 20 of
  27,114 on v2).

Expected: the float tables differ from graph 2's wherever float32(j w)
rounds j w, by up to 1.5e-5 at j = 383, and at far fewer entries in the
NPU's fp16. No word should move by more than graph 2's own spread across
the three chips.

## QNN's timeout signal, on the Googlebook

2026-11-04, on the Googlebook, with graph 2's v2 file, the full model
and test.wav's three chunks. The question: could a time limit on
graphExecute end a hang like the S24's in chapter 5 ("The depthwise wide
and P13: kept", above)? There, the process waited in
fastrpc_wait_for_completion, uninterruptible, until the phone was
rebooted. A trial build of bd53ef8 passed each graphExecute a QnnSignal
made with QNN_SIGNAL_CONFIG_OPTION_TIMEOUT, at the given time a run:

| timeout                                         | graphExecute returned                                              | words                        |
| ----------------------------------------------- | ------------------------------------------------------------------ | ---------------------------- |
| none                                            | 0, in 172.9 to 180.1 ms                                            | the NPU's                    |
| 1 s, 200 ms                                     | 0, in 173.2 to 180.5 ms                                            | the NPU's                    |
| 150 ms                                          | QNN_GRAPH_ERROR_TIMED_OUT (6033), in 154.2 to 164.9 ms             | the CPU's                    |
| 100 ms                                          | 6033, in 103.7 to 114.9 ms                                         | the CPU's                    |
| 50 ms                                           | 6033, in 53.5 to 62.1 ms                                           | the CPU's                    |
| 50 ms on one chunk of three, none on the others | 6033 on that chunk; the others 0, in 172.9 to 180.1 ms             | that chunk the CPU encoder's |
| 10 us                                           | 6033 ("Graph timed out. Timeout value (us) 10"), in 2.0 to 10.8 ms | the CPU's                    |

A run started at once after a timed-out one, with no signal, took 172.6
to 176.1 ms, the normal time. So the DSP stops the aborted graph, 4 to
15 ms after the deadline, and the context goes on as before. A signal
that doesn't fire costs nothing measurable.

The thread that calls graphExecute waits in the kernel itself. Sampled
through chapter 1's bench, the main thread was in
fastrpc_wait_for_response in 20 of 20 samples, and QNN's own threads
waited in poll, futex and fastrpc too. So the timeout's return depends
on the DSP answering the abort, and it would likely not free a thread
stuck as the S24's was. That can't be tried without a hang.

Not taken: a time limit in the engine. It can only bound an NPU that
still answers. In the app's slim edition, which has no encoder of its
own to go on with, a run that times out fails the transcription, and the
app then takes the NPU as refused for that build over a passing slowdown
(libpktito, 2026-11-04). A hang is the app's to watch for.

# 2026-11-04 - the Galaxy S26 Ultra's V81

|         |                                                                                                                                                                                                      |
| ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| machine | the 9950X for the compiles (QNN 2.51.0.260929's x86_64 prepare library); the Galaxy S26 Ultra (SM-S948U, Android 16, ro.soc.model SM8850) in Samsung's Remote Test Lab for the runs, through the app |
| code    | qnn 88f5a6d for the graphs, as the app's other six; pktito-app's android-s26 979cf09                                                                                                                 |

The S26's QNN describes its chip as PKTITO_QNN_TARGET=87,81,8,1,0: SoC
model 87, which is the SM8850 in QAIRT 2.51's SoC table, V81, 8 MB of
VTCM (the S25's), DLBC, and no signed PD. Its two graphs, compiled for
that chip on the 9950X from the full file, two at a time:

| model | bytes       | SHA-256                                                          | compile, wall | peak RSS (GNU time) |
| ----- | ----------- | ---------------------------------------------------------------- | ------------- | ------------------- |
| v2    | 714,412,648 | 08388c7f4b9cbb562330111ed6e0b026d00512168cee589b04578f50673b1aff | 95.12 s       | 4.32 GiB            |
| v3    | 714,412,648 | 68eb09b667c7f9f6f36bb7eb7812945078150d8ff9984c61ce169d1bdfe99eab | 95.12 s       | 4.33 GiB            |

In the PC's x86 emulation they give test.wav the transcript that the
SM8650's, SM8750's and X1E80100's graphs give. Through the app, each
time from the decoded audio to the last segment:

| model | graph opened   | chapter 1 (640.5 s)                                                | AliceBench as one file (10731 s) |
| ----- | -------------- | ------------------------------------------------------------------ | -------------------------------- |
| v2    | 0.62 s, 0.83 s | 2.0 to 2.1 s in three runs, the first 2.038 s (314x); 111 segments | 37.3 s (288x), 1709 segments     |
| v3    | 0.53 s         | 2.074 s (309x); 115 segments                                       | 38.2 s (281x), 1904 segments     |

The file is alice-wonderland-ch01-12.flac, AliceBench's twelve chapters
joined (176,226,818 bytes, 10731.43 s). In chapter 1, v2's words are the
S25's and v3's the Googlebook's; the book's were compared with no other
device. The battery was at 30.0 °C before v2's book run and 35.5 °C
after.

## An x86 build compiles for another chip again

2026-11-05. beb62a8 refused PKTITO_QNN_TARGET where QNN describes an NPU
of its own, for a phone told to compile for another chip. QNN 2.51's x86
HTP library describes the device it emulates, 30,68,4,0,0, so on the
9950X 3adfae8's pktito-c (QNN=1) refused every compile, in 0.08 s ("...
and this one has an NPU"), and the graphs above came from 88f5a6d, from
before the check. With the check left out of an x86 build (core/qnn.c,
open_device), 3adfae8's code compiled the S26's two graphs on the 9950X,
one at a time, in 88.22 and 89.16 s (4.36 and 4.41 GiB). Each is 714,412,648
bytes, and QNN's binary in each (the file less its header) is the 88f5a6d
build's byte for byte: v2 8172f441fbec5a17..., v3 a31c73589cc8f27e.... The
headers differ in the pktito commit alone, and test.wav's transcripts are
the same.

## Windows on Snapdragon: the Googlebook's graph, unchanged

2026-11-05, snappy (Snapdragon X Elite X1E-78-100, Hexagon V73, Windows
11 build 26300, NPU driver 30.0.220.3000, on mains power). pktito-c built
by llvm-mingw 20260922 for aarch64-w64-mingw32 with QNN=1 against QNN
2.51's aarch64-windows-msvc libraries: QnnHtp.dll loaded by LoadLibraryExA
from the exe's folder, beside QnnSystem.dll, QnnHtpV73Stub.dll and
hexagon-v73's libQnnHtpV73Skel.so and libqnnhtpv73.cat. The graph is the
X1E80100 one made for the Googlebook (v2, 714,523,240 bytes, sha256
dab2d4d69028caba...), with the v2 slim file; it opened on Windows as it
is, run over SSH.

Chapter 1 (640.5 s), runs taken in turn, the encoder on the NPU against
the CPU's neon-dp with 12 threads (the times pktito-c -v gives, VAD to
last segment):

|     | run 1           | run 2           | CPU time of the whole process |
| --- | --------------- | --------------- | ----------------------------- |
| NPU | 4.02 s (159.5x) | 4.14 s (154.9x) | 2.41 s in 5.19 s              |
| CPU | 5.59 s (114.5x) | 4.78 s (134.0x) | 52.92 s in 4.94 s             |

The NPU's transcript is the same in both runs, and so is the CPU's; of
their 2,194 words one differs, "Why," for "Why". The NPU is 1.2 to 1.4
times the CPU's speed here, and takes a twenty-second of its CPU time.
Not measured: power on battery, v3, AliceBench, the Windows app.

## Windows on Snapdragon: the X2 Elite's two graphs, untried on one

2026-11-05, the 9950X. QAIRT 2.51's SoC table gives the X2 Elite Extreme
(SC8480XP) as SoC model 88, V81, and Windows its toolchain; ExecuTorch's
SoC table (backends/qualcomm/serialization/qc_schema.py) gives it 8 MB of
VTCM, and the X1E80100 (SC8380XP) 60, V73, 8 MB, which is what snappy's
QNN describes. DLBC and the signed PD are snappy's, 1 and 1. No X2 has run
either graph. Compiled with PKTITO_QNN_TARGET=88,81,8,1,1 from the full
file by bbdcf60's x86 pktito-c (gcc 15.2.0, QNN=1), one at a time:

| model | bytes       | SHA-256                                                          | compile, wall | peak RSS (GNU time) |
| ----- | ----------- | ---------------------------------------------------------------- | ------------- | ------------------- |
| v2    | 714,445,416 | 726db8ecde7934510ab0193f52de93601c64506edf1804a240612a823e90d811 | 87.82 s       | 4.32 GiB            |
| v3    | 714,445,416 | 237a5a6c51abfcb969310d494f70b2663c568a43174b70b9fd3f6d624c6caa7a | 87.53 s       | 4.34 GiB            |

The same build compiled the X1E80100's v2 graph (60,73,8,1,1) again
first, in 68.83 s: QNN's binary in it (the file less its 616-byte header)
is the catalog's (dab2d4d69028caba...) byte for byte. In the PC's x86
emulation the X2's v2 graph gives test.wav the X1E80100's graph's
transcript.

## Windows on Snapdragon: where QNN's files go, and the CPU's i8mm

2026-11-08, snappy (Snapdragon X Elite X1E-78-100, Hexagon V73, Windows
11 build 26300.9818, on mains power). The npu branch's pktito-c and
examples, built in MSYS2's CLANGARM64 shell (clang 23.1.5) with QNN=1
against QAIRT 2.51.0.260929; the catalog's X1E80100 v2 graph
(dab2d4d69028caba...) and the v2 slim file, over SSH. examples/transcribe
(static) ran from a folder of its own, the current folder another, with
ADSP_LIBRARY_PATH unset but where a row sets it; QAIRT's files from
lib/aarch64-windows-msvc and lib/hexagon-v73/unsigned:

| beside the program                           | elsewhere                                      | test.wav                                                               |
| -------------------------------------------- | ---------------------------------------------- | ---------------------------------------------------------------------- |
| QnnHtp.dll, QnnSystem.dll, QnnHtpV73Stub.dll |                                                | refused: "Can't read future blob. Newest blob version supported: 3.3." |
| those, libQnnHtpV73Skel.so, libqnnhtpv73.cat |                                                | the CLI's transcript                                                   |
| QnnHtp.dll, QnnSystem.dll, QnnHtpV73Stub.dll | the skel and .cat in the current folder        | the CLI's transcript                                                   |
| QnnHtp.dll, QnnSystem.dll, QnnHtpV73Stub.dll | ADSP_LIBRARY_PATH QAIRT's hexagon-v73/unsigned | the CLI's transcript                                                   |
| all five but the .cat                        |                                                | refused, as without the skel                                           |
| all five but QnnSystem.dll                   |                                                | the CLI's transcript                                                   |

So pktito needs four of the five, and without 2.51's skel and its .cat
where the DSP's loader looks, the DSP runs its driver's own older QNN,
which can't read 2.51's graph. Python 3.15.2 and Node 26.13.0, loading
libpktito.dll with QNN's four beside it, the current folder another and
nothing on PATH, gave the transcript too: the skel is found beside
QnnHtp.dll and its stub, wherever the program is.

The `DSP_INFO UNSUPPORTED_KEY: 49` (50, 51) lines on stderr, three a call
and two calls a run, are the driver's: the string is in its HTP folder's
QnnSystemInfo.dll, which QnnHtp.dll loads to learn the chip
("SoCServiceUtils/QnnSystemInfo not loaded" is its message without it),
and in none of QAIRT's files. The chip it learns names no SoC,
2147483647,73,8,1,1, as on 11-05.

With the CPU's backend neon-i8mm now, where 11-05's was neon-dp, chapter 1
(640.5 s), runs taken in turn, the times pktito-c -v gives, and the
process's CPU time as PowerShell's TotalProcessorTime gives it:

|     | run 1           | run 2           | CPU time of the whole process        |
| --- | --------------- | --------------- | ------------------------------------ |
| NPU | 4.16 s (154.1x) | 4.21 s (152.3x) | 2.22 s in 5.33 s; 2.44 s in 5.54 s   |
| CPU | 4.66 s (137.4x) | 4.74 s (135.0x) | 50.14 s in 4.81 s; 51.14 s in 4.90 s |

The transcripts are 11-05's: each the same as its kind's other run, and of
their 2,194 words one differs, "Why" on the NPU for the CPU's "Why,". The
NPU is now 1.1 times the CPU's speed, from 1.2 to 1.4, and takes a
twenty-first to a twenty-third of its CPU time. An NPU run spends 1.2 to
1.3 s before the VAD starts, most of it the graph's load, a CPU run 0.15 s.
test.wav's minute: 0.52 s on the NPU and 0.55 s on the CPU by pktito-c -v,
and by bench's best of 5, 0.507 s and 0.361 s.

## Windows on Snapdragon: the X2 Elite's two graphs, run on one

2026-11-08 and 2026-11-09, x2elite (HP OmniBook 5 16, Snapdragon X2 Elite
X2E-84-100, 6 Prime and 6 Performance cores, 32 GB, Windows 11 Home 26H1,
on mains power), run by pktito-mac over ssh. The Store's signed pktito
0.9.6 app (pktito-app.exe `--transcribe --json`, a process a chapter,
each run once the CPU was quiet) read the slim file and the graph above as
it downloads them, both the catalog's bytes. QNN gave the chip as
2147483647,81,8,1,1, naming no SoC, as snappy's does; the catalog's rule
takes the graph for it by its Hexagon (tests/editions.tsv, "an X2 Elite").
The CPU's backend was neon-sve.

AliceBench v1, three runs each; every chapter's JSON the same bytes in all
three. Words against the CPU's transcripts of the same chapters (the
catalog's whole file, ref's bits, made on an M4 Pro), counted as
tools/pktito_tools/wer.py normalizes them:

| model | runs                 | speed  | words off the CPU's |
| ----- | -------------------- | ------ | ------------------- |
| v2    | 220.3, 221.3, 222.3x | 221.3x | 13 of 27,190        |
| v3    | 216.2, 216.3, 216.9x | 216.3x | 12 of 27,183        |

v3's graph strays from its CPU as far as v2's does from its own. The run
files are pktito-mac's (pktito-app ALICEBENCH.md's x2elite rows, 90e9d3c
for v2).

# 2026-12-09 - Cohere Transcribe 2 (nano and 2B) on Hexagon V81

## The machines and the tools

|            |                                                                                                                                                               |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| compiler   | 9950X WSL2 (Ubuntu, gcc 15.2.0 + QAIRT 2.51.0.260929 x86_64 prepare library); Windows ARM64 cross-builds with llvm-mingw 20260922 (clang, `QNN=1`)            |
| NPU board  | x2elite (HP OmniBook 5 16, Snapdragon X2 Elite X2E-84-100, Hexagon V81 `88,81,8,1,1`, 6 Prime + 6 Perf Oryon cores, 32 GB, Windows 11 Home 26H1, mains)       |
| models     | cohere-transcribe-2.0-nano.pkf (24L, D=768, 502.0 MB; slim 140.8 MB), cohere-transcribe-2.0.pkf (48L, D=1280, 2224.7 MB; slim 239.9 MB)                       |
| graph file | `pktito-qnn-cohere 1`, 704-byte little-endian header (`n_out` = 3: `enc`, `hc`, `hb` alignment taps, 8 I/O tensors), validated by `tests/pkfcheck`            |
| profiling  | `PKTITO_QNN_PROFILE=1` (`3004 Accelerator (execute) time`, reversed-order A/B across test.wav's 3 chunks, 2 rounds) and `PKTITO_QNN_CHECK=1` against CPU      |
| whole runs | `pktito-c.exe bench` (best of 3) on `tests/data/test.wav` (60 s, 3 chunks) and AliceBench `ch01` (640.5 s, 23 chunks), continuous batching in `core/cohere.c` |
| accuracy   | `tests/cocheck.exe --encoder *.qnn` against int8 CPU over 498 recordings <= 30.72 s (`ls200` + 5 FLEURS languages: de, es, fr, it, pl; 5,069 s)               |

## Graph design and FP16 stabilization (kept)

Cohere's FastConformer graph (`make_cohere_graph` in `npu/qnn.c`) builds:

- SiLU subsampling (`conv0`, `dw1`, `sub_pw1`, `dw2`, `sub_pw2`, `sub_out`),
  masking padded frames with `[1][T1][1][1]` and `[1][T2][1][1]`;
- Static residual scaling (`scale=4` nano, `8` for 2B), SwiGLU `ff_scale=16`
  (up divided by 16, down weights multiplied by 16), and `qk_scale=32` into
  QK-Norm, matching `tools/ane/cohere_encoder.py`;
- Native `QNN_OP_RMS_NORM` on the residual stream and QK-Norm;
- Wide `[1][1][T3][D]` depthwise convolution with SiLU before reshaping back to
  `[T3][D]`;
- Three `APP_READ` outputs (`enc`, unscaled `hc` at `ctc_layer`, unscaled `hb`
  at `boundary_layer`) so word-boundary alignment runs unchanged on CPU.

`PKTITO_QNN_CHECK=1` on `test.wav` shows `hc` and `hb` match CPU to `0.999992–0.999997`
mean cosine (`worst >= 0.99987`), and final `enc` matches to `0.995–0.9998` mean
cosine (a single silence/register-spike frame in chunk 2 `t=244..248` where one
channel peaks at ~733 accounts for the `0.14–0.26` single-frame cosine floor,
with exact transcript parity to CPU on both nano and 2B).

## Hexagon V81 graph climb (X2 Elite, reversed-order A/B)

Initial nano baseline (`r0s0`: 3D broadcast `[1][T3][half]` split-half RoPE,
`FullyConnected` for `sub_pw1`/`sub_pw2`, native `RmsNorm`, `P=13`,
`highPrecisionSigmoid=true`) ran `46.90–48.04 ms` per chunk (`513.6 M` cycles:
`att 203.3 M`, `sub 65.5 M`). Each candidate was compiled on 9950X and measured
on X2 Elite in reversed-order A/B (`3004 Accelerator (execute) time`, 3 chunks
of `test.wav`, 2 rounds):

| variant (nano unless noted)                         | accel ms (3 chunks, 2 rounds)          | total cycles  | verdict / note                                                                 |
| --------------------------------------------------- | -------------------------------------- | ------------- | ------------------------------------------------------------------------------ |
| `r0s0` baseline (`P=13`, native RmsNorm, `scale=4`) | 46.90–48.04 ms                         | 513.6 M       | baseline (`att 203.3 M`, `sub 65.5 M`, `363 MB`)                               |
| `mm` (max-abs pre-scaled RMSNorm)                   | ~65 ms (`ch01` 203.5x vs 266.2x)       | —             | rejected (`431 MB`, slower, worse cosine than native `QNN_OP_RMS_NORM`)        |
| `r1` / `r2` / `r3` (2D / split-matmul RoPE)         | 58–67 ms                               | —             | rejected (`ElementWiseSubtract` spiked 20x to 1.0 M/L on unaligned `half=48`)  |
| `s1` (FP16 1x1 `Conv2d` for `sub_pw1`/`sub_pw2`)    | 41.18–41.80 ms (-12.2%)                | —             | kept (`sub` 65.5 M -> 32.9 M cycles; stays 4D NHWC crouton, fuses Conv2d+SiLU) |
| `s2` (2D `[T][F*C]*[T][1]` subsampling masks)       | ~45.4 ms (+4.2 ms vs `s1`)             | —             | rejected (4D crouton broadcast masks beat 2D reshapes)                         |
| `c1` (2D `[T][D]` conv SiLU on nano)                | ~43.5–44.5 ms (+2–3 ms vs `s1`)        | —             | rejected on nano                                                               |
| `P=none` / `P=0` / `hpsig=0` on `r0s1`              | 42.9–50.8 / 47.9 / 43.7–47.0 vs 41.57  | —             | rejected (`P=13` + `highPrecisionSigmoid=true` kept)                           |
| `r4s1` (full-width 32-aligned `[1][T3][dk]` RoPE)   | 39.68 ms (vs `P=5` 39.89 ms)           | —             | intermediate win: `x*[cos\|cos] + [x1\|x0]*[-sin\|+sin]`, 0 `sub`, half `mul`  |
| **`r5s1`** (`r4` + tiled `[H][T3][dk]` RoPE + `s1`) | **38.06–38.69 ms (-18.8%, 807x NPU)**  | **428.4 M**   | **kept**: `att` 203.3 -> 128.9 M (-36.6%), `sub` 65.5 -> 33.0 M (-50%), 362 MB |
| 2B `r0s0` baseline                                  | 261.5–279.1 ms                         | 1,993.6 M     | baseline (`test.wav` 1.080 s / 55.6x, `ch01` 7.60–8.31 s)                      |
| **2B `r5s1`**                                       | **252.9–260.2 ms**                     | **1,718.3 M** | **kept**: -13.8% cycles (`sub` 34.3 M, `att` 474.7 M), `test.wav` 0.921 s      |
| 2B `r5s1c1` (2D `[T][D]` conv SiLU on 2B)           | 253.1–259.3 ms (vs `r5s1` 255.2–260.2) | 1,711.6 M     | rejected: within 0.4% noise on 2B and +2–3 ms slower on nano                   |

## Continuous batching and scheduler tuning (`co_run_chunks_qnn`)

`core/cohere.c` runs QNN encoding asynchronously on `c->gpu_pool` while the CPU
thread pool decodes ready chunks in lockstep (B=16 nano, B=8 2B). A/B tests on
X2 Elite (`nano-r5s1.qnn` and `2b-r5s1.qnn`, `neon-sve`, 6 Prime threads):

- Per-recording `vote(1)`/`vote(0)` vs per-chunk `vote`: within 0.4% thermal
  noise on 2B `ch01` (7.274 vs 7.347 s) and inside run-to-run spread on nano
  `ch01` (1.962–2.277 s); rejected to keep `npu/qnn.h` minimal.
- `min_batch` on 3-chunk `test.wav`: `min_batch=1` beats `min_batch=2` and `3`
  on both nano (0.257 s / 233.3x vs 0.270 s / 222.3x and 0.297 s) and 2B
  (0.880 s / 68.1x vs 0.897 s and 1.045 s), matching `co_run_chunks_ane`.
- `min_batch` on 23-chunk 2B `ch01`: `min_batch=2` (7.274 s / 88.1x), `4`
  (7.397 s), `6` (7.269 s), `8` (8.227 s) — at `min_batch=2` the 2B NPU is
  already saturated across all 23 chunks (`enc + tokens = 5.96 s` vs `5.99 s` at
  `min_batch=6`). Kept `min_batch = (B >= 2 && n >= 4) ? 2 : 1`.

Whole runs on Snapdragon X2 Elite (`pktito-c.exe bench`, best of 3, 6 Prime
threads, `neon-sve`):

| model | recording       | CPU (6 Prime)    | Hexagon V81 (`r5s1`) | speedup | NPU enc wait |
| ----- | --------------- | ---------------- | -------------------- | ------- | ------------ |
| nano  | test.wav (60 s) | 0.625 s (96.0x)  | 0.257 s (233.3x)     | 2.43x   | 0.045 s      |
| nano  | ch01 (640.5 s)  | 6.706 s (95.5x)  | 1.962 s (326.5x)     | 3.42x   | 0.077 s      |
| 2B    | test.wav (60 s) | 2.75 s (~21.8x)  | 0.880 s (68.1x)      | 3.13x   | 0.368 s      |
| 2B    | ch01 (640.5 s)  | 29.088 s (22.0x) | 7.274 s (88.1x)      | 4.00x   | 2.054 s      |

## Corpus accuracy vs int8 CPU (498 recordings <= 30.72 s, 5,069 s, ls200 + 5 FLEURS)

Measured on Snapdragon X2 Elite (Hexagon V81, `r5s1` graphs with slim `.pkf`
files) via `tests/cocheck.exe`:

| model         | changed  | WER CPU -> QNN (diff)  | dlogp/tok (paired t) | flips | word times exact / <=10ms / >90ms |
| ------------- | -------- | ---------------------- | -------------------- | ----- | --------------------------------- |
| nano (`r5s1`) | 16 / 498 | 2.80% -> 2.77% (0.06%) | -0.00010 (t=-2.1)    | 16    | 96.02% / 99.50% / 7 of 10,648     |
| 2B (`r5s1`)   | 5 / 498  | 2.02% -> 2.02% (0.01%) | -0.00007 (t=-2.1)    | 5     | 96.46% / 99.48% / 9 of 10,643     |

Run-to-run determinism on `ch01` (`--json`, 3 consecutive runs):

- nano `r5s1`: 3/3 byte-for-byte identical (SHA-256 `1d50667f726f0779...`).
- 2B `r5s1`: 3/3 byte-for-byte identical (SHA-256 `7370150934de2dca...`; full == slim parity verified on both).

## Clean-commit release graphs (`pktito-qnn-cohere 1`, commit `9912d79`)

Compiled on the 9950X (gcc 15.2.0, `make clean && make QNN=1 QNN_COMMIT=9912d79`,
QAIRT 2.51.0.260929 x86_64 prepare library), nano two at a time and 2B one at a
time:

| model | chip (`PKTITO_QNN_TARGET`) | bytes         | SHA-256                                                          | compile, wall | peak RSS  |
| ----- | -------------------------- | ------------- | ---------------------------------------------------------------- | ------------- | --------- |
| nano  | SM8650, `57,75,8,1,0`      | 379,007,680   | 90928d35d938941e46d35f15f5a1cd256c3dffbd05fa7bcbcea5639694a86194 | 52.40 s       | 2.53 GiB  |
| nano  | SM8750, `69,79,8,1,0`      | 378,815,168   | 2027d45dfcabddc541f07211cf2356ad29a565d7d532792a7db70401c5807eed | 53.54 s       | 2.53 GiB  |
| nano  | SM8850, `87,81,8,1,0`      | 379,282,112   | 9c3b60cc136b6697004c60ae1d1916b9a6fc61cdfc8c1fdad1b2e759869014b6 | 56.36 s       | 2.52 GiB  |
| nano  | X1E80100, `60,73,8,1,1`    | 379,003,584   | e28f2df8403b724fc4dbf0832e679b5218b18904bb77a8b2a67350068a59d572 | 51.82 s       | 2.52 GiB  |
| nano  | SC8480XP, `88,81,8,1,1`    | 379,282,112   | d0b3dd83d52ba8249f0d9fa965a822f2d6f6fbb765a0d11b122900e488371348 | 49.53 s       | 2.57 GiB  |
| 2B    | SC8480XP, `88,81,8,1,1`    | 2,057,474,752 | c6a442ee5a42a0fb287640728989414301c99f44b3b51a59d12a0845419a1442 | 313.57 s      | 12.26 GiB |
| 2B    | X1E80100, `60,73,8,1,1`    | 2,055,574,208 | 3390ef611fbdbc1d01dfd1d994f1bbacfc5409a1f4f2161d228317c0776b967b | 128.28 s      | 12.27 GiB |

# 2026-12-12 - Cohere 2B on X1E80100 (Windows): Modern Standby watchdog reset, marked preview

## Machine and run

snappy (ASUS Vivobook S 15 S5507QA, Snapdragon X Elite X1E-78-100, Hexagon V73,
32 GB RAM, Windows 11 build 26300, Qualcomm Hexagon NPU driver `30.0.220.3000`,
on AC), `pktito-c` 1.0.0-rc.1 (`deaf857`, `QNN=1`), QAIRT `2.51.0.260929` V73
stub/skel/cat beside the exe, AliceBench with `--npu --encoder *.qnn` against the
full `.pkf` files (`472947c2...` for 2B).

## What happened in the crashed run (Modern Standby)

The first run (`21:28`, over SSH) executed while Windows was in Modern Standby
(S0 Low Power Idle): `Kernel-Power` Event `506` (`Idle Timeout`) at `21:11:33`
with no `507` exit before the reset, confirmed by `powercfg /sleepstudy` and
Event `41` (`ConnectedStandbyInProgress=true`, `BugcheckCode=0`).

In that Modern Standby window, Qualcomm's Windows MCDM NPU stack
(`qcnspmcdm8380.sys` / PEP) throttled the Hexagon V73 NPU ~4× (while CPU ran at
full speed during an earlier Modern Standby window at `18:07–18:21`):

- `nano-npu` chapter 12 (`21:28:25`): `10.44 s` (`74.0×`) vs `2.76 s` (`279.8×`)
  awake 3.5 minutes later and `2.67 s` (`288.9×`) in follow-up — **3.9× slower**.
- `2b-npu` chapter 12 (`21:28:38`): loaded the 2.055 GB graph and wrote 16 of 27
  chunks (`6,870` bytes, 0 word diffs against CPU and X2 Elite through
  `"They gave him two."`) over `34 s` (~`2.13 s/chunk`), then froze at `21:29:16`
  and triggered a hardware-watchdog reset at `21:29:32` (`Kernel-Power` Event
  `142`, `ResetReasonMask=1`, no minidump).

## Awake verification on snappy (same binary, model, and graph `3390ef61...`)

With `snappy` awake (no Event `506`), the exact same build and graphs passed
cleanly:

- `PKTITO_QNN_LOG=4` + `PKTITO_QNN_PROFILE=1` on a 5 s clip (1 chunk): PD 0
  reserve `2,052.73 MB` (`2,032 MB` weights mapped at NSP VA `0x13400000`,
  `13.0 MB` spill-fill), 4 HVX threads, `467.9 ms` accelerator execute time
  (`1.781 G` cycles) via `McdmTransport.dmaHandleExecute`.
- 90 s slice (3 chunks, exercising `co_run_chunks_qnn` pipelining): `2.07 s`
  (`43.5×`).
- Chapter 12 (`772.3 s`, 27 chunks): `13.33 s` (`58.0×`, `0.49 s/chunk`), peak
  57 °C, flat `4,035 MB` working set.
- Full 12-chapter AliceBench (`10,731.4 s`, ~370 chunks, continuous): `exit=0`,
  `189.84 s` wall (~`57.4×` vs CPU's `44.4×`, `511.5 s` CPU time), steady
  60–71 °C, flat `2,292 MB` working set; `6` of `27,181` words from CPU
  (`0.022%`, 7/12 chapters word-identical) and `1` of `27,181` words from X2
  Elite V81 (`0.004%`, 11/12 word-identical).

| model | NPU, awake AliceBench   | CPU, AliceBench   | words from CPU |
| ----- | ----------------------- | ----------------- | -------------- |
| nano  | 280.2×                  | 172.0×            | 20 of 27,122   |
| Ultra | 155.1×                  | 118.0×            | 11 of 27,141   |
| 2B    | ~57.4× (`189.8 s` wall) | 44.4× (`241.5 s`) | 6 of 27,181    |

## Why `cohere-transcribe-2.0`'s `qnn-x1e80100` edition is marked preview

Awake V73 runs the 2B graph cleanly (`467.9 ms/chunk`), but ~4× NPU throttling
during Windows Modern Standby pushes each `McdmTransport.dmaHandleExecute` call
past `~2 s` (Windows WDDM/MCDM's default 2 s `TdrDelay` and/or CDSP/S0ix
watchdog during sustained `vote(sleepDisable=1, MAX_VOLTAGE_CORNER)`), resetting
the machine. `nano` (~`80 ms` → `~320 ms`) and `Ultra` (~`172 ms` → `~690 ms`)
stay well below 2 s. Because Windows laptops enter Modern Standby automatically
when the screen turns off (3 min on battery on `snappy`, lock screen, lid close,
or SSH) and awake NPU is only ~`1.29×` faster than CPU (`57.4×` vs `44.4×`) for
a 2.055 GB graph, `models.json` marks `cohere-transcribe-2.0`'s `qnn-x1e80100`
edition `preview` so X Elite laptops default to CPU for 2B (`--encoder` still
runs the `.qnn` file explicitly).

## 2026-12-13 — the 2B's phone graphs, chosen on the S24, S25 and S26

The 2B (`cohere-transcribe-2.0`) had no phone edition: the S24, S25 and S26 ran
it on the CPU. pktito-9950x compiled its encoder for SM8650 (V75), SM8750 (V79)
and SM8850 (V81) with pktito-c deaf857 (1.0.0-rc.1, `QNN=1`, QAIRT
2.51.0.260929), each through `PKTITO_QNN_TARGET` and `PKTITO_QNN_CACHE` from the
catalog's CPU file (`472947c2...`); about 2.06 GB a graph. npu/ has changed
since deaf857 only in 5091752, the cache read's 64-bit file size, which leaves
the graph alone. AliceBench through Android's pktito-c, `--npu --encoder`:

| phone             | NPU, AliceBench            | CPU, AliceBench | words from CPU | NPU transcript |
| ----------------- | -------------------------- | --------------- | -------------- | -------------- |
| S24 Ultra, SM8650 | 54.4×, 50.7× (two rounds)  | 7.9×            | 9 of 27,106    | `e4678f86df0c` |
| S25 Ultra, SM8750 | 67.3×, 43.0× (hot, second) | 10.0×           | 9 of 27,106    | `89592981beb0` |

The S25's NPU transcript is the X2 Elite's (V81) to the byte; the S24's
differs from it in a handful of characters (41 character edits from the CPU's
against the S25's 38). Unlike Windows' X Elite (above), a phone runs the NPU
four to seven times faster than its CPU, and Android has no 2 s submission
watchdog, so `models.json` makes the three editions the 2B's on those phones
(stable, as nano's and Ultra's are) and `tests/editions.tsv` gives the S24, S25,
S26 and SM8845 rows `qnn-sm*` for the 2B. The SM8850 graph has not run on an
S26, as nano's had not when it shipped; where QNN will not open a graph, the
app deletes it, records the refusal and offers the CPU's model instead.

## 2026-12-13 — the SM8850 graphs on an S26 Ultra and an S26+, and one graph on two V81 chips

Measured by pktito-9950x in Samsung's Remote Test Lab: an S26 Ultra (SM-S948U,
SM8850, Android 16) and, in an earlier session, an S26+ (SM-S947U, SM8850,
Android 16). Android's pktito-c is deaf857 (1.0.0-rc.1, NDK r30, `QNN=1`,
QAIRT 2.51.0.260929) from adb's shell, `--npu --encoder` with the whole model
and the catalog's `*-sm8850.qnn`. The audio is AliceBench's chapter 12 alone
(772.3 s): one chapter and one or two runs each, on a lab phone whose setup
was installing apps the whole time, so these are not AliceBench rows. The
lab's adb bridge moves 3.6 MB/s and a session is an hour; the book did not fit.

| phone     | model | NPU, chapter 12               | CPU, chapter 12 | words from CPU | NPU transcript |
| --------- | ----- | ----------------------------- | --------------- | -------------- | -------------- |
| S26 Ultra | 2B    | 96.3×, 97.0× (8.02 s, 7.96 s) | 17.3× (44.73 s) | 1 of 2,173     | `37ee4a9de765` |
| S26 Ultra | Ultra | 285.6× (2.70 s)               | 60.4× (12.79 s) | 1 of 2,170     | `53632840bab6` |
| S26 Ultra | nano  | 395.0× (1.96 s)               | not run         |                | `7903419cf69d` |
| S26+      | nano  | 363.9× (2.12 s)               | not run         |                | `7903419cf69d` |

So the three SM8850 graphs the catalog names for nano, Ultra and the 2B
(`9c3b60cc...`, `39e0774b...`, `7d85e994...`) have each run on a real SM8850;
before this, nano's and Ultra's had run only in QAIRT's emulation and the 2B's
not at all (the entry above). The app (app-1.0 afa775c, libpktito 66d95fa)
on the same S26 Ultra chose `qnn-sm8850` for each, downloaded the three
editions and transcribed a chapter with each on the NPU.

**One graph, two chips of one Hexagon version.** On the X2 Elite (SC8480XP,
V81, Windows on Arm, the same deaf857), nano given the phone's graph,
`cohere-transcribe-2.0-nano-sm8850.qnn`, in place of its own
`...-sc8480xp.qnn`: QNN opens it and chapter 12 takes 1.48 s (520.5×) against
1.53 s (506.0×) with its own, one run each, and the two transcripts are the
same bytes (`fc /b`), `7903419cf69d`, which is also what both S26s give. A
graph compiled for one V81 chip therefore runs on another, across Android and
Windows, for this model.

Not tried: the X2 Elite's graph on an S26 (the reverse direction); Ultra or
the 2B across chips; any pair of V73, V75 or V79 chips (the homelab's two V73
machines are both X1E80100). Until the reverse direction and a V73 pair are
measured, the catalog keeps one graph per chip.

## 2026-12-13 — one graph across two V73 chips: the X Elite's on an S23 Ultra

Measured by pktito-9950x in Samsung's Remote Test Lab on an S23 Ultra
(SM-S918U, SM8550, Android 16), the first SM8550 any of this has run on; its
own words for itself are `PKTITO_QNN_TARGET=43,73,8,1,0`. Android's pktito-c
deaf857 (as in the entry above) from adb's shell, QAIRT 2.51.0.260929's
`libQnnHtp.so`, V73 stub and skel, `--npu --encoder` with the whole model,
AliceBench's chapter 12 alone (772.3 s), two runs of each graph in turn. "Its
own" graph is compiled on the 9950X for `43,73,8,1,0` by the same deaf857; the
X Elite's is the catalog's `qnn-x1e80100` file, compiled for `60,73,8,1,1`.

| model | graph                                         | chapter 12, NPU | CPU   | NPU transcript |
| ----- | --------------------------------------------- | --------------- | ----- | -------------- |
| nano  | `...-nano-x1e80100.qnn` (`e28f2df8...`)       | 153.0×, 137.7×  | 24.2× | `806e5a9bad92` |
| nano  | its own, SM8550                               | 143.2×, 139.3×  |       | `806e5a9bad92` |
| Ultra | `parakeet-ultra-x1e80100.qnn` (`0fc4e9a3...`) | 129.0×, 122.5×  | 19.5× | `53632840bab6` |
| Ultra | its own, SM8550                               | 131.3×, 124.3×  |       | `53632840bab6` |

The X Elite's graph opens on the SM8550, though it was compiled for another
chip number and a signed PD the phone does not report, and gives its own
graph's transcript to the byte at its own graph's speed, for both models.
Against the CPU's words: nano 0 of 2,172, Ultra 1 of 2,170. Ultra's NPU
transcript here is also the S26 Ultra's (V81, above), `53632840bab6`; nano's
differs between V73 (`806e5a9bad92`) and V81 (`7903419cf69d`).

**A graph of the wrong Hexagon version is refused, not run.** The S24's
`...-nano-sm8650.qnn` (V75) on this V73 phone: `graphCreate failed (QNN error
1009)`, QNN having looked for `libQnnHtpPrepare.so` to compile again and not
found it; pktito-c ends 1 with nothing on stdout and the phone carries on.

With the V81 pair above that is two Hexagon versions on which a graph crosses
chips with the same bytes out (V81: nano, one direction; V73: nano and Ultra,
one direction). Still not tried: the 2B across chips, the reverse directions,
any V75 or V79 pair (Samsung's V75 and V79 phones are the S24's and S25's
chips), and a 7-series or 8s chip, whose VTCM may be smaller than the 8 MB
these graphs were compiled for.

## 2026-12-13 — the 2B across two V81 chips: the S26's graph on the X2 Elite

Measured by pktito-9950x at home on the X2 Elite (SC8480XP, V81, Windows 11
on Arm, awake), with Windows' pktito-c deaf857, `--npu --encoder` with the
whole model, AliceBench's chapter 12 alone (772.3 s), two runs of each graph
in turn.

| graph                                                        | chapter 12, NPU                | NPU transcript |
| ------------------------------------------------------------ | ------------------------------ | -------------- |
| the S26's `cohere-transcribe-2.0-sm8850.qnn` (`7d85e994...`) | 99.1× (7.80 s), 97.6× (7.91 s) | `37ee4a9de765` |
| its own, SC8480XP                                            | 94.3× (8.19 s), 98.0× (7.88 s) | `37ee4a9de765` |

The S26's graph gives the X2 Elite's own graph's transcript to the byte
(`fc /b`: no differences) at the same speed, and the same transcript the S26
Ultra gave with that graph the same morning. So the 2B, like nano, is one
transcript on both V81 chips. One chapter on one laptop, not an AliceBench
row.

Samsung's Remote Test Lab cannot give a second chip of V75 or V79: its US
Snapdragon phones are SM8650 for V75 (the S24 family, Fold6, Flip6) and
SM8750 for V79 (the S25 family, Fold7, Flip7), so a V75 or V79 pair needs a
phone of another maker. Still open there: the reverse V81 direction (the
SC8480XP's graph on an S26) and the 2B on V73 (the X Elite's graph on an
S23).

## 2026-12-13 — check.wav: what another chip of a Hexagon is held to

Peter decided that a Snapdragon the catalog has no graph for runs the NPU
graph of its Hexagon version in 1.0, as core/editions.c's ed_fit has
offered since 2026-11-08 (2: the same Hexagon, no more VTCM than the chip
has), with a check before the first run on each chip. The two pairs above
say the check can be exact: a graph gives the same transcript to the byte
on every chip of its version that runs it well.

`tools/qnn/check.wav` is the first 29.30 s of `tests/data/test.wav`
(468,800 samples, 16 kHz mono 16-bit; SHA-256 `38ff6d4c16f8...`), cut after
"If at all." so that it is one chunk to every model and ends between
words. A QNN edition's `check` in models.json is the SHA-256 of pktito-c's
plain output for it with that graph (`pktito-c --npu --encoder GRAPH -m
WHOLE.pkf tools/qnn/check.wav`), on the chip it was compiled for. On this
Mac's CPU, nano gives `09a80a0f31ce...` from pktito-c and from pktito-app's
`pktito-cli --txt` alike (byte for byte), so the apps can compute the same
hash from their own text.

## 2026-12-13 — the X Elite's 2B by default, with the display held on

Peter decided that the 2B's `qnn-x1e80100` edition is not a preview: one
reset, of a laptop driven over SSH with its screen off, is no reason to
keep every X Elite's 2B off its NPU. The entry of 2026-12-12 stands as
measured. What it found is a property of the V73 driver, not of snappy:
in Modern Standby the NPU runs about 4 times slower, and of the X Elite's
graphs only the 2B's chunk (468 ms awake) then passes the 2 s a call may
take. What was particular to the test was how the laptop came to be in
standby.

pktito-app now keeps the display on, besides the system, while an NPU
loads, checks and runs the encoder on Windows (its awake.rs,
`Awake::display`; pktito-cli does too, after `--npu`). The screen's idle
timeout, which is how Windows enters Modern Standby on its own, no longer
comes during a run. Closing the lid or pressing the power button during a
run still does. For the 2B on the X Elite's NPU a run lasts about a
minute for each hour of audio. pktito-c holds nothing: it runs an NPU only
when given `--encoder`.

The same day pktito-9950x started a nano run on snappy over SSH as the
laptop went into standby. The laptop did not reset. QNN's load waited for
the wake and then failed: "Skel failed to process context binary", context
errors 5005 and 1002, then pktito-c's "graphFinalize failed (QNN error
1002): Waiting unloaded timeout! (over 2000 ms)". A load in standby reads
as a graph this chip cannot run. So pktito-app's preload after a download,
which can end with the screen off, leaves a graph that is yet to be
checked to the first transcription, which a person starts with the screen
on.

Windows's QNN gives 2147483647 for the SoC (snappy's X1E, the X2 Elite).
So on Windows no graph's chip is the device's to the letter. Every graph
there is fit 2 and checked before its first run: each Windows edition
needs its `check`.

## 2026-12-13 — check.wav is a 9.84 s pangram

`tools/qnn/check.wav` is now a clip Peter made with text-to-speech: 9.84 s,
16 kHz mono 16-bit, 314,958 bytes, SHA-256 `6eef2e1cc4dd...`, "The beige
hue on the waters of the Loch impressed all, including the French Queen,
before she heard that symphony again, just as young Arthur wanted." It
replaces the first 29.30 s of `tests/data/test.wav` above. pktito-app
carries it as LSC1, lossless, whose samples are the WAV's.

Every model gives the same plain output for it, with the same SHA-256
`86eeaf1816d3a0185c0ea6467cff0c1fd1dfd9918043a2b1dc3c9cf0dd7121ba`. On
the CPU, pktito-c 498782f gave it for nano, the 2B, Ultra and v2 on the
9950X (`avx512-vnni`; pktito-9950x), and 392db24 for nano and v2 on the
M4 Pro. On the X2 Elite's NPU, each model's `sc8480xp` graph gave it too
(pktito-9950x). The old clip gave nano and the 2B one value and Ultra and
v2 another. A check of a graph is against its own edition's value, so a
value shared by models is no loss. The other chips' values follow, two
runs each, from pktito-9950x.

Peter made the clip with ElevenLabs on a paid subscription, whose terms let
its output ship inside the apps and this repository.

## 2026-12-13 — the pangram's value on every QNN edition's own chip, and the X2 Elite's graph on an S26

Measured by pktito-9950x: `pktito-c --npu --encoder GRAPH -m WHOLE.pkf
check.wav | sha256sum`, pktito-c 498782f (Android NDK r30 and Windows on Arm
builds, QAIRT 2.51.0.260929's libraries), the pangram above, two runs of each
graph on the chip it was compiled for, each graph's file checked against the
catalog's SHA-256 first. All twenty-five gave
`86eeaf1816d3a0185c0ea6467cff0c1fd1dfd9918043a2b1dc3c9cf0dd7121ba`, both runs.

| edition      | device, and its `PKTITO_QNN_TARGET`                             | graphs                  |
| ------------ | --------------------------------------------------------------- | ----------------------- |
| qnn-sm8650   | S24 Ultra, Android, `57,75,8,1,0`                               | nano, 2B, Ultra, v2, v3 |
| qnn-sm8750   | S25 Ultra, Android, `69,79,8,1,0`                               | nano, 2B, Ultra, v2, v3 |
| qnn-sm8850   | Galaxy S26 (SM-S942U, Samsung's lab), Android 16, `87,81,8,1,0` | nano, 2B, Ultra, v2, v3 |
| qnn-x1e80100 | XPS Googlebook, Android, `60,73,8,1,1`                          | nano, 2B, Ultra, v2, v3 |
| qnn-sc8480xp | X2 Elite, Windows, `2147483647,81,8,1,1`                        | nano, 2B, Ultra, v2, v3 |

The 2B's `x1e80100` file, which the catalog offers to Windows alone, opens
and runs on the Googlebook's Android, so its value is from there. snappy
(X1E80100, Windows) reports `2147483647,73,8,1,1`.

**The reverse V81 direction.** On the lab's S26 (SM8850) the X2 Elite's
`cohere-transcribe-2.0-nano-sc8480xp.qnn`, compiled for `88,81,8,1,1`, gives
the pangram's value, and on AliceBench's chapter 12 (772.3 s) the S26's own
graph's transcript to the byte, `7903419cf69d`, which is also what the S26
Ultra and the X2 Elite gave above: 336.3× and 360.9× with the X2 Elite's
graph, 343.0× and 287.0× with its own, in that order, one after the other. So
nano crosses the two V81 chips both ways, with the same bytes and no speed
lost. Still not tried: the 2B on a V73 pair, any V75 or V79 pair.

**An NPU load in Modern Standby fails without a reset.** A nano run started
over ssh on snappy while it was in standby hung until the laptop was woken
(System event 507), then ended nonzero: `loadRemoteSymbols failed with err
4000`, context create from binary `err 5005` on each PD, and from pktito-c
`graphFinalize failed (QNN error 1002): Waiting unloaded timeout! (over 2000
ms)`. The boot time did not change.

**Samsung's Remote Test Lab, for the next run there.** Its monitor drops the
adb link on a shell line with command substitution in it (three drops, each
at such a line, none at `a; b; c`). A Fold8 Ultra on Android 17 (SM-F976U)
did not complete adb's handshake through the lab's bridge, so nothing is
measured on a Fold8. The link gives 1.6 to 3.6 MB/s.

The S26's own nano graph's two pangram runs were typed at the lab's
console after its link dropped the scripted ones: exit 0 and the value
both times, read off the console, the transcript not pulled from the
phone. The X2 Elite's five were run again with their outputs kept, two
runs each, after the first runs there were not recorded.

## 2026-12-14 — pktito is now Piquito (a note)

The project is Piquito from 1.0, and the library libpiquito: its header is
core/piquito.h, its archive libpiquito.a, its converter
tools/piquito-tools, and every environment variable's prefix `PIQUITO_`
(PKTITO_QNN_CACHE is PIQUITO_QNN_CACHE, and the other QNN variables
likewise). The records above keep the names they were written under. A
graph file keeps its magic, "pktito-qnn-graph 2" or "pktito-qnn-cohere 1",
which the graphs the app downloads carry.

## 2026-12-19 — GigaAM Multilingual v2 on the Hexagon NPU

### The phone and the tools

|            |                                                                                                                                             |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| phone      | Galaxy S24 Ultra (SM-S928U1, SM8650, Hexagon V75, 11 GB), Android 17, over adb on Wi-Fi; the four chips below for the graphs' runs          |
| toolchain  | QAIRT 2.51.0.260929; NDK r30's clang 21 (API 24); the graphs compiled on the 9950X (WSL, gcc 15.2) with `PIQUITO_QNN_TARGET=57,75,8,1,0`    |
| model      | gigaam-multilingual-v2.pkf (int8, 791.9 MB, `dbf74ea2...`), its float32 file, its slim file (17.0 MB, `cc3c87df...`); their reconversion    |
| per call   | `tests/gacheck --times --encoder` on the phone, eight 30.72 s calls after one untimed                                                       |
| code       | gigaam-qnn on gigaam-1.1 1ed4c5a; the graph code is a78fd2d's throughout (c08f136 on 3728f64 before the rebases, where forms were measured) |
| whole runs | `piquito-c -v --npu --encoder` on AliceBench (12 chapters, 10,731.4 s), the phone's CPU's run beside it                                     |
| accuracy   | tools/ane/gigaam_anecheck.py over docs/GIGAAM.md's 1,400 recordings, `--gacheck tools/qnn/gacheck_adb.py`                                   |

tools/qnn/gacheck_adb.py runs the harness's calls with `--encoder` on the
phone and its CPU calls on the 9950X, which gives the phone's CPU's bits
(every backend computes ref's): the 9950X's CPU over the 1,400 is the M4
Pro's to the byte (`cut -f2- | md5sum`, `dac5a841...`, piquito-mac's
reference for gigaam-1.1 at 3728f64).

### The graph

npu/qnn.c's `make_gigaam_graph` is tools/ane/gigaam_encoder.py's program
in QNN's ops, with its rewrites: the swish folded to u (sigmoid(u) - c1)
with c0 in the next matrix's bias, the rotation's rows reordered evens then
odds with 1/8 in q, the RMS norm of 3 res + x with its eps times 16, stack
1's frame pairs, the convolution module's mean as a product with
mask / its sum, and the FiLM as x + x gamma + beta. One length, 3072
feature frames (30.72 s), a shorter chunk padded and masked; the language
an input, `cond` [1][15872] (core/gigaam.c's vectors, as the Neural
Engine's program takes them), so one graph serves `auto` and the 21 tags.
The weights are the .pkf's int8 rows (FullyConnected, a scale a row), the
activations fp16. Five inputs (the features [1][3072][64][1], the masks at
10, 20 and 40 ms, `cond`) and one output, the encoder's [768][1024]. The
file's magic is "pktito-qnn-gigaam 1"; its cache key, the checkpoint and
conversion the model names (`source_sha256`, `converter`), so the slim
file opens the whole file's graph. A compile on the 9950X: 1.5 to 2 min
alone (4 to 6 with the machine shared), 5.4 to 5.75 GB peak, 800 MB.

### The sigmoids (tanh, kept)

Each gate (y sigmoid(g)) and each swish takes its sigmoid in one of three
forms (`PIQUITO_QNN_SIGMOID`, tanh by default; a graph's key names another),
the matrix before it scaled for the form so that a -1 or a half costs no op
of its own:

- exp: y / (1 + exp(-x)), the Neural Engine's form (tools/ane/CLIMB.md,
  2026-12-19), three ops a gate;
- native: the HTP's Sigmoid;
- tanh: (1 + tanh(x / 2)) / 2, a gate y + y tanh(x / 2) with att.o and the
  convolution's swish taking the 2 back, a swish h (1 - 2 c1 + tanh h)
  with h = u / 2.

Per 30.72 s call and the encoder's distance from the CPU's on five
recordings (FLEURS fr, kk and ru; ls200's 61-70968-0000, 4.6 s; cv-tk's
2.7 s Turkmen clip):

| graph                      | ms a call | fr    | kk    | ru    | 61-70968-0000 | tk 2.7 s |
| -------------------------- | --------- | ----- | ----- | ----- | ------------- | -------- |
| exp, -1 a multiply (first) | 369       | 2.22% | 2.05% | 2.24% | 3.84%         | 3.21%    |
| exp, -1 in the matrix      | 270       | 2.24% | 2.11% | 2.27% | 4.04%         | 3.86%    |
| native                     | 216       | 2.72% | 2.88% | 2.32% | 7.16%         | 16.47%   |
| **tanh**                   | **217**   | 2.71% | 2.46% | 2.24% | 2.70%         | 4.25%    |

The first graph's profile (`PIQUITO_QNN_PROFILE=1`): FullyConnected 24.6%
of the cycles, ElementWiseAdd 20.1, Mul 16.7, Exp 14.5, Divide 11.2,
Softmax 5.9. The HTP's own sigmoid is biased as Core ML's is: the short recordings, which the Neural
Engine's mix program took 17.2% from float64 on the Turkmen clip, go 7.2% and
16.5% from the CPU, and native is rejected. Its tanh shows no such bias
and costs what native does.

### The distance from the CPU, and from float32 (1,400 recordings)

gigaam_anecheck.py over the 1,400 (14,504 s; three are longer than 30.72 s
and ran on the CPU on both sides), against the CPU's int8 run, the Neural
Engine's exp program (tools/ane/CLIMB.md, 2026-12-19) beside them:

| encoder            | changed | WER (CPU 4.83%) | WER against the CPU's | dlogp (t)        | flips           | encoder, mean / worst |
| ------------------ | ------- | --------------- | --------------------- | ---------------- | --------------- | --------------------- |
| QNN, exp           | 34      | 4.85%           | 0.07%                 | -0.00089 (-10.9) | 1,185 / 457,555 | 2.27% / 14.00%        |
| **QNN, tanh**      | **49**  | **4.83%**       | **0.11%**             | -0.00051 (-8.0)  | 1,225 / 457,555 | 2.39% / 10.79%        |
| Neural Engine, exp | 41      | 4.85%           | 0.08%                 | -0.00053 (-9.0)  | 1,030 / 457,555 | 2.13% / 9.27%         |

And against float32 (4.86%):

|                    | WER   | WER against float32's | changed | dlogp (t)       | flips           |
| ------------------ | ----- | --------------------- | ------- | --------------- | --------------- |
| int8, the CPU      | 4.83% | 0.15%                 | 68      | -0.00165 (-9.4) | 2,116 / 457,588 |
| QNN, exp           | 4.85% | 0.16%                 | 67      | -0.00139 (-8.2) | 1,923 / 457,588 |
| QNN, tanh          | 4.83% | 0.15%                 | 70      | -0.00117 (-7.8) | 1,982 / 457,588 |
| Neural Engine, exp | 4.85% | 0.17%                 | 73      | -0.00115 (-7.0) | 1,851 / 457,588 |

The two forms are within each other's noise. exp changes 15 transcripts
fewer (34: 18 in punctuation or case alone; of the other 16, 3 nearer the
references, 8 farther and 5 level, 5 errors more); tanh is nearer by dlogp
(-0.00051 against -0.00089), by WER (the CPU's own against 4.85%) and on
its worst recording (10.79% against 14.00%, a Turkmen clip of cv-tk, 108
encoder frames). Against float32 each is as far as the CPU's int8. At 217
ms a call against 270, tanh is the default.

Of tanh's 49 changed transcripts, 24 differ in punctuation or case alone;
of the other 25, 6 are nearer the references, 11 farther and 8 level, 2
errors more in 25,441 words. Every set's WER is within 0.24 points of the
CPU's (fleurs-tg_tj 9.25% to 9.49%, cv-tk 14.06% to 13.84%). The
farthest recordings are the shortest, as on the Neural Engine: ls200's 7176-92135-0028 (84 encoder frames, 3.4 s) 10.79%, two of
cv-ba's Bashkir clips (80 and 120) 9.72% and 7.16%.

### Stability

Each graph's two runs over the 1,400 gave the same tokens on every
recording. AliceBench's transcript is the same bytes in each of five runs
whose output was kept (`7e3557bf...`, two calls in flight each; below),
and after 76d2dad's retry in each of six with one call at a time and with
two (`25af6ca8...`).

### The slim file

`tests/gacheck --encoder` with the slim file gives the whole file's lines
byte for byte on the 1,397 recordings of 30.72 s or less, from the same
graph. The other three (32.5, 34.6 and 40.0 s) it refuses, having no CPU
encoder for a chunk longer than the graph takes, as on the Neural Engine
(docs/GIGAAM.md, "The slim file for the NPU editions").

### Whole runs

AliceBench, the phone otherwise idle, 8 threads (neon-i8mm), two calls in
flight (below); the CPU's row is the run piquito-mac's GigaAM figures
quote (2026-12-19, the gigaam branch before 3728f64):

| encoder              | seconds          | real time      | words from the CPU's  |
| -------------------- | ---------------- | -------------- | --------------------- |
| CPU                  | 778.37           | 13.8x          | -                     |
| NPU, phone cool      | 106.34           | 100.9x         | 108 of 26,978 (0.40%) |
| NPU, phone warm      | 109.1 to 121.7   | 98.3x to 88.2x | the same bytes        |
| NPU at d9dd135, warm | 118.47 to 119.62 | 90.6x to 89.7x | 108 of 26,985 (0.40%) |

The NPU runs AliceBench 7.3 times faster than the CPU cool, 6.5 times
warm, after hours of runs; a run waits on it: chapter 1 (640.5 s) took
6.13 s, of which about 25 calls of 217 ms are 5.4 s. Of the 108 words, most
are punctuation and capitals ("Why? There's" to "Why, there's"), and the
rest go both ways ("librix.org" to "li b r i v o x dot org", "had" to
"could"). A 30.72 s call costs as much for a short chunk as for a full
one; a second length would take short chunks and last ones, and is not
built. At 76d2dad, whose retry starts a re-heard stretch with a word
(f498953), the CPU's transcript and the NPU's each change by the same 14
words (`on.Found` to `on. Found`) and stay 108 words apart.

### Two calls in flight (kept)

core/asr.c's `ga_qnn_chunks` runs chunk i + 1's call on a thread of its
own beside chunk i's search on this one, as `ga_ane_chunks` does on the
Neural Engine (13% on long300 there); `PIQUITO_QNN_INFLIGHT=1` runs one
call at a time. On AliceBench at d9dd135's code, the phone at 69 to 76
degrees, alternating:

| round | one at a time    | two in flight, a thread a call | two in flight, one thread for every call |
| ----- | ---------------- | ------------------------------ | ---------------------------------------- |
| 1     | 157.11 s (68.3x) | 118.47 s (90.6x)               | 118.86 s (90.3x)                         |
| 2     | 160.23 s (67.0x) | 119.62 s (89.7x)               | 119.62 s (89.7x)                         |

Two in flight take a quarter off a run, and the six transcripts are the
same bytes (`25af6ca8...`); `piquito-c --json` with one call and with two
is the same on test.wav and chapter 12, with the whole file and the slim
one. A thread a call is kept: one thread for every call, written because
FastRPC makes a DSP thread for each calling thread on its first call, gave
the same times.

The first comparisons said otherwise, and were wrong: the variable was
not in core/env.c's table, so pk_env_int gave its default of 2 whatever
was set, and "one at a time" ran two in flight as well (119.60 and 121.69
s against 121.07 and 121.37; with one thread for every call, 109.13 and
114.99 against 113.89 and 116.67). The overlap was taken out on that, and
the tree without it then measured 24% slower than the binary with it
(AliceBench 141.28 s against 114.24, chapter 1 8.4 s against 6.3, the same
graph to the byte past its header and the same calls' times in
tests/gacheck), which a bisect between 3728f64 and 76d2dad traced to the
overlap alone. PIQUITO_QNN_INFLIGHT is registered now (1 or 2; 3 is
refused with its description), and the table above is with it.

### The five graphs

The model was reconverted the same day (`ae202805...`, its slim file
`9da9e4b4...`): the converter's name and a card in its metadata, every
tensor, param and the vocabulary the file's before to the byte. A graph's
key names the converter, so the graphs are compiled from the new file, by
build/x86-qnn's tests/gacheck at 0be2530's code (built before the rebase
onto 1ed4c5a as 7415363, which their headers' made names) with
PIQUITO_VERSION "1.1.0-beta.1" (the new file needs 1.1.0; feat/ranking's version, applied
to the build alone), `PIQUITO_QNN_TARGET`, three at a time on the 9950X:

| file                                | target      | compile, peak | bytes       | SHA-256                                                            |
| ----------------------------------- | ----------- | ------------- | ----------- | ------------------------------------------------------------------ |
| gigaam-multilingual-v2-sm8650.qnn   | 57,75,8,1,0 | 1:37, 5.40 GB | 800,047,720 | `5510621e80235ecaaaf4037ec73c31a24f041f1e81bcd6e0b18bb568aeb4f4d5` |
| gigaam-multilingual-v2-sm8750.qnn   | 69,79,8,1,0 | 1:44, 5.54 GB | 801,337,960 | `d11b017b0a10c3c8763ce0f9cdcf6956b313badd2fbdf32ca7ce974f8f23655b` |
| gigaam-multilingual-v2-sm8850.qnn   | 87,81,8,1,0 | 1:55, 5.75 GB | 803,451,496 | `694cb7cc1f2a98b645122ac33cbb437d1177fbf407079438aa4a1c22c01ee0e9` |
| gigaam-multilingual-v2-x1e80100.qnn | 60,73,8,1,1 | 1:31, 5.36 GB | 800,068,200 | `149490f37eed28eb6193749d50637cd54f616b3dfa673078cac25894485de70e` |
| gigaam-multilingual-v2-sc8480xp.qnn | 88,81,8,1,1 | 1:47, 5.64 GB | 803,451,496 | `bc6515ebbd54886149ea73787c2029d060472a94c3dad7a6f0bb8dac0d8c8039` |

Each graph's binary, past its 616-byte header, is the one compiled from
the earlier file at ac3a6cc (3ae6086 before the rebases) to the byte, so
the runs below with those graphs are these graphs' (the earlier compiles
took 4:09 to 5:45 a graph,
the 9950X shared with 14 stray headless Chromes). On the S24 the new
sm8650 graph with the new file gives the 1,400's lines of the measured
tanh graph byte for byte (`cut -f2- | md5sum`, `5270e349...`), and with
the new slim file the 1,397's of the earlier slim run. The earlier graph
with the new file is refused by its key ("kept: not a graph of this model
and chip to write over"); with the whole file the CLI then compiles its
own on the phone, in 158 s there, and leaves the old file as it was.

### Four chips

The graphs on their chips, each with the whole file: the five
recordings' distance from the CPU, a 30.72 s call (tests/gacheck
--times, eight after one untimed), and AliceBench with two calls in
flight (two runs), one at a time, and on the CPU, the binaries of
796ea7f (Android) and 0be2530 (Windows, llvm-mingw 20260922), built before
the rebase onto 1ed4c5a, whose allocator changes nothing off Windows:

| chip            | device                       | fr    | kk    | ru    | 61-70968-0000 | tk 2.7 s | ms a call | NPU, two in flight | one at a time | CPU   | NPU / CPU | words from the CPU's |
| --------------- | ---------------------------- | ----- | ----- | ----- | ------------- | -------- | --------- | ------------------ | ------------- | ----- | --------- | -------------------- |
| SM8650, V75     | Galaxy S24 Ultra, Android 17 | 2.71% | 2.46% | 2.24% | 2.70%         | 4.25%    | 217.7     | 100.4x (cool)      | (above)       | 13.8x | 7.3       | 108 (0.40%)          |
| SM8750, V79     | Galaxy S25 Ultra, Android 17 | 2.80% | 2.43% | 2.23% | 2.74%         | 4.36%    | 171.0     | 131.6x, 123.4x     | 93.5x         | 17.4x | 7.6       | 115 (0.43%)          |
| X1E-78-100, V73 | snappy, Windows 11 on Arm    | 2.72% | 2.44% | 2.21% | 2.66%         | 4.09%    | 343.9     | 77.0x, 77.2x       | 72.6x         | 41.2x | 1.9       | 105 (0.39%)          |
| X2E-84-100, V81 | x2elite, Windows 11 on Arm   | 2.80% | 2.43% | 2.23% | 2.74%         | 4.36%    | 157.8     | 169.4x, 166.7x     | 151.1x        | 34.9x | 4.8       | 115 (0.43%)          |

The phones on 8 threads, the laptops on 12; the laptops from their
unlocked desktop sessions by a scheduled task holding the display awake
(Modern Standby throttles or stops their NPUs), the task deleted after.
Each chip's NPU transcripts are the same bytes run to run, and the S25's
and the X2 Elite's are one another's to the byte (V79 and V81,
`c87c3abe...`), as their five distances are to every digit printed. The
S24's is 42 words from theirs, the X Elite's 35, and the S24's and the X
Elite's 41 from each other. The CPU's transcript is the
same bytes on the S25, both laptops and the 9950X (`c6113b1f...`). The
X2 Elite's CPU run took neon-sve, which its start-up timing chose there
(its NPU runs took neon-i8mm but the last), and came out slower than the
X Elite's CPU. The S26's SM8850 graph has not run on its chip.

### Checks

`make check-c` (the 9950X, default build; tests/envcheck.sh its first
step), `make adb` with `QNN=1`
(tests/check-c.sh on the S24, after its check folder's stale Cohere nano
and Parakeet Ultra were replaced with the catalog's), `make check-sanitize`
with `QNN=1`, and examples/check.sh on the S24 with the sm8650 graph as
`ENCODER` and the whole file and the slim file as `MODEL` pass.
tests/pkfcheck holds GigaAM's graph header (docs/MEMORY_SAFETY.md) on the
tiny GigaAM model: 24,198 cases.

### Not done

The S26's graph on its chip; `qnn-*` editions in models.json; a second
length; the HTP profile of the tanh graph.

## 2026-12-19 — GigaAM's graphs in the catalog

models.json has GigaAM's `qnn-sm8650`, `qnn-sm8750`, `qnn-sm8850` and
`qnn-sc8480xp` editions, laid out as Ultra's and nano's: each the slim
file (`gigaam-multilingual-v2-slim.pkf`, 17,009,668 bytes, `9da9e4b4...`)
and the chip's graph of the entry above, with its bytes and SHA-256.

Their check is `05373fadff10b08f78625c5e0d6133470c3d91205f1508f14dc815d71d635080`,
GigaAM's transcript of tools/qnn/check.wav (`6eef2e1c...`), which is the
CPU's to the byte. GigaAM writes the pangram its own way ("the loch", "the
French queen"), not as Parakeet and Cohere do (`86eeaf18...`). It was
measured on the 9950X's side with `piquito-c -v --npu --encoder GRAPH -m
WHOLE.pkf tools/qnn/check.wav | sha256sum` (the 2026-12-13 form), with
the whole file `ae202805...` and the graphs above, three runs each, on
the S24 (V75), the S25 (V79) and the X2 Elite (V81), `-v` showing the
Hexagon encoder in every run. The slim file gives the same hash on each.

The `sm8850` edition carries that check without a run on an S26. nano's
and Ultra's sm8850 checks were measured on a lab S26 on 2026-12-13;
GigaAM's is the first that was not. V75, V79 and V81 give the same bytes
here, and on 2026-12-13 a V81 graph matched on the S26. Its note says it
has not run there, and a wrong check would send an S26 to the CPU's
edition, not to a wrong transcript.

The `x1e80100` graph is held back until its check.wav run on snappy (the
laptop slept mid-transfer). Until then an X Elite runs GigaAM on its CPU.

GigaAM's npu-qnn speed is 77.0x, the X Elite's AliceBench with two calls
in flight, the slowest of the four chips above. That is 3 bolts, so
ed_best gives GigaAM Russian and Romanian where a QNN edition runs it,
and GigaAM's CIS languages 3 bolts there (tests/best.tsv,
tests/bolts.tsv).

## 2026-12-19 — GigaAM's X Elite graph in the catalog

`qnn-x1e80100` joins GigaAM's editions with the same check as the other
four, `05373fad...`. It was measured on snappy (X1E-78-100) in the
2026-12-13 form: two runs with the whole file and one with the slim file,
`-v` showing the Hexagon encoder in each, after certutil confirmed the
graph (`149490f3...`), the whole file (`ae202805...`) and the slim file
(`9da9e4b4...`). An X Elite now runs GigaAM on its NPU, and ed_best gives
it Russian and Romanian there, and GigaAM's CIS languages 3 bolts
(tests/best.tsv, tests/bolts.tsv).

## 2026-12-20 — one call at a time on a graph: GigaAM's retries beside the call in flight

`ga_qnn_chunks` (two calls in flight, above) sends chunk i + 1's call on a
thread of its own and then runs chunk i's `each`, whose retries of dropped
speech encode on this thread (`pk_retry_run`, `pk_gigaam_run`,
`pk_qnn_encode_cond`) on the same `pk_qnn`: one graph, one set of client
buffers, one clock vote. Two calls at once could write each other's
inputs and read each other's frames (found in review of libpiquito PR
#11). Cohere's retry joins its pool first (`pk_retry_run`); the Neural
Engine's synchronous calls have a slot of their own (`PK_ANE_SLOTS - 1`);
Parakeet's QNN path keeps no call in flight. Now `pk_qnn` holds a mutex
across each encode (copy in, `graphExecute`, copy out), so a retry waits
only for the call out.

On x2elite (X2 Elite, the sc8480xp graph, Windows on Arm), a 10-minute
recording from an internal set of everyday recordings, whose retries take
five of its chunks, `--language en`:

| build             | runs                             | transcript | time        |
| ----------------- | -------------------------------- | ---------- | ----------- |
| 12-19's, no mutex | 5 two in flight, 2 one at a time | one, all 7 | 4.98 s      |
| 608fc62 + mutex   | 5 two in flight                  | one, all 5 | 4.83–4.93 s |
| 608fc62 + mutex   | 2 `PIQUITO_QNN_INFLIGHT=1`       | the same   | 5.42–5.45 s |

The race did not show before: by the time a retry starts, the call out
has read its inputs, and QNN runs a second `graphExecute` after the
first, which leaves only the copy of its frames to collide with. The two
builds differ by one line (a retried "Yep" the newer one keeps), from the
retry's changes between them, not the mutex. Built by llvm-mingw 20260922
(clang 23.1.2) with QAIRT 2.51.0.260929 on the 9950X, 0 warnings;
npu/qnn.o compiles with NDK r30, QNN=1, 0 warnings.

## 2026-12-22 — Haas-ja-v1.5 (`haas-tdt`) on Hexagon V81 (`X2E-84-100`) and Hexagon V73 (`X1E-78-100`)

### Residual stream scale `16.0f` for `xscaling = 32` (`npu/qnn.c`, kept)

Haas-ja-v1.5 (`haas-tdt`) shares Parakeet TDT 0.6B's 24-layer FastConformer
encoder (`d_model = 1024, n_heads = 8, ff_dim = 4096, conv_kernel = 9`), with
`xscaling = sqrt(1024) = 32` folded offline into `sub.out.{w,b}`. In
`npu/qnn.c`'s `make_graph()`, carrying the residual stream divided by
`scale = (m->kda && m->kda->xscaling) ? 16.0f : PK_QNN_SCALE` (`16.0f` for Haas
vs `8.0f` for Parakeet, matching `tools/ane/encoder.py`'s `--scale 16.0`) keeps
early-layer residual variance sums inside HTP fp16 without losing `ln_eps *
c.s * c.s = 3.90625e-8` precision. No other change to `npu/qnn.c` is needed.

- Built natively on Windows 11 ARM64 (`x2elite.local`) with `llvm-mingw-20261117`
  (`clang 23.1.6`) against QAIRT `2.51.0.260929`, `QNN=1 VULKAN=1`, **0 warnings**.
- `make ANE=1 QNN=1 check-sanitize` on macOS M4 Pro: **`34,734` cases** on
  `tests/data/tiny-haas.pkf` (`1,004` QNN graph header cases + slim model
  validation), 100% clean under ASan and UBSan.
- `kcheck.exe tests\data\tiny-haas.pkf`: `3,502` cases, **every one `ref`'s
  bits** across all 5 ARM backends (`neon-sve` .. `neon`) on `x2elite` and all 4
  supported backends (`neon-i8mm` .. `neon`, `neon-sve` skipped cleanly) on
  `snappy`.

### Two Snapdragon laptops (Hexagon V81 and Hexagon V73)

Graphs compiled on-device (`QnnHtpPrepare.dll` 2.51.0.260929) and benchmarked
from each laptop's unlocked desktop session on AC power (`SetThreadExecutionState`
holding display & system awake), comparing `haas-ja-v1.5.pkf` (626.4 MB) and
`haas-ja-v1.5-slim.pkf` (14.07 MB, `14,067,268` bytes):

| Chip & Device                                        | Graph File & Bytes                            | `PIQUITO_QNN_CHECK=1` Cosine (`ja_bench60.wav`, 3 chunks) | Clip                     | CPU (`12` threads, `neon-i8mm`) | Hexagon NPU (`whole`) | Hexagon NPU (`slim` 14.1 MB) | NPU / CPU |
| ---------------------------------------------------- | --------------------------------------------- | --------------------------------------------------------- | ------------------------ | ------------------------------: | --------------------: | ---------------------------: | --------: |
| **X2E-84-100, Hexagon V81** (`x2elite`, Win11 ARM64) | `haas-ja-v1.5-sc8480xp.qnn` (`714,396,264` B) | mean `0.999879–0.999897`, worst `0.998451`, `0` NaN       | `ja_bench60.wav` (60 s)  |                0.375 s (160.1x) |  **0.246 s (243.6x)** |         **0.248 s (242.2x)** | **1.52x** |
| **X2E-84-100, Hexagon V81** (`x2elite`, Win11 ARM64) | `haas-ja-v1.5-sc8480xp.qnn` (`714,396,264` B) | (compiled + checked in `78.2 s`)                          | `ja_long600.wav` (600 s) |                5.467 s (109.7x) |  **1.903 s (315.3x)** |         **1.935 s (310.1x)** | **2.87x** |
| **X1E-78-100, Hexagon V73** (`snappy`, Win11 ARM64)  | `haas-ja-v1.5-x1e80100.qnn` (`714,510,952` B) | mean `0.999881–0.999890`, worst `0.998498`, `0` NaN       | `ja_bench60.wav` (60 s)  |                0.382 s (157.2x) |      0.501 s (119.8x) |             0.504 s (119.0x) |     0.76x |
| **X1E-78-100, Hexagon V73** (`snappy`, Win11 ARM64)  | `haas-ja-v1.5-x1e80100.qnn` (`714,510,952` B) | —                                                         | `ja_long600.wav` (600 s) |                3.952 s (151.8x) |  **3.858 s (155.5x)** |         **3.846 s (156.0x)** | **1.03x** |

- **Cross-chip determinism:** On `ja_bench60.wav`, Hexagon V81 (`x2elite`) and
  Hexagon V73 (`snappy`) produced the **exact same raw `--json` SHA-256 to the
  byte** (`3e586d21aa021ce4` whole, `0d04cdced1205a04` slim, `b2302490fc51c123`
  with model digest stripped), and both matched the CPU's Japanese transcript
  character-for-character (`400` characters). Whole and slim files also match
  byte-for-byte in `--clean` mode on each chip.
- **V81 over V73 scaling:** Hexagon V81 (`80 TOPS`) runs `2.02x–2.03x` faster
  than Hexagon V73 (`45 TOPS`) on both `ja_bench60.wav` (`243.6x` vs `119.8x`)
  and `ja_long600.wav` (`315.3x` vs `155.5x`), and beats `x2elite`'s sustained
  12-core CPU throughput on 10-minute audio by **2.87x** (`1.903 s` vs
  `5.467 s`). **KEPT.**
