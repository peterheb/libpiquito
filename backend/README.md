# backend

Each folder here is one CPU backend: the arithmetic every model runs on
(`kernels.h`), written for one instruction set. They all compute the same
bits as `ref`, so the backend in use changes how fast a transcript comes
out, never what it says (`tests/kcheck` holds each one to `ref` bit for
bit).

A build includes every backend of its CPU family that its compiler can
make, and when it runs, the CPU picks one (`kernels.c`). That's why one
binary serves a whole family: built on an Alder Lake it runs on a Zen 4,
and built on a Pi 5 it runs on a Pi 3. `piquito-c info` names the backend
in use, and `PIQUITO_KERNELS=<name>` runs another one the build has, to
compare.

Work sent to a GPU or an NPU doesn't use these backends. That code is in
`gpu/` (CUDA and Vulkan: the encoders, the diarizer, and Cohere's decoder
on CUDA) and `npu/` (Core ML's Neural Engine and Qualcomm's QNN: the
encoders). Whatever stays on the CPU still runs here.

## The backends

The last column names machines each backend has been measured on, where
the library picked it. It isn't a complete list: any CPU with the features
in the middle column can run that backend.

**x86-64**

| Backend       | The CPU needs                                              | Picked on, as measured                                                                                                      |
| ------------- | ---------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `avx2`        | AVX2 and FMA (Intel since Haswell, AMD since Zen)          | AMD Ryzen 7 PRO 4750G (Zen 2), Ryzen 7 7730U (Zen 3), Ryzen 7 7735HS (Zen 3+)                                               |
| `avx2-vnni`   | AVX2, FMA and AVX-VNNI (Intel since Alder Lake, AMD Zen 5) | Intel Core i9-12900HK (Alder Lake), Core 3 304 (Wildcat Lake)                                                               |
| `avx512-vnni` | AVX2, FMA, AVX-512F, AVX512-VNNI and AVX512-VL             | Intel Core i7-1185G7 (Tiger Lake); AMD Ryzen 7 PRO 8840HS (Zen 4), Ryzen 9 9950X, Ryzen AI 9 365, Ryzen AI Max+ 395 (Zen 5) |
| `amx-int8`    | `avx512-vnni`'s, AMX-TILE and AMX-INT8                     | Intel Xeon 8488C (Sapphire Rapids), Xeon 6975P-C (Granite Rapids), on AWS                                                   |

Zen 5 has both AVX-VNNI and AVX512-VNNI, and runs `avx512-vnni`, the
faster of the two.

**Arm (AArch64)**

| Backend       | The CPU needs                                                             | Picked on, as measured                                                                           |
| ------------- | ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `neon`        | ARMv8.0 (NEON is part of AArch64)                                         | Raspberry Pi 3B+ (Cortex-A53)                                                                    |
| `neon-dp`     | the dot product (ARMv8.2)                                                 | Apple M1 (iPad Pro)                                                                              |
| `neon-dp-a76` | the dot product, where it's faster                                        | Raspberry Pi 5, Snapdragon 7c (Cortex-A76), AWS Graviton2 (Neoverse N1)                          |
| `neon-i8mm`   | the dot product and I8MM, where it's faster                               | Snapdragon 8 Gen 3 (Galaxy S24 Ultra), Snapdragon 8 Elite (Galaxy S25 Ultra), Snapdragon X Elite |
| `neon-sve`    | the dot product, SVE, I8MM and SVE's I8MM                                 | NVIDIA GB10 (DGX Spark) and N1X, Snapdragon X2 Elite, AWS Graviton3 to 5 (Neoverse V1 to V3)     |
| `neon-sme`    | the dot product and SME2 at 512 bits, where it's faster (Apple's systems) | Apple M4, M4 Pro, M5 Ultra; iPhone 16e (A18)                                                     |

**Any CPU**

| Backend | The CPU needs | Picked on, as measured                        |
| ------- | ------------- | --------------------------------------------- |
| `ref`   | nothing       | none: every machine measured had a faster one |

`ref` is the definition of correct. Every build has it, and it runs where
nothing faster can, such as an x86-64 CPU without AVX2.

## How one is picked

`kernels.c` lists the backends fastest first, and the CPU gets the first
whose needs it meets. Three of them, marked "where it's faster", don't win
on every CPU that can run them, because they do the same work as the
backend after them in a way that suits some cores and not others:

- `neon-dp-a76` uses the same dot-product instruction as `neon-dp`, with
  the work laid out for the Cortex-A76's pipeline. On the Snapdragon 7c's
  A76 cores it takes about 9% less time than `neon-dp`; on other cores it
  takes more.
- `neon-i8mm` uses I8MM's matrix multiply instead of the dot product. It
  wins on the Galaxy S24's big cores, and loses on an Apple M4, which has
  I8MM too.
- `neon-sme` uses SME2's matrix unit, which a whole cluster of cores
  shares instead of each core having its own, so whether it beats the dot
  product depends on the chip. It wins on every M4, M5 and A18 measured.

For those three, the library times each against the backends after it, on
the fastest cores, and runs whichever wins. The timing runs once a
process.

`neon-sme` is built only for Apple's systems, which report SME2 and its
vector length: the Makefile builds it on macOS, and the Piquito app for
macOS and iOS.

## How they differ

A transcription spends most of its time multiplying the model's int8
weights by int8 activations (`gemm_q8`). On an M4 Pro, the stages built on
that product take about four-fifths of Parakeet Ultra's time over an
11-minute chapter (`make PROFILE=1`), and Cohere's encoder, the same kind
of network, is 71% of nano's time and 86% of 2B's. That product is where
the backends differ. Each newer instruction set multiplies more bytes in
one instruction. On x86 the progression runs from AVX2's multiplies of
byte pairs to VNNI's four-byte dot product, at 256 and then 512 bits, to
AMX's 16 × 16 tiles. On Arm it runs from widening multiplies to the dot
product, then I8MM's small matrix multiply, and then SME2's outer product
into a tile. Each backend is written around the instruction its CPUs
have; the rest of a family's code is shared.

How much each backend gained, on which machines, and the attempts that
didn't pay off are in the families' dated records:
[`avx2/CLIMB.md`](avx2/CLIMB.md) for x86, and
[`neon/CLIMB.md`](neon/CLIMB.md) and [`neon-dp/CLIMB.md`](neon-dp/CLIMB.md)
for Arm.

## The files

Only `ref`, `avx2` and `neon` hold whole backends. Every other folder's
`kernels.c` is a few lines that include its family's file with a macro
set: `avx2/kernels.c` for x86, `neon/kernels.c` for Arm. Each is compiled
with its own instruction set (the Makefile's `ISA_<name>`). The family's
file says how its variants differ.
