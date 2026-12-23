# libpiquito
#
#   make                          ./piquito-c for this machine's family, every backend in it:
#                                 neon-sve, neon-i8mm, neon-dp-a76, neon-dp and neon on AArch64
#                                 (and neon-sme on macOS);
#                                 amx-int8, avx512-vnni, avx2-vnni and avx2 on x86-64; and ref.
#                                 The CPU picks one when it runs.
#   make BACKEND=<name>           that backend alone, with ref:
#                                 neon     ARMv8.0 NEON: Pi 3 and Zero 2 W (A53), Pi 4 (A72)
#                                 neon-dp  ARMv8.2 NEON + SDOT: Pi 5 (A76), RK3588, Apple M
#                                 neon-sve     and SVE + I8MM's SMMLA: the GB10 (X925, A725)
#                                 neon-i8mm    and I8MM's SMMLA, no SVE: Snapdragon 8, X
#                                 neon-dp-a76  neon-dp in the A76's tile: Pi 5, Graviton2
#                                 neon-sme     and SME2's SMOPA and FMOPA: the M4 Pro (macOS)
#                                 avx2     x86-64 AVX2 + FMA
#                                 avx2-vnni    and AVX-VNNI: Alder Lake and later, Zen 5
#                                 avx512-vnni  and AVX512-VNNI in zmm: Ice Lake, Zen 4 and 5
#                                 amx-int8     and AMX's int8 tiles: Sapphire and Granite Rapids
#                                 ref      scalar C, any host
#   PIQUITO_KERNELS=<name> ./piquito-c  runs that backend, of those built, to compare them
#   make libpiquito.a             the library alone (examples/transcribe.c uses it)
#   make shared                   the library as libpiquito.so (.dylib on macOS, .dll on
#                                 Windows), for other languages: examples/README.md
#   make models                   models/*.pkf from the checkpoints (Python with numpy)
#   make check                    the C half and, where it can run, the Python half
#   make check-c                  what needs only a compiler and a model: runs on any board
#   make check-sanitize           the two file parsers, and piquito-c down a pipe, under ASan and UBSan
#   make check-math               every float through exp, sigmoid, tanh and log
#   make check-ffi                the examples in other languages, where they are installed;
#                                 ENCODER=<an NPU's>, on it
#   make fuzz                     coverage-guided harnesses (Clang libFuzzer)
#   make fuzz-smoke               a short sanitizer-backed run of every harness
#   make remote HOST=pi           rsync, make, check-c and bench over ssh
#   make adb NDK=<ndk>            the same on an Android device over adb, cross-built here
#
# No dependency beyond the C library, libm and pthreads.

CC ?= cc

# The backends. A build holds every one of the machine's family that the
# compiler can make - neon-sve, neon-i8mm, neon-dp-a76, neon-dp and neon on AArch64; amx-int8,
# avx512-vnni, avx2-vnni and avx2 on x86-64 - each compiled with its own
# instruction set, and ref; the rest of the tree takes the family's
# baseline. Which runs is the CPU's to say, at run time
# (backend/kernels.c), so one binary serves its family: built on an Alder
# Lake it runs on a Zen 4, built on a Pi 5 on a Pi 3.
# BACKEND=<name> builds that one alone, with ref.
# The machine is the compiler's target where it names one: on Windows on
# Arm, MSYS2's shell runs as x86_64 under emulation, and its CLANGARM64
# clang makes aarch64.
UNAME_M := $(or $(firstword $(subst -, ,$(shell $(CC) -dumpmachine 2>/dev/null))),$(shell uname -m))
UNAME_S := $(shell uname -s)
ifneq ($(filter aarch64 arm64,$(UNAME_M)),)
  FAMILY := neon-sve neon-i8mm neon-dp-a76 neon-dp neon
  # neon-sme on macOS alone: its feature and its vector length are asked of
  # macOS (core/os.c), and it is measured on an M4 Pro and nowhere else yet
  ifeq ($(UNAME_S),Darwin)
    FAMILY := neon-sme $(FAMILY)
  endif
else ifneq ($(filter x86_64 amd64,$(UNAME_M)),)
  FAMILY := amx-int8 avx512-vnni avx2-vnni avx2
endif

# Each backend's instruction set, and tuning for the core the build is on
# where gcc can be told which: it resolves -mtune=native to nothing on an
# A53, so the core is read from /proc/cpuinfo. Tuning orders instructions;
# it adds none a CPU might lack. backend/avx2 makes avx2-vnni or
# avx512-vnni from what its compiler is told: AVX-VNNI's VEX VPDPBUSD in
# ymm, or AVX512-VNNI's in zmm.
CPU_PART := $(shell grep -m1 'CPU part' /proc/cpuinfo 2>/dev/null | awk '{print $$NF}')
TUNE_0xd03 := cortex-a53
TUNE_0xd08 := cortex-a72
TUNE_0xd0b := cortex-a76
TUNE := $(if $(TUNE_$(CPU_PART)),-mtune=$(TUNE_$(CPU_PART)))
ISA_neon := -march=armv8-a $(TUNE)
ifeq ($(UNAME_S),Darwin)
  ISA_neon-dp := -mcpu=apple-m1
  # neon-sme is neon-dp with SME2 for its int8 and float products
  # (arm_sme.h's SMOPA, FMOPA and ZA); its probe is a function that makes
  # ZA its own in streaming mode, which a compiler older than SME's
  # keywords cannot take
  ISA_neon-sme := -mcpu=apple-m1+sme2
else
  ISA_neon-dp := -march=armv8.2-a+dotprod $(TUNE)
endif
# neon-sve is neon-dp's C with an int8 loop of assembly that asks for SVE
# and I8MM itself (backend/neon/kernels.c, q8_mm4), so it takes neon-dp's
# flags: no compiler puts SVE into its other kernels. Its probe is that
# loop's kind of instruction, which an assembler older than I8MM (binutils
# 2.34) cannot take; such a build goes without it.
ISA_neon-sve := $(ISA_neon-dp)
# neon-i8mm is the same loop without its SVE instruction, for the cores with
# I8MM and no SVE; the same flags, and its probe NEON's SMMLA.
ISA_neon-i8mm := $(ISA_neon-dp)
# neon-dp-a76 is neon-dp with its int8 tile in assembly SDOT alone needs.
ISA_neon-dp-a76 := $(ISA_neon-dp)
ISA_avx2 := -mavx2 -mfma
ISA_avx2-vnni := -mavx2 -mfma -mavxvnni
ISA_avx512-vnni := -mavx2 -mfma -mavx512f -mavx512vnni -mavx512vl
ISA_amx-int8 := $(ISA_avx512-vnni) -mamx-tile -mamx-int8

PROBE := int x;
PROBE_neon-sve := void f(void) { __asm__(".arch_extension sve\n.arch_extension i8mm\nmovprfx z0, z1\nsmmla z0.s, z1.b, z2.b"); }
PROBE_neon-i8mm := void f(void) { __asm__(".arch_extension i8mm\nsmmla v0.4s, v1.16b, v2.16b"); }
PROBE_neon-sme := __arm_new("za") __arm_locally_streaming void f(void) { __asm__("smopa za0.s, p0/m, p0/m, z0.b, z1.b"); }
can_build = $(shell printf '%s\n' '$(or $(PROBE_$(1)),$(PROBE))' | $(CC) $(ISA_$(1)) -x c -c -o /dev/null - 2>/dev/null && echo $(1))
BACKENDS := $(filter-out ref,$(if $(BACKEND),$(BACKEND),$(foreach b,$(FAMILY),$(call can_build,$(b)))))

# -ffp-contract=off is not a style choice. Every backend computes ref's bits
# (backend/kernels.h), and that holds only if no compiler fuses a multiply
# and an add that the code wrote apart: a contraction gcc makes on one target
# and not another would round differently there. Fusion is spelt out, with
# fmaf, where it is meant. -fno-math-errno makes sqrtf and sqrt the CPU's
# square root, the same correctly rounded bits, rather than a call into
# libm for errno's sake: glibc 2.43's sqrtf is a GLIBC_2.43 symbol, and with
# it gone a build on Ubuntu 26.04 needs GLIBC_2.34 (check-c there, v2 and v3
# transcripts unchanged).
# Windows builds under MSYS2 (UCRT64) or another MinGW-w64: pthreads from
# winpthreads, linked in, so that piquito-c.exe runs outside the shell it was
# built in with nothing beside it; and MinGW's own printf, since a
# toolchain on the old msvcrt runtime has none that knows %zu (UCRT's does,
# and its output is the same bytes either way: check-c on the Core 3 304).
# shell32 is a system DLL, for CommandLineToArgvW: the CLI's arguments as
# UTF-8 (core/cli.c, utf8_args). gcc and clang for MinGW link it by
# default; it is named so that no toolchain has to.
ifeq ($(UNAME_S),Darwin)
  PLATFLAGS := -D_DARWIN_C_SOURCE
else ifneq ($(filter MINGW% MSYS% UCRT% CLANG%,$(UNAME_S)),)
  PLATFLAGS := -D_WIN32_WINNT=0x0A00 -D__USE_MINGW_ANSI_STDIO=1
  PLATLIBS := -static -lshell32
else
  PLATFLAGS := -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L
endif
# Android's C library, bionic, holds pthreads itself and has no libpthread
# to link; the NDK's clang names its target (-dumpmachine) as Android.
ifneq ($(findstring android,$(shell $(CC) -dumpmachine 2>/dev/null)),)
  PTHREAD :=
else
  PTHREAD := -lpthread
endif
OPT     ?= -O3
CFLAGS  ?= $(OPT) $(TUNE) -std=c11 -ffp-contract=off -fno-math-errno -Wall -Wextra -Wpedantic
LDLIBS  ?= -lm $(PTHREAD) $(PLATLIBS)

# make PROFILE=1: `piquito-c bench` also prints what each stage costs. Timing a
# stage at a time costs a little; quote bench without it.
ifeq ($(PROFILE),1)
  CFLAGS += -DPK_PROFILE
endif

INC := -Icore -Ibackend -Inpu -Igpu
LIB_SRC := core/model.c core/env.c core/os.c core/pool.c core/passes.c core/mel.c core/encoder.c core/diar.c core/speakers.c core/hold.c core/decoder.c \
           core/tokens.c core/asr.c core/transcribe.c core/vad.c core/segment.c core/wav.c core/resample.c core/captions.c core/sentences.c \
           core/language.c core/marks.c core/embed.c core/voices.c gpu/gpu.c \
           core/cohere.c core/cohere_encoder.c core/cohere_decoder.c core/cohere_align.c \
           core/qwen.c core/qwen_encoder.c core/qwen_decoder.c core/qwen_text.c core/gigaam.c \
           core/probe.c
BACK_OBJ := $(foreach b,$(BACKENDS) ref,backend/$(b)/kernels.o) backend/kernels.o
LIB_OBJ := $(LIB_SRC:.c=.o) $(BACK_OBJ)
HAVE := $(foreach b,$(BACKENDS),-DPK_HAVE_$(subst -,_,$(b)))
$(foreach b,$(BACKENDS),$(eval backend/$(b)/kernels.o backend/$(b)/kernels.pic.o: CFLAGS += $(ISA_$(b))))
backend/kernels.o backend/kernels.pic.o: CFLAGS += $(HAVE)

# make ANE=1 (macOS 15 or later): the encoder on the Neural Engine through
# Core ML, for a transcriber given a compiled model (--npu, --encoder, pk_asr_use_encoder):
# npu/ane.h, tools/ane/encoder.py
ifeq ($(ANE),1)
  LIB_OBJ += npu/ane.o
  CFLAGS += -DPK_ANE
  LDLIBS += -framework CoreML -framework Foundation
endif
npu/ane.o: npu/ane.m npu/ane.h
	$(CC) $(CFLAGS) -fobjc-arc $(PLATFLAGS) $(INC) -c $< -o $@
npu/ane.pic.o: npu/ane.m npu/ane.h
	$(CC) $(CFLAGS) -fobjc-arc $(PIC) $(PLATFLAGS) $(INC) -c $< -o $@

# make QNN=1 QNN_SDK=<Qualcomm's AI Runtime SDK> (Android or Windows on a
# Snapdragon): the encoder on the Hexagon NPU through QNN, for a
# transcriber given a graph (--npu, --encoder, pk_asr_use_encoder) or asked to
# build one (--npu with none beside the model, pk_asr_use_qnn): npu/qnn.h. QNN's libraries are loaded at
# run time, so only npu/qnn.o sees the SDK's headers, and the SDK's own
# files (Qualcomm's license: in an application, not on their own) stay out
# of this tree.
ifeq ($(QNN),1)
  LIB_OBJ += npu/qnn.o
  CFLAGS += -DPK_QNN
  ifeq ($(filter MINGW% MSYS% UCRT% CLANG%,$(UNAME_S)),)
    LDLIBS += -ldl
  endif
  # the commit qnn.o is built from goes into each graph it writes (made),
  # "-dirty" where the tree has changes; qnn.o isn't made again for a new
  # commit alone, so a build that writes the app's graphs starts from make
  # clean
  QNN_COMMIT := $(shell git describe --always --dirty --exclude '*' 2>/dev/null)
endif
# with the SDK's headers, and for `make QNN=1 shared` its .pic.o too
QNN_CC = $(CC) $(filter-out -Wpedantic,$(CFLAGS)) $(PLATFLAGS) $(INC) -I$(QNN_SDK)/include/QNN \
         -DPK_COMMIT='"$(QNN_COMMIT)"' -MMD -MP
npu/qnn.o: npu/qnn.c
	$(QNN_CC) -c $< -o $@
npu/qnn.pic.o: npu/qnn.c
	$(QNN_CC) $(PIC) -c $< -o $@

# Opportunistic Vulkan GPU acceleration (gpu/): on by default on Linux and
# Windows, off by default on macOS (ANE + SME2) and Android cross-builds.
# Zero build-time Vulkan SDK dependencies (uses gpu/vk_min.h) and lazy runtime
# dlopen/LoadLibraryA loading. Override with VULKAN=0 or VULKAN=1. Off as
# well on a 32-bit target: gpu/vk_min.h's structs are Khronos's layouts on
# 64-bit targets only, and it refuses to compile elsewhere.
IS_ANDROID := $(findstring android,$(shell $(CC) -dumpmachine 2>/dev/null))
IS_64BIT := $(filter aarch64 arm64 x86_64 amd64,$(UNAME_M))
VULKAN ?= $(if $(or $(filter Darwin,$(UNAME_S)),$(IS_ANDROID),$(if $(IS_64BIT),,32)),0,1)
ifeq ($(VULKAN),1)
  LIB_OBJ += gpu/vk_device.o gpu/vk_parakeet.o gpu/vk_diar.o gpu/vk_cohere.o gpu/vk_qwen.o gpu/vk_gigaam.o
  CFLAGS  += -DPK_VULKAN
  ifeq ($(filter MINGW% MSYS% UCRT% CLANG% Darwin,$(UNAME_S)),)
    LDLIBS += -ldl
  endif
endif

# Opportunistic CUDA Driver API GPU acceleration (gpu/): on by default on 64-bit
# Linux and Windows, off on macOS, Android, and 32-bit targets. Zero build-time
# CUDA SDK dependencies (uses gpu/cu_min.h + LZ4-compressed PTX 7.0 in
# gpu/kernels_ptx.h) and lazy runtime dlopen("libcuda.so.1") / LoadLibraryExW
# of System32's nvcuda.dll.
CUDA ?= $(if $(or $(filter Darwin,$(UNAME_S)),$(IS_ANDROID),$(if $(IS_64BIT),,32)),0,1)
ifeq ($(CUDA),1)
  LIB_OBJ += gpu/cu_device.o gpu/cu_parakeet.o gpu/cu_diar.o gpu/cu_cohere.o gpu/cu_qwen.o gpu/cu_gigaam.o
  CFLAGS  += -DPK_CUDA
  ifeq ($(filter MINGW% MSYS% UCRT% CLANG% Darwin,$(UNAME_S)),)
    ifneq ($(VULKAN),1)
      LDLIBS += -ldl
    endif
  endif
endif

# Opportunistic Metal 4 GPU acceleration (gpu/): on by default on macOS arm64
# (Apple Silicon; auto-adopts Apple10+ GPUs with per-core Neural Accelerators
# via MetalPerformancePrimitives mpp::tensor_ops::matmul2d; older Apple9 GPUs
# stay on CPU/ANE unless forced with --gpu). Zero build-time Xcode Metal
# Toolchain dependency (MSL 4.0 kernels embedded in gpu/kernels_mtl.h and
# compiled at runtime). Override with METAL=0 or METAL=1.
HASH := \#
# A macOS SDK before 26's (Xcode 25 and earlier) has no Metal 4 to compile
# against: METAL is 0 there, as a backend the compiler cannot build is left out.
METAL_SDK = $(shell printf '%s\n' '$(HASH)import <Metal/Metal.h>' 'long x = MTLLanguageVersion4_0 + MTLGPUFamilyMetal4 + MTLGPUFamilyApple10;' | $(CC) -x objective-c -c -o /dev/null - 2>/dev/null && echo 1)
ifeq ($(origin METAL),undefined)
METAL := $(if $(and $(filter Darwin,$(UNAME_S)),$(filter arm64 aarch64,$(UNAME_M)),$(METAL_SDK)),1,0)
endif
ifeq ($(METAL),1)
  LIB_OBJ += gpu/mtl_device.o gpu/mtl_parakeet.o gpu/mtl_diar.o gpu/mtl_cohere.o gpu/mtl_qwen.o gpu/mtl_gigaam.o
  CFLAGS  += -DPK_METAL
  LDLIBS  += -framework Metal
  ifneq ($(ANE),1)
    LDLIBS += -framework Foundation
  endif
endif
gpu/%.o: gpu/%.m gpu/mtl_internal.h
	$(CC) $(CFLAGS) -fobjc-arc $(PLATFLAGS) $(INC) -MMD -MP -c $< -o $@
gpu/%.pic.o: gpu/%.m gpu/mtl_internal.h
	$(CC) $(CFLAGS) -fobjc-arc $(PIC) $(PLATFLAGS) $(INC) -MMD -MP -c $< -o $@

# The objects hold the options they were compiled with (-DPK_ANE, -DPK_QNN,
# -DPK_VULKAN, -DPK_CUDA, -DPK_METAL): build.opts names them, rewritten only when they change, so
# that a build with others compiles its objects again rather than link the
# last build's.
BUILD_OPTS := ANE=$(ANE) QNN=$(QNN) VULKAN=$(VULKAN) CUDA=$(CUDA) METAL=$(METAL)
build.opts: FORCE
	@[ "$$(cat $@ 2> /dev/null)" = "$(BUILD_OPTS)" ] || echo "$(BUILD_OPTS)" > $@
FORCE:

.DEFAULT_GOAL := piquito-c

# piquito-c's own beside the library: models.json's editions (core/editions.h)
piquito-c: core/cli.o core/editions.o core/catalog.o $(LIB_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

libpiquito.a: $(LIB_OBJ)
	$(AR) rcs $@ $^

# The library as a shared object, for a language that loads one: Python's
# ctypes, Node's koffi, C#'s P/Invoke (examples/README.md). Its objects are
# compiled again, beside the others as *.pic.o, so that ./piquito-c and
# libpiquito.a stay what they were: with -fPIC, which ELF needs and macOS has
# by default, and without it for a DLL, which Windows relocates as it loads
# and which takes in winpthreads as piquito-c.exe does. Every name in the
# library is pk_'s, so it exports them all, as libpiquito.a does; core/piquito.h,
# wav.h and resample.h say which are the interface. It runs level with
# ./piquito-c under gcc and clang on the 9950X, once the int8 products take
# their thread-local copies' addresses once a call (backend/avx2/kernels.c,
# zmm_xoff; CLIMB.md, 2026-10-27).
ifeq ($(UNAME_S),Darwin)
  SHLIB   := libpiquito.dylib
  SHFLAGS := -dynamiclib -install_name @rpath/$(SHLIB)
  PIC     := -fPIC
else ifneq ($(filter MINGW% MSYS% UCRT% CLANG%,$(UNAME_S)),)
  SHLIB   := libpiquito.dll
  SHFLAGS := -shared
else
  SHLIB   := libpiquito.so
  SHFLAGS := -shared
  PIC     := -fPIC
endif
SH_OBJ := $(LIB_OBJ:.o=.pic.o)

shared: $(SHLIB)
$(SHLIB): $(SH_OBJ)
	$(CC) $(CFLAGS) $(SHFLAGS) -o $@ $^ $(LDLIBS)

%.pic.o: %.c
	$(CC) $(CFLAGS) $(PIC) $(PLATFLAGS) $(INC) -MMD -MP -c $< -o $@

# The library from the outside: examples/transcribe.c is a page of it.
examples/transcribe: examples/transcribe.c libpiquito.a
	$(CC) $(CFLAGS) -Icore -o $@ examples/transcribe.c libpiquito.a $(LDLIBS)

%.o: %.c
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -MMD -MP -c $< -o $@

-include $(LIB_OBJ:.o=.d) $(SH_OBJ:.o=.d) core/cli.d core/editions.d core/catalog.d
$(LIB_OBJ) $(SH_OBJ) core/cli.o: build.opts

# ---------------------------------------------------------------- models ----

# The checkpoints, from HuggingFace, and Silero's VAD from its repository at
# v6.2.3; the converter needs Python with numpy and nothing else.
PYTHON ?= $(firstword $(wildcard .venv/bin/python) $(shell command -v python3))
SRC    ?= models/src
VAD    ?= $(SRC)/silero-vad/src/silero_vad/data/silero_vad.onnx
models: models/parakeet-tdt-0.6b-v2.pkf models/parakeet-tdt-0.6b-v3.pkf
models/parakeet-tdt-0.6b-v2.pkf: $(SRC)/parakeet-tdt-0.6b-v2/parakeet-tdt-0.6b-v2.nemo
models/parakeet-tdt-0.6b-v3.pkf: $(SRC)/parakeet-tdt-0.6b-v3/parakeet-tdt-0.6b-v3.nemo
models/%.pkf:
	$(PYTHON) tools/piquito-tools convert $< $(VAD) $@

# ---------------------------------------------------------------- tests ----

MODEL ?= models/parakeet-tdt-0.6b-v2.pkf
TINY  := tests/data/tiny.pkf
TINY_DIAR := tests/data/tiny-diar.pkf
TINY_EMBED := tests/data/tiny-embed.pkf
TINY_COHERE := tests/data/tiny-cohere.pkf
TINY_GIGAAM := tests/data/tiny-gigaam.pkf
TINY_HAAS := tests/data/tiny-haas.pkf
TESTS := tests/cocheck tests/gacheck tests/haascheck tests/kcheck tests/vkcheck tests/cucheck tests/mtlcheck tests/q8check tests/mathcheck tests/pkfcheck tests/wavcheck tests/capcheck tests/langcheck \
         tests/chunkcheck tests/pathcheck tests/transcheck tests/growcheck tests/holdcheck tests/gpucheck tests/sentcheck tests/streamcheck \
         tests/editioncheck tests/voicecheck tests/markcheck tests/poolcheck tests/lostcheck tests/probecheck
BENCHES := tests/q8bench tests/gemmbench tests/spinbench

# kcheck holds every backend of the build that this CPU can run to ref, bit
# for bit, in one binary.
tests/kcheck: tests/kcheck.c $(LIB_OBJ)
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/kcheck.c $(LIB_OBJ) $(LDLIBS)
tests/poolcheck: tests/poolcheck.c core/pool.o core/os.o
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/poolcheck.c core/pool.o core/os.o $(LDLIBS)
tests/vkcheck: tests/vkcheck.c $(LIB_OBJ)
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/vkcheck.c $(LIB_OBJ) $(LDLIBS)
tests/cucheck: tests/cucheck.c $(LIB_OBJ)
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/cucheck.c $(LIB_OBJ) $(LDLIBS)
tests/mtlcheck: tests/mtlcheck.c $(LIB_OBJ)
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/mtlcheck.c $(LIB_OBJ) $(LDLIBS)
# q8check the int8 product of each at its edges, every operand at a guard page
tests/q8check: tests/q8check.c $(BACK_OBJ) core/os.o
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/q8check.c $(BACK_OBJ) core/os.o $(LDLIBS)
tests/mathcheck: tests/mathcheck.c core/vmath.h
	$(CC) $(CFLAGS) $(INC) -o $@ tests/mathcheck.c $(LDLIBS)
tests/pkfcheck: tests/pkfcheck.c $(LIB_OBJ)
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/pkfcheck.c $(LIB_OBJ) $(LDLIBS)
tests/cocheck: tests/cocheck.c $(LIB_OBJ)
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/cocheck.c $(LIB_OBJ) $(LDLIBS)
tests/gacheck: tests/gacheck.c $(LIB_OBJ)
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/gacheck.c $(LIB_OBJ) $(LDLIBS)
# haascheck includes core/decoder.c itself, for its static parts
tests/haascheck: tests/haascheck.c core/decoder.c $(LIB_OBJ)
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/haascheck.c $(filter-out core/decoder.o,$(LIB_OBJ)) $(LDLIBS)
tests/chunkcheck: tests/chunkcheck.c $(LIB_OBJ)
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/chunkcheck.c $(LIB_OBJ) $(LDLIBS)
tests/growcheck: tests/growcheck.c $(LIB_OBJ)
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/growcheck.c $(LIB_OBJ) $(LDLIBS)

tests/voicecheck: tests/voicecheck.c $(LIB_OBJ)
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/voicecheck.c $(LIB_OBJ) $(LDLIBS)

tests/holdcheck: tests/holdcheck.c $(LIB_OBJ)
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/holdcheck.c $(LIB_OBJ) $(LDLIBS)
tests/gpucheck: tests/gpucheck.c $(LIB_OBJ)
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/gpucheck.c $(LIB_OBJ) $(LDLIBS)
tests/lostcheck: tests/lostcheck.c $(LIB_OBJ)
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/lostcheck.c $(LIB_OBJ) $(LDLIBS)

# held to transformers' Qwen3-ASR on what tools/qwen_golden.py wrote
tests/qwenscore: tests/qwenscore.c $(LIB_OBJ)
	$(CC) $(CFLAGS) $(INC) -o $@ tests/qwenscore.c $(LIB_OBJ) $(LDLIBS)
tests/qwencheck: tests/qwencheck.c $(LIB_OBJ)
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/qwencheck.c $(LIB_OBJ) $(LDLIBS)

# the engine on the tiny Qwen models under the sanitizers, ref's kernels
tests/qwencheck-san: tests/qwencheck.c $(LIB_SRC)
	$(CC) $(SAN) -std=c11 -ffp-contract=off -Wall -Wextra $(PLATFLAGS) $(INC) -o $@ \
	  tests/qwencheck.c $(LIB_SRC) backend/ref/kernels.c backend/kernels.c $(LDLIBS)
# and piquito-c under them, the tiny models through its whole Qwen path: the
# VAD's chunks, the aligner, the words' times fitted, and their speakers
tests/piquito-c-san: core/cli.c core/editions.c core/catalog.c $(LIB_SRC)
	$(CC) $(SAN) -std=c11 -ffp-contract=off -Wall -Wextra $(PLATFLAGS) $(INC) -o $@ \
	  core/cli.c core/editions.c core/catalog.c $(LIB_SRC) backend/ref/kernels.c backend/kernels.c $(LDLIBS)
QWEN_TINY := -m tests/data/qwen-tiny.pkf --align tests/data/qwen-tiny-fa.pkf
check-qwen: tests/qwencheck tests/qwencheck-san tests/piquito-c-san
	./tests/qwencheck -m
	./tests/qwencheck -t tests/data/qwen-tiny.pkf tests/data/qwen-tiny-fa.pkf tests/data/qwen-tiny-mix.pkf
	ASAN_OPTIONS=detect_leaks=0 ./tests/qwencheck-san -t tests/data/qwen-tiny.pkf tests/data/qwen-tiny-fa.pkf tests/data/qwen-tiny-mix.pkf
	ASAN_OPTIONS=detect_leaks=0 ./tests/piquito-c-san $(QWEN_TINY) tests/data/conv2.wav > /dev/null
	ASAN_OPTIONS=detect_leaks=0 ./tests/piquito-c-san $(QWEN_TINY) --srt tests/data/conv2.wav > /dev/null
	ASAN_OPTIONS=detect_leaks=0 ./tests/piquito-c-san $(QWEN_TINY) --stream tests/data/conv2.wav > /dev/null
	ASAN_OPTIONS=detect_leaks=0 ./tests/piquito-c-san -m tests/data/qwen-tiny.pkf --no-align tests/data/conv2.wav > /dev/null
	ASAN_OPTIONS=detect_leaks=0 ./tests/piquito-c-san $(QWEN_TINY) --diarizer $(TINY_DIAR) tests/data/conv2.wav tests/data/test.wav > /dev/null
	ASAN_OPTIONS=detect_leaks=0 ./tests/piquito-c-san $(QWEN_TINY) --diarizer $(TINY_DIAR) --json tests/data/conv2.wav > /dev/null
	ASAN_OPTIONS=detect_leaks=0 ./tests/piquito-c-san $(QWEN_TINY) --diarizer $(TINY_DIAR) --vtt tests/data/conv2.wav > /dev/null
	PIQUITO_QWEN_BATCH=6 PIQUITO_QWEN_LANES=3 ASAN_OPTIONS=detect_leaks=0 ./tests/piquito-c-san $(QWEN_TINY) -t 12 --max-chunk 8 tests/data/test.wav > /dev/null
	cat tests/data/test.wav | PIQUITO_QWEN_BATCH=4 PIQUITO_QWEN_LANES=2 ASAN_OPTIONS=detect_leaks=0 ./tests/piquito-c-san $(QWEN_TINY) -t 8 --max-chunk 8 --json - > /dev/null
	@echo "check-qwen: piquito-c's Qwen path on the tiny models, batched and multi-lane, speakers too, under ASan and UBSan"
# transcheck includes core/transcribe.c itself, for its static parts
tests/transcheck: tests/transcheck.c core/transcribe.c $(LIB_OBJ)
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/transcheck.c $(filter-out core/transcribe.o,$(LIB_OBJ)) $(LDLIBS)
# sentcheck includes core/sentences.c itself, for its static parts
tests/sentcheck: tests/sentcheck.c core/sentences.c $(LIB_OBJ)
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/sentcheck.c $(filter-out core/sentences.o,$(LIB_OBJ)) $(LDLIBS)
tests/pathcheck: tests/pathcheck.c $(LIB_OBJ)
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/pathcheck.c $(LIB_OBJ) $(LDLIBS)
tests/wavcheck: tests/wavcheck.c core/wav.o core/os.o
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/wavcheck.c core/wav.o core/os.o $(LDLIBS)
tests/streamcheck: tests/streamcheck.c core/wav.o core/resample.o core/os.o $(BACK_OBJ)
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/streamcheck.c core/wav.o core/resample.o core/os.o \
	  $(BACK_OBJ) $(LDLIBS)
# capcheck includes core/captions.c itself, for its static parts, and
# langcheck core/language.c
tests/capcheck: tests/capcheck.c core/captions.c core/language.c core/langwords.h core/piquito.h
	$(CC) $(CFLAGS) $(INC) -o $@ tests/capcheck.c core/language.c $(LDLIBS)
tests/langcheck: tests/langcheck.c core/language.c core/langwords.h core/piquito.h
	$(CC) $(CFLAGS) $(INC) -o $@ tests/langcheck.c $(LDLIBS)
# editioncheck holds core/editions.c to tests/editions.tsv, which the Piquito app's
# own copy of the rule reads too; with the library, whose pk_probe_bolts
# ed_best counts a list's bolts by
tests/editioncheck: tests/editioncheck.c core/editions.c core/catalog.c tests/rules-catalog.c core/editions.h $(LIB_OBJ)
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/editioncheck.c core/editions.c core/catalog.c tests/rules-catalog.c $(LIB_OBJ) $(LDLIBS)
tests/markcheck: tests/markcheck.c core/marks.c core/piquito.h
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/markcheck.c core/marks.c $(LDLIBS)
tests/probecheck: tests/probecheck.c $(LIB_OBJ)
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/probecheck.c $(LIB_OBJ) $(LDLIBS)

# The int8 product alone, for the kernel climbs, and not part of any check:
# q8bench on one thread (backend/avx2/CLIMB.md's numbers), gemmbench over
# threads dealt as the pool deals them, with MAC/cycle (backend/neon's).
tests/q8bench: tests/q8bench.c $(BACK_OBJ) core/os.o
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/q8bench.c $(BACK_OBJ) core/os.o $(LDLIBS)
tests/gemmbench: tests/gemmbench.c $(BACK_OBJ) core/os.o
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/gemmbench.c $(BACK_OBJ) core/os.o $(LDLIBS)
# spinbench includes core/pool.c, for the worker's spin: how long PK_SPIN lasts
tests/spinbench: tests/spinbench.c core/pool.c core/pool.h core/os.o
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/spinbench.c core/os.o $(LDLIBS)
benches: $(BENCHES)

# check-c needs a compiler and nothing else but MODEL, so it runs on any
# board: the math library; every kernel against ref; the model file's
# validator on its malformed corpus and the whole engine on the tiny model
# (tests/data/tiny.pkf, `piquito-tools tiny` writes it) and on the tiny
# diarizer (tests/data/tiny-diar.pkf, `piquito-tools tiny --diarizer`); the
# WAV reader on its own; a WAV and a model under a name past ASCII, through
# the library and through the CLI's arguments (a path is UTF-8 everywhere);
# the CLI on the tiny models' 35 s recording, which it cuts into chunks,
# with --speakers too; and Silero's test.wav through ./piquito-c. Its VAD
# probabilities must be tests/data/test.probs.txt exactly - vadito's bits,
# which vadito holds to onnxruntime - and its transcripts, every token and
# its time, the bytes in test.v2.json and test.v3.json, which ref wrote, and
# in the fast mode's test.v2.fast.json and test.v3.fast.json: every backend
# on every machine computes the same ones (backend/kernels.h), and this is
# where a board that does not would say so. conv2.wav, a minute of two
# speakers, the same with the diarizer: its stretches of speech the bytes
# in conv2.speakers.txt, and v2's --speakers transcript those in
# conv2.v2.json. --stream, which resamples as it reads, must print for
# test.wav at 8 and 48 kHz what it prints for the same samples resampled
# first (tests/streamcheck writes the pairs), and test.wav down a pipe, at
# 16 and 48 kHz, by way of a scratch file, what the file does. A model file
# that is not there is skipped, with a line. The commands are
# tests/check-c.sh, so
# that a board without make, Android over adb, runs the same ones, and
# tests/check-c.ps1 runs them on Windows without MSYS2.
check-c: piquito-c $(TESTS) examples/transcribe
	@sh tests/envcheck.sh
	@MODEL=$(MODEL) sh tests/check-c.sh

# The half that needs Python and NeMo's checkpoints to compare with: the
# detokenizer against sentencepiece (whose package NeMo brings; PYNEMO is a
# Python that has it), and, where tools/corpus.py's sets are, the WER over
# them against float32's transcripts from tools/quantcheck.py. Each is
# skipped with a line when what it needs is not here.
PYNEMO ?= $(firstword $(wildcard .venv-nemo/bin/python) $(PYTHON))
SILERO ?= $(firstword $(wildcard $(SRC)/silero-vad-master) $(wildcard $(SRC)/silero-vad))
PYTESTS := tests/tokcheck tests/segcheck tests/rscheck
tests/tokcheck: tests/tokcheck.c libpiquito.a
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/tokcheck.c libpiquito.a $(LDLIBS)
tests/segcheck: tests/segcheck.c core/segment.o
	$(CC) $(CFLAGS) $(INC) -o $@ tests/segcheck.c core/segment.o $(LDLIBS)
tests/rscheck: tests/rscheck.c core/resample.o core/os.o $(BACK_OBJ)
	$(CC) $(CFLAGS) $(PLATFLAGS) $(INC) -o $@ tests/rscheck.c core/resample.o core/os.o $(BACK_OBJ) $(LDLIBS)
# transformers' float32 tokens for the nano checkpoint, no dither
# (tools/cohere_golden.py --dither 0), over ls200 and five FLEURS sets
COHERE_GOLDEN ?= models/corpus/cohere-nano-nodither.jsonl
check-python: piquito-c $(PYTESTS) tests/cocheck
	@$(PYTHON) tools/catalog.py --check || exit 1
	@$(PYTHON) tools/probe_fit.py --check || exit 1
	@$(PYTHON) tools/probe_models.py --check || exit 1
	@if [ -n "$(SILERO)" ]; then SILERO=$(SILERO) $(PYNEMO) -W ignore tests/segcheck.py tests/segcheck || exit 1; \
	else echo "segcheck: no silero-vad checkout in $(SRC) - skipped"; fi
	@$(PYNEMO) -W ignore tests/rscheck.py tests/rscheck || exit 1
	@for v in v2 v3; do n=$(SRC)/parakeet-tdt-0.6b-$$v/parakeet-tdt-0.6b-$$v.nemo; \
	  f=models/parakeet-tdt-0.6b-$$v.pkf; \
	  if [ -f $$n ] && [ -f $$f ]; then $(PYNEMO) tests/tokcheck.py tests/tokcheck $$n $$f || exit 1; \
	  else echo "tokcheck: no $$n or $$f - skipped"; fi; done
	@if [ -d models/corpus/ls200 ] && [ -f models/corpus/qc-v2-ls200.json ]; then \
	  $(PYTHON) tests/wercheck.py ./piquito-c models/parakeet-tdt-0.6b-v2.pkf models/corpus/ls200 \
	    --against models/corpus/qc-v2-ls200.json || exit 1; \
	else echo "wercheck: no models/corpus/ls200 - skipped"; fi
	@if [ -d models/corpus/fleurs-de_de ] && [ -f models/corpus/qc-v3-fleurs.json ]; then \
	  $(PYTHON) tests/wercheck.py ./piquito-c models/parakeet-tdt-0.6b-v3.pkf models/corpus/fleurs-*_* \
	    --against models/corpus/qc-v3-fleurs.json || exit 1; \
	else echo "wercheck: no models/corpus/fleurs-* - skipped"; fi
	@if [ -f $(COHERE_GOLDEN) ] && [ -f models/cohere-transcribe-2.0-nano.pkf ]; then \
	  $(PYTHON) tools/cohere_quantcheck.py $(COHERE_GOLDEN) models/cohere-transcribe-2.0-nano.pkf \
	    --changed-at-most 16 || exit 1; \
	else echo "cohere_quantcheck: no $(COHERE_GOLDEN) or models/cohere-transcribe-2.0-nano.pkf - skipped"; fi

# Both halves, then what they skipped (tests/skipped.sh): for what the
# machine lacks, which another board runs, and for a missing file or
# package, which makes it not a clean run. The exit is the checks'.
check:
	@{ $(MAKE) --no-print-directory check-c check-python; echo $$? > tests/check-exit.tmp; } 2>&1 \
	  | tee tests/check-log.tmp
	@sh tests/skipped.sh tests/check-log.tmp; exit $$(cat tests/check-exit.tmp)

# The two parsers of untrusted bytes and the engine behind them, under ASan
# and UBSan, on the same corpora, against backend/ref. Apart from check-c
# because not every board's compiler ships the sanitizer runtimes.
SAN := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer
# with ANE=1 or QNN=1, the slim file's cases too (tests/pkfcheck.c):
# npu/ane.m or npu/qnn.c under the sanitizers beside the rest
ifeq ($(ANE),1)
  SAN_ANE := -DPK_ANE tests/ane-san.o
endif
ifeq ($(QNN),1)
  SAN_QNN := -DPK_QNN -I$(QNN_SDK)/include/QNN npu/qnn.c
endif
tests/ane-san.o: npu/ane.m npu/ane.h
	$(CC) $(SAN) -std=c11 -fobjc-arc -DPK_ANE $(PLATFLAGS) $(INC) -c npu/ane.m -o $@
check-sanitize: $(if $(filter 1,$(ANE)),tests/ane-san.o)
	$(CC) $(SAN) -std=c11 -ffp-contract=off -Wall -Wextra $(PLATFLAGS) $(INC) $(SAN_ANE) $(SAN_QNN) -o tests/pkfcheck-san \
	  tests/pkfcheck.c $(LIB_SRC) backend/ref/kernels.c backend/kernels.c $(LDLIBS)
	$(CC) $(SAN) -std=c11 -ffp-contract=off -Wall -Wextra $(PLATFLAGS) $(INC) -o tests/wavcheck-san \
	  tests/wavcheck.c core/wav.c core/os.c $(LDLIBS)
	$(CC) $(SAN) -std=c11 -ffp-contract=off -Wall -Wextra $(PLATFLAGS) $(INC) -o tests/poolcheck-san \
	  tests/poolcheck.c core/pool.c core/os.c $(LDLIBS)
	$(CC) $(SAN) -std=c11 -ffp-contract=off -Wall -Wextra $(PLATFLAGS) $(INC) $(SAN_ANE) $(SAN_QNN) -o tests/probecheck-san \
	  tests/probecheck.c $(LIB_SRC) backend/ref/kernels.c backend/kernels.c $(LDLIBS)
	ASAN_OPTIONS=detect_leaks=0 ./tests/poolcheck-san
	ASAN_OPTIONS=detect_leaks=0 ./tests/probecheck-san
	ASAN_OPTIONS=detect_leaks=0 ./tests/pkfcheck-san $(TINY)
	ASAN_OPTIONS=detect_leaks=0 ./tests/pkfcheck-san $(TINY_DIAR)
	ASAN_OPTIONS=detect_leaks=0 ./tests/pkfcheck-san $(TINY_EMBED)
	ASAN_OPTIONS=detect_leaks=0 ./tests/pkfcheck-san $(TINY_COHERE)
	ASAN_OPTIONS=detect_leaks=0 ./tests/pkfcheck-san $(TINY_GIGAAM)
	ASAN_OPTIONS=detect_leaks=0 ./tests/pkfcheck-san $(TINY_HAAS)
	ASAN_OPTIONS=detect_leaks=0 ./tests/wavcheck-san tests/wavcheck.tmp
	# piquito-c down a pipe, transcribed as it is read: a chunk's speech and
	# words are kept past pk_asr_transcribe's fn there (core/cli.c, keep_late)
	$(CC) $(SAN) -std=c11 -ffp-contract=off -Wall -Wextra $(PLATFLAGS) $(INC) -o tests/piquito-c-san \
	  core/cli.c core/editions.c core/catalog.c $(LIB_SRC) backend/ref/kernels.c backend/kernels.c $(LDLIBS)
	ASAN_OPTIONS=detect_leaks=0 ./tests/piquito-c-san --cpu --json -m $(TINY) - < tests/data/test.wav > /dev/null
	cat tests/data/test.wav | ASAN_OPTIONS=detect_leaks=0 ./tests/piquito-c-san --cpu --json -m $(TINY) - > /dev/null
	cat tests/data/test.wav | ASAN_OPTIONS=detect_leaks=0 ./tests/piquito-c-san --cpu --json -m $(TINY_GIGAAM) - > /dev/null
	cat tests/data/test.wav | ASAN_OPTIONS=detect_leaks=0 ./tests/piquito-c-san --cpu --clean --json -m $(TINY_HAAS) - > /dev/null

# The thread pool and every pass split over it, under ThreadSanitizer: a
# transcription and a stream on six threads, and a transcription in chunks
# of 4 s on eight, two lanes of them at once (core/asr.c, run_lanes), and
# the diarizer's passes on six (core/diar.c), which must report nothing.
TSAN := -O1 -g -fsanitize=thread -std=c11 -ffp-contract=off $(PLATFLAGS) $(INC)
check-tsan:
	$(CC) $(TSAN) -o tests/poolcheck-tsan tests/poolcheck.c core/pool.c core/os.c $(LDLIBS)
	TSAN_OPTIONS=halt_on_error=1 ./tests/poolcheck-tsan
	$(foreach b,$(BACKENDS) ref,$(CC) $(TSAN) $(ISA_$(b)) -c backend/$(b)/kernels.c -o tests/tsan-$(b).o &&) true
	$(CC) $(TSAN) $(HAVE) -o tests/piquito-c-tsan core/cli.c core/editions.c core/catalog.c $(LIB_SRC) \
	  backend/kernels.c $(foreach b,$(BACKENDS) ref,tests/tsan-$(b).o) $(LDLIBS)
	TSAN_OPTIONS=halt_on_error=1 ./tests/piquito-c-tsan probe --cpu > /dev/null
	TSAN_OPTIONS=halt_on_error=1 ./tests/piquito-c-tsan -t 6 -m $(MODEL) tests/data/test.wav > /dev/null
	TSAN_OPTIONS=halt_on_error=1 ./tests/piquito-c-tsan -t 6 --stream -m $(MODEL) tests/data/test.wav > /dev/null
	TSAN_OPTIONS=halt_on_error=1 ./tests/piquito-c-tsan -t 8 --max-chunk 4 -m $(MODEL) tests/data/test.wav > /dev/null
	@# and on the default threads, which on a chip of two kinds of core switch
	@# between every core and the fast kind as the first recording is timed
	TSAN_OPTIONS=halt_on_error=1 ./tests/piquito-c-tsan -m $(MODEL) tests/data/test.wav > /dev/null
	@# a pipe transcribed as it is read, its chunks cut by the lanes that
	@# take them while the calling thread has their tokens: on two lanes,
	@# and a chunk at a time
	cat tests/data/test.wav | TSAN_OPTIONS=halt_on_error=1 ./tests/piquito-c-tsan -t 8 --max-chunk 4 -m $(MODEL) - > /dev/null
	cat tests/data/test.wav | TSAN_OPTIONS=halt_on_error=1 ./tests/piquito-c-tsan -t 6 --max-chunk 12 -m $(MODEL) - > /dev/null
	@# Cohere's default including the small decoder width trial on
	@# hybrid CPUs, then three unequal chunks on three lanes, a longer
	@# queue than there are lanes, and chunks taking freed slots in
	@# groups on two lanes, from a file and down a pipe
	TSAN_OPTIONS=halt_on_error=1 ./tests/piquito-c-tsan --cpu -m $(TINY_COHERE) tests/data/test.wav > /dev/null
	TSAN_OPTIONS=halt_on_error=1 ./tests/piquito-c-tsan --cpu -t 12 -m $(TINY_COHERE) tests/data/test.wav > /dev/null
	PIQUITO_COHERE_BATCH=6 TSAN_OPTIONS=halt_on_error=1 ./tests/piquito-c-tsan --cpu -t 12 --max-chunk 8 \
	  -m $(TINY_COHERE) tests/data/test.wav > /dev/null
	PIQUITO_COHERE_BATCH=5 PIQUITO_COHERE_LANES=2 TSAN_OPTIONS=halt_on_error=1 ./tests/piquito-c-tsan --cpu -t 12 \
	  --max-chunk 8 -m $(TINY_COHERE) tests/data/test.wav > /dev/null
	cat tests/data/test.wav | PIQUITO_COHERE_BATCH=5 PIQUITO_COHERE_LANES=2 TSAN_OPTIONS=halt_on_error=1 \
	  ./tests/piquito-c-tsan --cpu -t 12 --max-chunk 8 -m $(TINY_COHERE) - > /dev/null
	TSAN_OPTIONS=halt_on_error=1 ./tests/piquito-c-tsan --cpu -t 12 --max-chunk 8 \
	  -m $(TINY_GIGAAM) tests/data/test.wav > /dev/null
	TSAN_OPTIONS=halt_on_error=1 ./tests/piquito-c-tsan --cpu -t 12 --max-chunk 8 --clean \
	  -m $(TINY_HAAS) tests/data/test.wav > /dev/null
	@# Qwen's batched decoder and multi-lane encode+prefill and aligner, on
	@# default threads, on 3 lanes of 12 threads, and down a pipe
	TSAN_OPTIONS=halt_on_error=1 ./tests/piquito-c-tsan $(QWEN_TINY) tests/data/test.wav > /dev/null
	PIQUITO_QWEN_BATCH=6 PIQUITO_QWEN_LANES=3 TSAN_OPTIONS=halt_on_error=1 ./tests/piquito-c-tsan $(QWEN_TINY) \
	  -t 12 --max-chunk 8 tests/data/test.wav > /dev/null
	cat tests/data/test.wav | PIQUITO_QWEN_BATCH=4 PIQUITO_QWEN_LANES=2 TSAN_OPTIONS=halt_on_error=1 \
	  ./tests/piquito-c-tsan $(QWEN_TINY) -t 8 --max-chunk 8 --json - > /dev/null
	@# the diarizer's passes, on the tiny models: with a transcript, down a
	@# pipe beside two lanes, and alone, on six threads and on the default,
	@# where a chip of two kinds of core takes its steps on every core and on
	@# the fast kind by turns
	TSAN_OPTIONS=halt_on_error=1 ./tests/piquito-c-tsan -t 6 -m $(TINY) --diarizer $(TINY_DIAR) tests/data/conv2.wav > /dev/null
	cat tests/data/conv2.wav | TSAN_OPTIONS=halt_on_error=1 ./tests/piquito-c-tsan -t 8 --max-chunk 4 --json \
	  -m $(TINY) --diarizer $(TINY_DIAR) - > /dev/null
	TSAN_OPTIONS=halt_on_error=1 ./tests/piquito-c-tsan speakers -t 6 --diarizer $(TINY_DIAR) tests/data/conv2.wav > /dev/null
	TSAN_OPTIONS=halt_on_error=1 ./tests/piquito-c-tsan speakers --diarizer $(TINY_DIAR) tests/data/conv2.wav > /dev/null
	@echo "check-tsan: no race on six threads, on two lanes of four, on the default, down a pipe as it is read, nor in the diarizer"

check-math: tests/mathcheck
	./tests/mathcheck --all

# The examples in other languages (examples/README.md), through the shared
# library or the archive: each whose language is here must print test.wav's
# transcript as ./piquito-c --no-context --no-retry does, as check-c holds
# examples/transcribe to it, and one whose language is not is skipped with a
# line (examples/check.sh). With ENCODER, an NPU's (--encoder), the CLI and
# every example run on it, examples/transcribe too.
# Apart from check, since they are examples of the wiring, not the library:
# a language missing or changed on a board is no reason to hold up a commit.
check-ffi: piquito-c libpiquito.a $(SHLIB) $(if $(ENCODER),examples/transcribe)
	@sh examples/check.sh $(MODEL) "$(PYTHON)" "$(ENCODER)"

# --------------------------------------------------------------- fuzzing ----

# Fuzzing is a development tool, not a library dependency.  The targets use
# backend/ref so that their coverage and failures do not depend on the CPU
# running them; tests/kcheck holds the native kernels to ref's bits.
FUZZ_CC      ?= clang
FUZZ_DIR     := build/fuzz
FUZZ_CORPUS  := $(FUZZ_DIR)/corpus
FUZZ_SAN     := -O1 -g -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all \
                -fno-omit-frame-pointer
FUZZ_CFLAGS  := $(FUZZ_SAN) -std=c11 -ffp-contract=off -fno-math-errno -Wall -Wextra -Wpedantic \
                $(PLATFLAGS) $(INC) -Itests/fuzz
FUZZ_NAMES   := pkf_bytes wav_bytes resample state audio_pipeline model_semantic diar
FUZZ_BINS    := $(addprefix $(FUZZ_DIR)/,$(FUZZ_NAMES))
FUZZ_KERNELS := backend/ref/kernels.c backend/kernels.c
FUZZ_REF     := $(FUZZ_KERNELS) core/os.c core/env.c
# Every header, for each target: one clang call compiles and links a target,
# and -MMD keeps only its last source's dependencies.
FUZZ_HDRS    := $(wildcard core/*.h backend/*.h backend/*/*.h tests/fuzz/*.h)
FUZZ_TIME    ?= 5
FUZZ_MAX_pkf_bytes := 4194304
FUZZ_MAX_wav_bytes := 1048576
FUZZ_MAX_resample  := 8192
FUZZ_MAX_state     := 65536
FUZZ_MAX_audio_pipeline := 131073
FUZZ_MAX_model_semantic := 8192
FUZZ_MAX_diar      := 96021
# target, its corpus and its input limit: what every run of one starts with,
# with any ASAN_OPTIONS the caller set taking precedence
FUZZ_ONE = ASAN_OPTIONS=detect_leaks=1$${ASAN_OPTIONS:+:$$ASAN_OPTIONS} $(FUZZ_DIR)/$(1) $(FUZZ_CORPUS)/$(1) -max_len=$(FUZZ_MAX_$(1))

$(FUZZ_DIR):
	mkdir -p $@

$(FUZZ_DIR)/pkf_bytes: tests/fuzz/pkf_bytes.c $(FUZZ_HDRS) core/model.c core/tokens.c gpu/gpu.c $(FUZZ_REF) | $(FUZZ_DIR)
	$(FUZZ_CC) $(FUZZ_CFLAGS) -Igpu -o $@ tests/fuzz/pkf_bytes.c core/model.c core/tokens.c gpu/gpu.c $(FUZZ_REF) $(LDLIBS)

# wav_bytes includes core/wav.c, to reach its parser without a path
$(FUZZ_DIR)/wav_bytes: tests/fuzz/wav_bytes.c $(FUZZ_HDRS) core/wav.c core/os.c | $(FUZZ_DIR)
	$(FUZZ_CC) $(FUZZ_CFLAGS) -o $@ tests/fuzz/wav_bytes.c core/os.c $(LDLIBS)

$(FUZZ_DIR)/resample: tests/fuzz/resample.c $(FUZZ_HDRS) core/resample.c core/resample.h $(FUZZ_REF) | $(FUZZ_DIR)
	$(FUZZ_CC) $(FUZZ_CFLAGS) -o $@ tests/fuzz/resample.c core/resample.c $(FUZZ_REF) $(LDLIBS)

$(addprefix $(FUZZ_DIR)/,state audio_pipeline model_semantic diar): $(FUZZ_DIR)/%: tests/fuzz/%.c $(FUZZ_HDRS) \
                $(LIB_SRC) $(FUZZ_KERNELS) | $(FUZZ_DIR)
	$(FUZZ_CC) $(FUZZ_CFLAGS) -o $@ $< $(LIB_SRC) $(FUZZ_KERNELS) $(LDLIBS)

$(FUZZ_DIR)/seeds: tests/fuzz/seeds.c | $(FUZZ_DIR)
	$(CC) -O2 -std=c11 -Wall -Wextra -Wpedantic -o $@ $<

fuzz-corpus: $(FUZZ_DIR)/seeds
	mkdir -p $(foreach f,$(FUZZ_NAMES),$(FUZZ_CORPUS)/$(f))
	cp $(TINY) $(FUZZ_CORPUS)/pkf_bytes/tiny.pkf
	cp $(TINY_DIAR) $(FUZZ_CORPUS)/pkf_bytes/tiny-diar.pkf
	cp $(TINY_COHERE) $(FUZZ_CORPUS)/pkf_bytes/tiny-cohere.pkf
	cp $(TINY_GIGAAM) $(FUZZ_CORPUS)/pkf_bytes/tiny-gigaam.pkf
	cp $(TINY_HAAS) $(FUZZ_CORPUS)/pkf_bytes/tiny-haas.pkf
	$(FUZZ_DIR)/seeds $(FUZZ_CORPUS)

fuzz: $(FUZZ_BINS) fuzz-corpus

fuzz-smoke: fuzz
	@set -e; $(foreach f,$(FUZZ_NAMES),echo "fuzz-smoke: $(f)"; \
	  $(call FUZZ_ONE,$(f)) -max_total_time=$(FUZZ_TIME) -timeout=10 -rss_limit_mb=2048 \
	  -print_final_stats=1 -verbosity=0;)

fuzz-run: fuzz
	@[ -n "$(FUZZ)" ] || { echo "make fuzz-run FUZZ=wav_bytes [FUZZ_TIME=3600]"; exit 1; }
	$(call FUZZ_ONE,$(FUZZ)) -max_total_time=$(FUZZ_TIME) -timeout=10 -rss_limit_mb=2048 -print_final_stats=1

# a target's input limit, for tests/fuzz/campaign.sh
fuzz-max:
	@echo $(FUZZ_MAX_$(FUZZ))

fuzz-replay: fuzz
	@set -e; $(foreach f,$(FUZZ_NAMES),echo "fuzz-replay: $(f)"; $(call FUZZ_ONE,$(f)) -runs=0 -verbosity=0;)

# The loop a board gets: the tree to HOST:$(RDIR) (the models too, rsync
# sends only what changed), then the build, the compiler half of the checks
# and a bench, there. A models/ that links to a folder goes as the folder
# (--copy-dirlinks): sent as a link, it would take the place of the board's
# own models, pointing at a path on this machine. BENCH names the
# recording; Silero's test.wav, which the tree carries, is the default.
HOST  ?=
RDIR  ?= pktito
BENCH ?= tests/data/test.wav
remote:
	@[ -n "$(HOST)" ] || { echo "make remote HOST=user@board"; exit 1; }
	rsync -a --copy-dirlinks --delete --exclude .venv --exclude .venv-nemo --exclude .git \
	  --exclude '*.o' --exclude '*.d' --exclude /piquito-c --exclude 'models/src' \
	  --exclude 'models/corpus' --exclude '/tests/*check' --exclude /build ./ $(HOST):$(RDIR)/
	ssh $(HOST) 'cd $(RDIR) && make -s clean && make -s -j4 $(if $(BACKEND),BACKEND=$(BACKEND)) check-c MODEL=$(MODEL) && ./piquito-c bench -m $(MODEL) $(BENCH)'

# The same loop for an Android device, over adb: the tree cross-built here
# with the NDK's clang for the device's ABI, the programs, test data and
# models pushed, and check-c and a bench run there (tests/adb.sh says how).
# NDK is the NDK's folder; ANDROID_SERIAL picks the device of several.
NDK ?=
adb:
	@NDK="$(NDK)" TESTS="$(TESTS)" MODEL="$(MODEL)" BENCH="$(BENCH)" BACKEND="$(BACKEND)" sh tests/adb.sh

shaders:
	$(PYTHON) gpu/gen_spv.py

ptx:
	$(PYTHON) gpu/gen_ptx.py

mtl:
	$(PYTHON) gpu/gen_mtl.py

.PHONY: FORCE models shared shaders ptx mtl check check-c check-python check-sanitize check-math check-ffi fuzz fuzz-corpus fuzz-smoke fuzz-run fuzz-max fuzz-replay remote adb clean benches

clean:
	rm -f piquito-c libpiquito.a libpiquito.so libpiquito.dylib libpiquito.dll examples/transcribe build.opts
	rm -f core/*.o core/*.d npu/*.o npu/*.d gpu/*.o gpu/*.d backend/*.o backend/*.d backend/*/*.o backend/*/*.d tests/*.o tests/*.d $(TESTS) $(PYTESTS) $(BENCHES)
	rm -f tests/*-san tests/poolcheck-tsan tests/piquito-c-tsan tests/tsan-*.o tests/ane-san.o tests/*.tmp tests/pkfcheck.wav tests/pkfcheck.json
	rm -rf tests/*.dSYM tests/pathcheck-* build/android-*
	rm -f $(FUZZ_BINS) $(FUZZ_DIR)/seeds   # not the corpora a campaign grew
