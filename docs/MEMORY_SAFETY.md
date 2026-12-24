# Memory-safety rules

Three things libpiquito reads come from outside it: a model file, a WAV or AIFF
file, and the samples a caller hands the library. A model file can be
truncated, corrupt, written by some other program or written to do harm; a
WAV or an AIFF can come down a pipe from anywhere; a sample can be anything a float can be. The rules
below are the review contract for the code that turns those bytes into sizes,
pointers and arithmetic: core/model.c, core/wav.c and the front ends of
core/mel.c and core/vad.c. vadito's rules are the model, and these are the
same rules at libpiquito's size. A build with QNN=1 reads a fourth thing, the
NPU's compiled graph, under the same rules (The NPU's graph file, below).

## Copy, then check, then point

A header, a param or a descriptor is copied into a local struct with `memcpy`
before any field of it is believed, and only after every field is checked does
a pointer into the input get formed. A range is checked without forming its
end and without an addition that could wrap:

```c
off <= size && count <= (size - off) / sizeof(element)
```

never `off + count * sizeof(element) <= size`. Every nested extent - the
tables inside the file, the vocabulary's own tables inside its blob, each
tensor - is checked the same way, against what is left rather than against
the end.

Public file and buffer entry points reject a null path or byte pointer before
using it. A path is UTF-8; on Windows core/os.c widens it to UTF-16 in a
buffer sized from the path itself and never past 32,768 units, Windows'
longest, and refuses bytes that are not UTF-8. The in-memory model loader also checks that adding its alignment
slack fits in `size_t` before it allocates and copies.
Counts derived while resampling a WAV saturate instead of wrapping, and the
front ends check sample-count additions and byte multiplications before they
grow a whole-recording buffer, which piquito-c keeps only for a pipe it can
make no scratch file for: a file, and a pipe's samples copied to one, it
reads a stretch at a time, and the library asks a `pk_audio` only for
stretches inside its length.

## The model file

`pk_pkf_validate` is the boundary: `pk_model_load`, which maps the file, and
`pk_model_from_bytes`, which copies one, both call it before they form any
pointer into the file. It checks:

- **the header**: at least 256 bytes and at most 16 GB, which bounds every sum
  below well inside 64 bits; the magic and the version; the declared size
  equal to the real one; the architecture, "parakeet-tdt", "haas-tdt" (a
  Haas TDT model's, docs/HAAS.md), "sortformer" (a diarizer's), "redimnet2"
  (a speaker embedder's), "cohere-asr" (a Cohere Transcribe 2 model's), "qwen3-asr" (a Qwen3-ASR model's or its
  forced aligner's) or "gigaam-rnnt" (a GigaAM Multilingual RNN-T model's),
  and the model's name each NUL-terminated within its field
  and NUL-padded after; the reserved bytes zero; 1 to 256 params and 1 to
  4096 tensors.
- **the layout**: the tables sit end to end in one fixed order - the params at
  byte 256, the tensor table after them, the vocabulary, the metadata, then
  zeros to the next 64-byte boundary, where the data starts - so a file has one
  way to be laid out and each offset is checked to be exactly where it must be,
  each size against what is left of the file.
- **the params**: each key NUL-terminated and padded, no key twice, a kind of
  u32, i32 or f32.
- **the vocabulary**: none in a diarizer's or an embedder's file (a size of 0); in a
  recognizer's, a count of 1 to 2^20 pieces; its offset table and type
  table inside the blob; the offsets starting at 0 and never going backward,
  the last one inside the blob with four bytes left for the punctuation's
  length; each type 1 to 5 (normal, unknown, control, user-defined, unused),
  and in a "cohere-asr" or "haas-tdt" file 6 too, a byte piece, whose text is
  one byte and may be any; every other piece and the punctuation well-formed UTF-8 - no
  overlong form, no surrogate, nothing past U+10FFFF - and free of NUL, since
  a transcript is a C string; but in a "qwen3-asr" file a piece of types 1
  to 5 is bytes of any length and any value, a NUL among them, since
  byte-level BPE cuts characters across tokens, and core/qwen.c takes a
  piece by its length; the punctuation's length exactly what is left.
- **the metadata**: whole strings, each terminated inside the table, in key and
  value pairs, no empty key, every string UTF-8; `pktito_min`, where there
  is one, a version of three numbers of three digits at most and no later
  than the engine's own; and in a "cohere-asr", "qwen3-asr", "gigaam-rnnt" or
  "haas-tdt" file `languages`, `license`, `pktito_min` and a `source_sha256` of 64 hex
  digits, each there and not empty.
- **each tensor**: its name NUL-terminated within 48 bytes, NUL-padded, no name
  twice; type f32 or q8, or in a "cohere-asr" file i32, a table, or bf16, or in a "qwen3-asr" file u32, its merges (tests/qwencheck.c holds a "qwen3-asr" file to these by name); one or two dimensions, neither zero, a vector's second
  one; the offset 64-byte aligned, at or past the data's start and inside the
  file; the byte count equal to the element count times the element size, the
  product formed in 64 bits from two 32-bit dimensions; both reserved words
  zero; and no two tensors sharing a byte (sorted by offset, each ends at or
  before the next begins).

Byte-valid is not model-valid. The binder then:

- reads every param the model needs by its key, with its kind and its range -
  the sample rate 16000, n_fft a power of two from 64 to 4096, win_length at
  most n_fft, the widths multiples of 32, the heads dividing d_model into
  widths that are multiples of 16 (of 32 in a diarizer, whose scores are an
  int8 product over a head's width), an odd convolution of at most 63 taps, 1 to
  16 durations, the guards against zero (log_guard, norm_eps, ln_eps) at least
  1e-30 - and refuses a param it did not read, as it refuses a tensor it did
  not bind: either is a file made for something this build does not
  implement;
- derives every tensor's shape from those params and binds each tensor by name
  to that shape and type, never taking one from a descriptor; a q8 matrix must
  have its f32 `.scale`, one a row, rows a multiple of 16, columns a multiple
  of 32 and at most `PK_MAX_BLOCKS` blocks of them, so that a backend may keep a
  value a block on its stack;
- checks every float it will multiply by to be finite (the int8 weights need no
  check: every byte is a valid one), the position frequencies to be in (0, 1],
  the two FFTs' twiddles to be the cosines and sines they must be, and the
  VAD's window to be Hann;
- holds the vocabulary's count to the vocab param;
- for a diarizer, reads its own params with theirs - 1 to 16 speakers, a
  stacking whose input is whole blocks of 32, an upsampling that divides a
  row's samples, chunks of 1 to 2048 frames with up to 512 either side, a
  FIFO and a speaker cache of at most 2048, the cache holding each speaker's
  silence frames and a frame of its own, the cut's threshold in (0, 1] and
  its boosts in [0, 100] - which bound everything `pk_diar_new` allocates
  (counted in 64 bits, so a model too big for a 32-bit system is refused
  there, not wrapped); checks the rotary frequencies to be in (0, 1], each
  within 2 ulp of the float rope_theta's power rounds to, which keeps a
  step's angles (at most its 7168 frames) inside the [-8192, 8192] that
  `pk_sincosf` is checked exact over; and binds the speakers' head
  at the speakers rounded up to a panel;
- for a speaker embedder, reads its own params - an even n_fft, a window and
  a hop, the bands and channels whose product is at most 65536, 1 to 8
  stages whose frequency strides divide the bands left and whose time
  strides multiply to at most 1024, a time context whose width is whole
  heads, the bottleneck and the embedding at most 4096 - and holds every
  tensor's shape to them; dequantizes its q8 kernels at load and folds each
  BatchNorm into a scale and a shift, refusing a variance whose
  1/sqrt(var + eps) is not a finite number; and `pk_embed_run` refuses a
  clip past 600 s before it reads a sample, which bounds the workspace it
  grows to (about 19 MB a second for B4);
- for a Cohere Transcribe 2 model, reads its own params - head widths
  multiples of 16, key heads that divide the query heads, 16 to 4096 tokens
  a chunk - and the prompt's tokens, each a control piece inside the
  vocabulary; checks both rotations' frequencies against their theta as
  the diarizer's are; and takes the word times' heads and tables all
  together or not at all. The CTC head alone may be bf16, 16-row panels
  with no second plane and no value whose exponent bits are all ones (an
  infinity or a NaN); a bf16 tensor anywhere else is refused, since nothing
  else widens one. Each table is an i32 tensor of a fixed width and
  a bounded length, and every value in it is checked where it is bound,
  because core/cohere_align.c follows them without looking: a piece's label
  inside the labels or -1, a merge's three pieces inside the vocabulary and
  its rank not negative, a character's piece inside the vocabulary or -1
  and its fold inside the fold table and at most 32 long, every code point
  at most U+10FFFF, a class 1 to 5 with or without the letter's bit, a
  dilation 1 to 64, and each sorted table in its order, since it is
  searched by halving. The start token must be the word mark, U+2581
  alone, and its label the head's blank. What the run then allocates is
  bounded by the chunk's 35 s and the tokens given: a text of n tokens
  has at most a label for each of its bytes, and a transcript with more
  labels than twice the chunk's frames is not aligned at all. A
  transcript's text is UTF-8 whatever the tokens: a run of byte pieces
  that is not well-formed is written as U+FFFD, and a NUL not at all;
- for a Haas TDT model (`"haas-tdt"`), reads Parakeet's params and its own:
  1 to 64 heads in the prediction network, keys of 16 to 256 a head in
  multiples of 16, values of 32 to 256 in multiples of 32, a convolution over
  1 to 16 tokens, at most 16 frames taken back from a token's time
  (`late_frames`), and three switches of 0 or 1, for scaling the encoder's
  input, a final norm and the clean style, whose vector and norms are bound
  only where the file says it has them; derives the shapes of the prediction
  network's tensors, in 1 to 16 layers, from those; and refuses a head whose
  decay rate, `dec.l*.a`, is not positive;
- for a GigaAM Multilingual RNN-T model (`"gigaam-rnnt"`), reads its own params
  — 16000 Hz, `n_fft` and `win_length` both 320 (the frontend's FFT is a
  320-point one, core/gigaam.c's `stft320_power`), 1 to 4 Zapformer stacks
  whose downsampling factors are 1, 2 or 4 (the Vulkan encoder's widest) and
  whose widths and feed-forward widths are multiples of 32 with head widths
  `q_dim` (multiples of 16) dividing each stack's width, odd conv kernels of at
  most 63 taps, 1 to 32 layers in all, a `film_mask` whose bits stay within
  them, and a `n_langs` matching the `languages` metadata — checks its rotary
  frequencies against `rope_theta`, holds the output norm's eps, which it
  adds squared, to a square of at least 1e-30 that a float holds, as the other
  guards against zero, and derives every frontend, stack, layer, FiLM,
  fusion, and RNN-T tensor's shape from those params;
- in a build with ANE=1 or QNN=1, takes the param
  encoder_coreml, u32 1 and nothing else, as a slim file's (`piquito-tools
slim`), whose encoder is a Core ML model's or the NPU's compiled graph:
  then binds none of the encoder's tensors and, as for any tensor it did not
  bind, refuses a file holding one. Parakeet's, Haas's and Cohere's encoder is the
  subsampling and the layers; GigaAM's is the frontend, the stacks, every
  layer but its FiLM weights, the rotation, the output norm and the fusion
  but for its language columns and bias, which a slim GigaAM file keeps with
  the language table to make the NPU's language input. A build with neither
  refuses a file with the param, as a slim file it cannot run, before
  binding a tensor.

A refused file is refused at load, with a message, never on the first
recording. A format change extends `pk_pkf_validate` and tests/pkfcheck.c in
the same change.

## The NPU's graph file

A build with QNN=1 (Android or Windows on a Snapdragon) reads the
encoder's graph compiled for the chip's NPU: the app downloads it for its
chip, and the CLI takes it with `--encoder FILE` or from `$PIQUITO_QNN_CACHE`. The file is a 616-byte
header, then QNN's binary of the context (npu/qnn.c's cache_head).
read_cache measures the file and copies the header into a local struct.
Before QNN sees a byte of the binary, check_head holds the header to these:

- **the magic and the key**: the magic PK_QNN_GRAPH (GigaAM's graph,
  PK_QNN_GIGAAM_GRAPH), and the key (the model's checkpoint and conversion,
  the length and the layers, and for GigaAM a sigmoid's form other than the
  default's, `PIQUITO_QNN_SIGMOID`), each exactly what this build writes
  for this model, padded with zeros to the end of its field. A graph of
  another model, length, layers or form is refused, and so is one of an
  older format or another recognizer's.
- **the strings**: the chip, made and built, each NUL-terminated within its
  field and NUL-padded. A chip of another Hexagon than this NPU's is
  refused, and the message names both.
- **the inputs and output**:
  - each name NUL-terminated within its 16 bytes, NUL-padded and not empty;
  - no name or id twice;
  - each rank and shape exactly those of libpiquito's own buffer for it
    (io_shape: the features [1][T0][n_mels][1], the masks, the stream
    [T3][d_model]; GigaAM's the features, its masks at 10, 20 and 40 ms,
    the language's vectors [1][n_cond] and the stream [T2][d_model]), with
    the dims past the rank zero.
- **the binary's size**: at least a byte and under 4 GiB, and with the
  header's 616 exactly the file's length. All of this is known before
  anything is allocated. The bound is checked first, so the sum can't wrap.

A graph compiled here instead, from a whole file (no graph file given, or
one refused), reads the encoder's matrices as int8 weights of one plane.
A file converted with `--f32` or `2:` for them, which the binder takes for
the CPU, is refused there before a tensor is made, with a message naming
the matrix: Cohere's by `co_mat_ok`, GigaAM's by `ga_mats_ok`. Parakeet's
encoder matrices are int8 by format.

Byte-valid is not graph-valid. What follows the header is QNN's: its
contextCreateFromBinary parses the binary, and libpiquito can't check what the
binary holds, so it is trusted input, like a model file's weights.

- The ids are the binary's word too. QNN gave them when it compiled the
  graph, and the header keeps them for the read; they are held to nothing
  but being six, all different. QNN holds each run's tensors to the
  binary's own ids and shapes. On the S24, given an id the binary hasn't
  or two ids swapped, QNN 2.51 refused every run ("Expected Tensor ID: 1
  not found in user-provided tensors", "Tensor ID 2 dim 1 mismatch.
  1536 != 768"), and the CPU's encoder ran each chunk instead. QNN
  matches nothing by the names (tools/qnn/CLIMB.md, "A header's ids and
  names, on the NPU").
- QNN does not check the binary whole. With the binary's first byte
  changed, QNN read it; with its first 32 bytes changed, QNN refused it.
- The app downloads a graph only from its catalog, and keeps the file only
  if its size and SHA-256 match the catalog's.
- The CLI should be given only a graph it compiled itself, or one whose
  SHA-256 the user has checked against the catalog's.

## The WAV and AIFF files

core/wav.c reads front to back, so its input may be a pipe, and seeks only
in a regular file it has measured: `pk_wav_seekable`, asked before the first
read, takes the bytes from the first frame to the end of the file, or the
header's size where that is less, and `pk_wav_seek` goes to a whole frame
inside them or refuses, so a read from the middle is a front to back read's
from there. `pk_wav_spool` gives a pipe the same: before the first read, it
copies the bytes a front to back read would decode, to the header's size or
a stream's end, through the same fixed buffer into an empty regular file the
caller made, and measures that file as `pk_wav_seekable` measures any other.
It never allocates from a size the file states: it keeps one fixed buffer
and decodes whole frames out of it. Every chunk's size is checked before it is
read past (by reading, so that a pipe can be read past, and with its pad byte
added in 64 bits, so that a size of 2^32 - 1 cannot wrap), the fmt chunk is
copied into a fixed local before it is parsed, and a frame's size is bounded
by refusing more than 256 channels and samples wider than 8 bytes. A data chunk
that ends early is read to where it ends and reported by `pk_wav_status`; one
whose size is a stream's is read to the end of the file.
The corpus reaches the largest frame the format can describe and both 32-
and 64-bit maximum declared lengths, so those bounds stay true when the
reader changes.

An AIFF (a header of "FORM" and "AIFF" or "AIFC") keeps the same rules, with
the fields big-endian:

- **COMM** is copied, its first 22 bytes at most, into a fixed local before it
  is parsed, and refused shorter than 18 bytes (22 for AIFF-C, which adds the
  compression type); a second COMM is refused. Its channels are 1 to 256, as
  a WAV's.
- **the sample rate**, an 80-bit extended float, is decoded with integer
  shifts alone - no long double, whose width differs by compiler and system,
  and no libm - and is a whole number of hertz from 1 to 2^32 - 1, the range
  a WAV's 32-bit field holds. A sign bit, a zero, an infinity or NaN (the
  largest exponent), a denormal or an unnormal (no integer bit), anything
  below 1 or at 2^32 or past, and anything with a fraction are each refused
  with their own reason; the shift that tests the fraction is then 32 to 63
  bits, never 64.
- **the sample**: AIFF's PCM is 1 to 32 bits in the bytes they round up to,
  the bits the high ones; AIFF-C's type is looked up in a fixed table of the
  uncompressed ones (NONE, twos, in24, in32, sowt, fl32, fl64, ulaw, alaw and
  the capital spellings), which fixes the container for every type but the
  PCM whose width sampleSize says, and anything else is refused by name. So
  a sample is 1, 2, 3, 4 or 8 bytes and a frame at most 2048, as a WAV's.
- **SSND** before COMM is refused, since what its bytes are is not yet
  known and the reader cannot come back to them. Its size is at least 8
  (offset and blockSize), and its offset no more than what is left of it
  (`offset <= size - 8`, with no addition); the offset's bytes are read past
  before the first sample, and a file that ends inside them is refused. The
  frames read are the fewer of COMM's numSampleFrames and what SSND's size
  holds in whole frames: more in COMM than SSND holds, or an SSND that the
  file ends inside, is read to where the samples end and reported by
  `pk_wav_status`, as a WAV's short data chunk is. An SSND of size 0, which
  ffmpeg writes to a pipe, is a stream's and is read to the end of the file.
- **other chunks** are read past by their size plus its pad byte, before
  COMM, between it and SSND, in any number.

## Samples

A sample that is not finite is read as 0, by the features (core/mel.c and
core/diar.c) and by the VAD (core/vad.c). A finite sample of any size is safe too, though it is
not heard as anything useful. The VAD clamps samples to +-1e6, which keeps its
STFT finite. In the encoder's features a sample past about 1e17 overflows the
power spectrum to infinity and its log-mel to NaN, and the subsampling's first
ReLU (`v > 0 ? v : 0`, and its vector forms, which agree for a NaN) makes that 0. tests/pkfcheck runs 1e30 and -3e38 samples through the engine.

A model stores only finite floats, but hostile finite weights can still make
an intermediate overflow. An int8 quantizer turns a block containing a NaN or
infinity into zeros before any float is narrowed to an integer. tests/pkfcheck
runs such a model through the engine, and `make check-sanitize` verifies the
conversion under UBSan.

## Arithmetic and conversions

A value narrowed to a smaller type is first proven in range: the int8
quantizer's values are in [-127, 127] by construction. A two's complement
sample is decoded by arithmetic, not by converting an unsigned value to a
signed type, which C11 leaves to the implementation. Counts that come from a
caller (`n` samples, `cap` bytes of text, `cap` segments) are the caller's
contract, stated in the header that declares the function.

## Verification

`make check-c` runs both parsers on their corpora. tests/pkfcheck.c builds
every file with a writer of its own, written from core/pkf.h (it remakes
tests/data/tiny.pkf byte for byte), and runs: every truncation of a small file
with its size field as found and patched, the tiny model cut inside each
tensor and each table, each field of the header, a param, a descriptor, the
vocabulary and the metadata wrong in each way it can be, the binding failures,
20,000 random bit flips of everything before the tensor data, and the whole
engine on the tiny model and on the flipped models that still load. It runs
the same on tests/data/tiny-diar.pkf, a diarizer's, with that architecture's
params and tensors in place of a recognizer's: a vocabulary refused, the
rotary frequencies at 2 ulp kept and at 3 refused, weights whose arithmetic
overflows run, and the diarizer's engine at every length round a row's and a
chunk's edges, fed in pieces of every size, the same bits each way; and on
tests/data/tiny-embed.pkf, a speaker embedder's: each of its params out of
range or out of step with the tensors, tensors dropped and added, a negative
variance, a vocabulary refused, weights whose arithmetic overflows run, and
the embedder at every length up to 400 samples on one thread and three, the
same bits each way; and on tests/data/tiny-cohere.pkf, a Cohere Transcribe 2
model's: its params out of range or out of step, the word times' tensors
dropped one at a time (refused) and all together with their params (loaded,
and run without words), a table typed float and floats typed a table, every
kind of value a table holds out of its range or its order, 3,000 bit flips
inside the tables' data (which the 20,000 do not reach), and on every file
that loads the engine at lengths round a frame's and a subsampling's edges:
its tokens inside the vocabulary, its text UTF-8 at every cut, and the words
and times of its own tokens and of tokens it never wrote - every kind of
piece, ids past the vocabulary, more of them than a chunk holds - inside
the chunk and in order; a recording's chunks on three threads and on one,
the same tokens and times; and on tests/data/tiny-haas.pkf, a Haas TDT
model's: each of its params out of range, a decay rate of zero and one below
it, a byte piece of three bytes, the metadata it must have dropped one at a
time, a language and a context refused, the clean style on one thread and on
three, the same tokens and text, its tokens' words, and the text of stretches
joined where the second opens with a word mark, before a Japanese character
or a Latin word; and on tests/data/tiny-gigaam.pkf, a GigaAM
Multilingual RNN-T model's: each of its params out of range or out of step
with the stacks, FiLM mask, language count, or rotary frequencies, every
tensor dropped or resized, a frontend whose first convolution is wider than
its second (run, where under the sanitizers the second's patches wrote past
a scratch sized for the third's), weights whose arithmetic overflows run,
hostile samples, odd and even subsampled lengths, auto and explicit
languages, and multi-threaded and `--fast` runs bit-exact with one thread;
and its slim file, as the tiny model's: loaded with ANE=1 or QNN=1 and
running nothing without an encoder, refused without either, refused with
an encoder tensor added back or another tensor dropped, and its language
input as long as the whole file's.
tests/wavcheck.c runs every prefix of a valid WAV, each field of fmt wrong,
the widest legal frame and maximum 32- and 64-bit declared lengths, every
layout read from frames here and there against a front to back read, a seek
past the end and a file shorter than its header; and for AIFF, every supported type read against the WAV of the same samples, every
prefix of an AIFF and an AIFF-C, each 80-bit rate that is not one (each
refused for its own reason), each field of COMM and SSND wrong, chunk sizes
past the end of the file up to 2^32 - 1, and every bit of two files' headers
flipped. Disabling any one of the AIFF parser's checks makes a case fail.
`make check-sanitize` runs both under AddressSanitizer and
UndefinedBehaviorSanitizer.

In a build with QNN=1, tests/pkfcheck.c also writes the graph's header with
a writer of its own, from the description above, and runs pk_qnn_check, the
same checks check_head makes for read_cache, on:

- the header whole;
- the header cut at every length, each cut in a buffer of its own;
- each field wrong, one at a time, in a way that only its own check
  refuses;
- the binary's size a byte short, a byte long and none;
- a 4 GiB binary in a file to match.

Disabling any one of check_head's checks makes a case fail. With the
cut-header check off, ASan sees the read past the buffer. `make
check-sanitize QNN=1 QNN_SDK=…` runs these cases too.

`make fuzz` builds Clang/libFuzzer targets for the model bytes, WAV and AIFF
bytes, streaming resampler, the segment, chunk and caption state machines,
and inference over the tiny model with hostile weights and audio.
They run the same code as the library under AddressSanitizer and
UndefinedBehaviorSanitizer. The byte readers start from small valid files and
mutate them without a grammar; the state-machine target constructs inputs that
keep the public functions' pointer, capacity and ordering contracts. `make
fuzz-replay` runs every input in the corpora once, and `make fuzz-smoke`
runs a short coverage-guided campaign. tests/fuzz/README.md has the targets,
their oracles and the longer-running command.

A parser bug gets a case in its corpus in the change that fixes it, and the
case reaches the failing boundary rather than merely checking that something
was refused: disabling any one check in core/model.c makes a case fail, the
vocabulary's offset order under the sanitizers, which see the out-of-bounds
read that check prevents.
