// The library from Node, through koffi: examples/transcribe.c line for line,
// a WAV or AIFF file to its transcript, cut at its silences when it is long.
//
//     make shared
//     cd examples/node && npm install
//     node transcribe.mjs ../../models/parakeet-tdt-0.6b-v2.pkf talk.wav
//
// prints each chunk as "start end text", the times in seconds. A 16 kHz file
// only, as there; a third argument is an NPU's encoder, as there. Node has no
// foreign-function interface of its own; koffi is one, and reads C prototypes
// as written in core/piquito.h and core/wav.h. The library is the one
// `make shared` leaves at the top of the tree, or the file PIQUITO_LIB names.
//
// An example of the wiring, not a package. `make check-ffi` holds its
// transcript to ./piquito-c's.
import koffi from "koffi";
import { fileURLToPath } from "node:url";

const name =
  { darwin: "libpiquito.dylib", win32: "libpiquito.dll" }[process.platform] ??
  "libpiquito.so";
const lib = koffi.load(
  process.env.PIQUITO_LIB ??
    fileURLToPath(new URL(`../../${name}`, import.meta.url)),
);

// The handles are opaque, and the structs field for field as the headers
// declare them: koffi lays a struct out as the C compiler does. _Out_ marks
// a pointer the call writes through: koffi hands back what it wrote, into
// the object or one-element array passed for it.
koffi.opaque("pk_model");
koffi.opaque("pk_asr");
koffi.opaque("pk_vad");
koffi.opaque("pk_wav");
koffi.struct("pk_wav_info", {
  rate: "uint32_t",
  channels: "uint32_t",
  format: "uint32_t",
  bytes: "uint32_t",
  frames: "uint64_t",
});
koffi.struct("pk_seg_params", {
  threshold: "double",
  neg_threshold: "double",
  min_speech_ms: "double",
  max_speech_s: "double",
  min_silence_ms: "double",
  speech_pad_ms: "double",
  min_silence_at_max_speech_ms: "double",
  use_max_poss_sil_at_max_speech: "int",
});
// What was heard in a stretch: its text, and its words and tokens, which
// this example leaves as the pointers they are
koffi.struct("pk_heard", {
  text: "const char *",
  text_len: "size_t",
  language: "const char *",
  words: "void *",
  n_words: "long",
  toks: "void *",
  n_toks: "long",
});
// A recording as the library reads it, a stretch at a time through read;
// pk_audio_floats makes one over samples in memory, which must outlive it.
// (wait is for a recording still being read; none for one in memory).
koffi.struct("pk_audio", {
  n: "int64_t",
  read: "void *",
  arg: "void *",
  wait: "void *",
});

// A pk_seg is two int64_t, start and end, so an array of them is passed as
// int64_t * over a BigInt64Array: the same bytes, read in place. Samples and
// probabilities are Float32Arrays, passed as float *; a subarray passes its
// part of the memory, not a copy.
const pk = {
  model_load: lib.func(
    "pk_model *pk_model_load(const char *path, char *err, size_t errlen)",
  ),
  model_rate: lib.func("int pk_model_rate(const pk_model *m)"),
  model_free: lib.func("void pk_model_free(pk_model *m)"),
  wav_open: lib.func(
    "pk_wav *pk_wav_open(const char *path, _Out_ pk_wav_info *info, char *err, size_t errlen)",
  ),
  wav_read: lib.func("size_t pk_wav_read(pk_wav *w, float *out, size_t n)"),
  wav_close: lib.func("void pk_wav_close(pk_wav *w)"),
  vad_new: lib.func("pk_vad *pk_vad_new(const pk_model *m)"),
  vad_probs: lib.func(
    "void pk_vad_probs(pk_vad *v, const float *x, size_t n, float *probs)",
  ),
  vad_free: lib.func("void pk_vad_free(pk_vad *v)"),
  seg_defaults: lib.func("void pk_seg_defaults(_Out_ pk_seg_params *p)"),
  segments: lib.func(
    "size_t pk_segments(const float *probs, size_t n, int rate, int64_t n_samples, " +
      "const pk_seg_params *p, int64_t *out, size_t cap)",
  ),
  audio_floats: lib.func("pk_audio pk_audio_floats(const float *x, size_t n)"),
  chunks: lib.func(
    "long pk_chunks(const pk_audio *x, const int64_t *speech, size_t n_speech, " +
      "int64_t max_len, int64_t *out)",
  ),
  asr_new: lib.func("pk_asr *pk_asr_new(const pk_model *m, int threads)"),
  asr_use_encoder: lib.func(
    "int pk_asr_use_encoder(pk_asr *a, const char *path, char *err, size_t errlen)",
  ),
  asr_run: lib.func(
    "long pk_asr_run(pk_asr *a, const float *x, size_t n, void *ask, _Out_ pk_heard *out)",
  ),
  asr_free: lib.func("void pk_asr_free(pk_asr *a)"),
};
const PK_VAD_SAMPLES = 512;

// a NUL-terminated string in a buffer, as UTF-8
const cstr = (buf) => buf.toString("utf8", 0, buf.indexOf(0));

function main(argv) {
  if (argv.length !== 2 && argv.length !== 3) {
    console.error("usage: transcribe.mjs MODEL.pkf FILE.wav [ENCODER]");
    return 2;
  }
  // The library's paths are UTF-8 on every system, as koffi passes a string.
  const err = Buffer.alloc(256);
  const m = pk.model_load(argv[0], err, err.length);
  if (!m) {
    console.error(cstr(err));
    return 1;
  }
  const rate = pk.model_rate(m);

  // the whole recording, as float in [-1, 1]
  const info = {};
  const w = pk.wav_open(argv[1], info, err, err.length);
  if (!w || info.rate !== rate) {
    console.error(w ? "want a 16 kHz file" : cstr(err));
    return 1;
  }
  const blocks = [];
  let n = 0;
  for (;;) {
    const block = new Float32Array(1 << 20);
    const k = pk.wav_read(w, block, block.length);
    if (k === 0) break;
    blocks.push(block.subarray(0, k));
    n += k;
  }
  pk.wav_close(w);
  const x = new Float32Array(n);
  blocks.reduce((at, b) => (x.set(b, at), at + b.length), 0);

  // Silero's speech segments, ended at a pause of 64 ms, then chunks of
  // at most 30.72 s cut between them, the silence left out; a recording
  // that fits is one chunk. ./piquito-c cuts so (core/transcribe.c)
  const frames = Math.ceil(n / PK_VAD_SAMPLES);
  const padded = new Float32Array(frames * PK_VAD_SAMPLES);
  padded.set(x);
  const probs = new Float32Array(frames);
  const seg = new BigInt64Array(2 * (2 * frames + 1));
  const v = pk.vad_new(m);
  pk.vad_probs(v, padded, frames, probs);
  const sp = {};
  pk.seg_defaults(sp);
  sp.min_silence_ms = 32; // two of Silero's 32 ms frames
  sp.max_speech_s = 30.72 - 0.06 - 0.1; // a segment and Silero's 30 ms pads fit in a chunk
  const maxLen = Math.trunc(30.72 * rate);
  const ns = pk.segments(probs, frames, rate, n, sp, seg, seg.length / 2);
  const chunk = new BigInt64Array(2 * (2 * ns + 2 + Math.floor(n / maxLen)));
  const rec = pk.audio_floats(x, n); // x read in place
  const nc = pk.chunks(rec, seg, ns, maxLen, chunk);
  if (nc < 0) {
    console.error("out of memory");
    return 1;
  }

  // each chunk through the transcriber, as NeMo would hear it as a file.
  // A call holds Node's thread until it returns, here as long as the
  // chunk takes; a server would make it with koffi's async form instead,
  // pk.asr_run.async(...), which runs it on a worker thread.
  const a = pk.asr_new(m, 0);
  if (argv.length === 3 && pk.asr_use_encoder(a, argv[2], err, err.length)) {
    console.error(`${argv[2]}: ${cstr(err)}`);
    return 1;
  }
  const heard = {};
  for (let i = 0; i < nc; i++) {
    const start = Number(chunk[2 * i]),
      end = Number(chunk[2 * i + 1]);
    const nt = pk.asr_run(a, x.subarray(start, end), end - start, null, heard);
    if (nt < 0) {
      console.error(
        "no transcript: out of memory, or the encoder could not run (a slim model has none of its own)",
      );
      return 1;
    }
    process.stdout.write(
      `${(start / rate).toFixed(2)} ${(end / rate).toFixed(2)} ${heard.text}\n`,
    );
  }
  pk.asr_free(a);
  pk.vad_free(v);
  pk.model_free(m);
  return 0;
}

process.exitCode = main(process.argv.slice(2));
