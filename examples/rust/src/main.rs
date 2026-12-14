//! The library from Rust, through its own `extern "C"`: examples/transcribe.c
//! line for line, a WAV or AIFF file to its transcript, cut at its silences
//! when it is long.
//!
//!     make libpiquito.a
//!     cd examples/rust && cargo run --release -- ../../models/parakeet-tdt-0.6b-v2.pkf talk.wav
//!
//! prints each chunk as "start end text", the times in seconds. A 16 kHz file
//! only, as there; a third argument is an NPU's encoder, as there. build.rs
//! links libpiquito.a, the archive at the top of the tree (or the one in
//! PIQUITO_LIB_DIR), so the program is one binary that needs nothing beside it
//! but the model. No crate: the declarations below are core/piquito.h's and
//! core/wav.h's, written out by hand, and nothing checks them against the
//! headers - a type written wrong here is undefined behaviour there. A
//! binding to keep would have bindgen write them.
//!
//! An example of the wiring, not a crate. `make check-ffi` holds its
//! transcript to ./piquito-c's.

use std::ffi::{c_char, c_int, c_long, c_void, CStr, CString, OsStr};
use std::process::ExitCode;

const PK_VAD_SAMPLES: usize = 512;

// The opaque handles, each a type of its own so that one cannot be passed
// for another: Rust's idiom for a C struct whose fields are the library's.
#[repr(C)]
struct PkModel([u8; 0]);
#[repr(C)]
struct PkAsr([u8; 0]);
#[repr(C)]
#[allow(dead_code)]
struct PkDiar([u8; 0]);
#[repr(C)]
struct PkVad([u8; 0]);
#[repr(C)]
struct PkWav([u8; 0]);

// GPU acceleration status & introspection (core/piquito.h: pk_gpu_info).
// Exposed here for callers (CLI, server, GUI About dialog) querying whether
// opportunistic Vulkan GPU acceleration was adopted or declined.
#[repr(C)]
#[allow(dead_code)]
struct PkGpuInfo {
    status: c_int,     // 0=off, 1=none, 2=rejected, 3=active
    api: [c_char; 16], // "vulkan", or ""
    device: [c_char; 128],
    driver: [c_char; 64],
    tier: [c_char; 64],
    reason: [c_char; 160],
    gpu_gmac: f64,
    cpu_gmac: f64,
    exact: c_int,
    asr: c_int,  // in pk_gpu_describe's answer: auto runs Parakeet's encoder on it
    diar: c_int, // and the diarizer
}

// The structs the calls pass, field for field: #[repr(C)] lays them out as
// the C compiler does.
#[repr(C)]
#[derive(Default)]
struct PkWavInfo {
    rate: u32,
    channels: u32,
    format: u32,
    bytes: u32,
    frames: u64,
}

#[repr(C)]
#[derive(Default)]
struct PkSegParams {
    threshold: f64,
    neg_threshold: f64,
    min_speech_ms: f64,
    max_speech_s: f64,
    min_silence_ms: f64,
    speech_pad_ms: f64,
    min_silence_at_max_speech_ms: f64,
    use_max_poss_sil_at_max_speech: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PkSeg {
    start: i64,
    end: i64,
}

/// What was heard in a stretch: its text, and its words and tokens, which
/// this example leaves as the pointers they are.
#[repr(C)]
struct PkHeard {
    text: *const c_char,
    text_len: usize,
    language: *const c_char,
    words: *const c_void,
    n_words: c_long,
    toks: *const c_void,
    n_toks: c_long,
}

// A recording as the library reads it, a stretch at a time through `read`;
// pk_audio_floats makes one over samples in memory, which must outlive it.
// Its fields are C's to fill and read.
#[repr(C)]
#[allow(dead_code)]
struct PkAudio {
    n: i64,
    read: Option<unsafe extern "C" fn(*mut c_void, i64, *mut f32, usize) -> c_int>,
    arg: *mut c_void,
    // for a recording still being read; none for one in memory
    wait: Option<unsafe extern "C" fn(*mut c_void, i64) -> i64>,
}

extern "C" {
    fn pk_model_load(path: *const c_char, err: *mut c_char, errlen: usize) -> *mut PkModel;
    fn pk_model_rate(m: *const PkModel) -> c_int;
    fn pk_model_free(m: *mut PkModel);
    fn pk_wav_open(
        path: *const c_char,
        info: *mut PkWavInfo,
        err: *mut c_char,
        errlen: usize,
    ) -> *mut PkWav;
    fn pk_wav_read(w: *mut PkWav, out: *mut f32, n: usize) -> usize;
    fn pk_wav_close(w: *mut PkWav);
    fn pk_vad_new(m: *const PkModel) -> *mut PkVad;
    fn pk_vad_probs(v: *mut PkVad, x: *const f32, n: usize, probs: *mut f32);
    fn pk_vad_free(v: *mut PkVad);
    fn pk_seg_defaults(p: *mut PkSegParams);
    fn pk_segments(
        probs: *const f32,
        n: usize,
        rate: c_int,
        n_samples: i64,
        p: *const PkSegParams,
        out: *mut PkSeg,
        cap: usize,
    ) -> usize;
    fn pk_audio_floats(x: *const f32, n: usize) -> PkAudio;
    fn pk_chunks(
        x: *const PkAudio,
        speech: *const PkSeg,
        n_speech: usize,
        max_len: i64,
        out: *mut PkSeg,
    ) -> c_long;
    fn pk_asr_new(m: *const PkModel, threads: c_int) -> *mut PkAsr;
    fn pk_asr_use_encoder(
        a: *mut PkAsr,
        path: *const c_char,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    fn pk_asr_run(
        a: *mut PkAsr,
        x: *const f32,
        n: usize,
        ask: *const c_void,
        out: *mut PkHeard,
    ) -> c_long;
    fn pk_asr_free(a: *mut PkAsr);
    #[allow(dead_code)]
    fn pk_gpu_describe(out: *mut PkGpuInfo);
    #[allow(dead_code)]
    fn pk_asr_set_gpu(a: *mut PkAsr, mode: c_int) -> c_int;
    #[allow(dead_code)]
    fn pk_asr_gpu(a: *const PkAsr, out: *mut PkGpuInfo) -> c_int;
    #[allow(dead_code)]
    fn pk_diar_set_gpu(d: *mut PkDiar, mode: c_int) -> c_int;
    #[allow(dead_code)]
    fn pk_diar_gpu(d: *const PkDiar, out: *mut PkGpuInfo) -> c_int;
}

/// A path as the library takes one: UTF-8 on every system, which on Unix is
/// the name's bytes as they are.
fn c_path(p: &OsStr) -> CString {
    #[cfg(unix)]
    let bytes = std::os::unix::ffi::OsStrExt::as_bytes(p).to_vec();
    #[cfg(not(unix))]
    let bytes = p.to_str().expect("a path in Unicode").as_bytes().to_vec();
    CString::new(bytes).expect("a path without a NUL")
}

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().collect();
    if args.len() != 3 && args.len() != 4 {
        eprintln!("usage: transcribe MODEL.pkf FILE.wav [ENCODER]");
        return ExitCode::from(2);
    }
    // Every call into the library is unsafe to Rust, which cannot see what
    // C does with what it is given; the safety is the header's contract.
    unsafe {
        let mut err = [0 as c_char; 256];
        let m = pk_model_load(c_path(&args[1]).as_ptr(), err.as_mut_ptr(), err.len());
        if m.is_null() {
            eprintln!("{}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
            return ExitCode::from(1);
        }
        let rate = pk_model_rate(m) as usize;

        // the whole recording, as float in [-1, 1]
        let mut info = PkWavInfo::default();
        let w = pk_wav_open(
            c_path(&args[2]).as_ptr(),
            &mut info,
            err.as_mut_ptr(),
            err.len(),
        );
        if w.is_null() || info.rate as usize != rate {
            if w.is_null() {
                eprintln!("{}", CStr::from_ptr(err.as_ptr()).to_string_lossy());
            } else {
                eprintln!("want a 16 kHz file");
            }
            return ExitCode::from(1);
        }
        let mut x: Vec<f32> = Vec::new();
        let mut block = vec![0f32; 1 << 20];
        loop {
            let k = pk_wav_read(w, block.as_mut_ptr(), block.len());
            if k == 0 {
                break;
            }
            x.extend_from_slice(&block[..k]);
        }
        pk_wav_close(w);
        let n = x.len();

        // Silero's speech segments, ended at a pause of 64 ms, then chunks of
        // at most 30.72 s cut between them, the silence left out; a recording
        // that fits is one chunk. ./piquito-c cuts so (core/transcribe.c)
        let frames = n.div_ceil(PK_VAD_SAMPLES);
        let mut padded = x.clone();
        padded.resize(frames * PK_VAD_SAMPLES, 0.0);
        let mut probs = vec![0f32; frames];
        let mut seg = vec![PkSeg::default(); 2 * frames + 1];
        let v = pk_vad_new(m);
        pk_vad_probs(v, padded.as_ptr(), frames, probs.as_mut_ptr());
        let mut sp = PkSegParams::default();
        pk_seg_defaults(&mut sp);
        sp.min_silence_ms = 32.0; // two of Silero's 32 ms frames
        sp.max_speech_s = 30.72 - 0.06 - 0.1; // a segment and Silero's 30 ms pads fit in a chunk
        let max_len = (30.72 * rate as f64) as usize;
        let ns = pk_segments(
            probs.as_ptr(),
            frames,
            rate as c_int,
            n as i64,
            &sp,
            seg.as_mut_ptr(),
            seg.len(),
        );
        let mut chunk = vec![PkSeg::default(); 2 * ns + 2 + n / max_len];
        let rec = pk_audio_floats(x.as_ptr(), n); // x read in place
        let nc = pk_chunks(&rec, seg.as_ptr(), ns, max_len as i64, chunk.as_mut_ptr());
        if nc < 0 {
            eprintln!("out of memory");
            return ExitCode::from(1);
        }
        let nc = nc as usize;

        // each chunk through the transcriber, as NeMo would hear it as a file
        let a = pk_asr_new(m, 0);
        if let Some(e) = args.get(3) {
            if pk_asr_use_encoder(a, c_path(e).as_ptr(), err.as_mut_ptr(), err.len()) != 0 {
                eprintln!(
                    "{}: {}",
                    e.to_string_lossy(),
                    CStr::from_ptr(err.as_ptr()).to_string_lossy()
                );
                return ExitCode::from(1);
            }
        }
        let mut heard: PkHeard = std::mem::zeroed();
        for c in &chunk[..nc] {
            let xs = &x[c.start as usize..c.end as usize];
            let nt = pk_asr_run(a, xs.as_ptr(), xs.len(), std::ptr::null(), &mut heard);
            if nt < 0 {
                eprintln!("no transcript: out of memory, or the encoder could not run (a slim model has none of its own)");
                return ExitCode::from(1);
            }
            println!(
                "{:.2} {:.2} {}",
                c.start as f64 / rate as f64,
                c.end as f64 / rate as f64,
                CStr::from_ptr(heard.text).to_string_lossy()
            );
        }
        pk_asr_free(a);
        pk_vad_free(v);
        pk_model_free(m);
    }
    ExitCode::SUCCESS
}
