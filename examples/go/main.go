// The library from Go, through cgo: examples/transcribe.c line for line, a
// WAV or AIFF file to its transcript, cut at its silences when it is long.
//
//	make libpiquito.a
//	cd examples/go && go build && ./transcribe ../../models/parakeet-tdt-0.6b-v2.pkf talk.wav
//
// prints each chunk as "start end text", the times in seconds. A 16 kHz file
// only, as there; a third argument is an NPU's encoder, as there. It links
// libpiquito.a, the archive at the top of the tree, so the program is one
// binary that needs nothing beside it but the model: cgo reads core/piquito.h
// and core/wav.h for the types, and Go's compiler checks each call against
// them.
//
// An example of the wiring, not a package. `make check-ffi` holds its
// transcript to ./piquito-c's.
package main

/*
#cgo CFLAGS: -I${SRCDIR}/../../core
#cgo LDFLAGS: ${SRCDIR}/../../libpiquito.a -lm -lpthread
// dlopen for opportunistic Vulkan GPU loading (VULKAN=1, default on Linux)
#cgo linux LDFLAGS: -ldl
// what the archive calls: Metal in a Mac's default build, Core ML when make
// ANE=1 built it; every macOS Go runs on has them, and a binary of an archive
// without one loads it unused
#cgo darwin LDFLAGS: -framework Metal -framework CoreML -framework Foundation
// static, as the Makefile links ./piquito-c on Windows: winpthreads in the
// binary rather than MSYS2's DLL, so it runs outside MSYS2's shell
#cgo windows LDFLAGS: -static
#include <stdlib.h>
#include "piquito.h"
#include "wav.h"
*/
import "C"

import (
	"fmt"
	"os"
	"runtime"
	"unsafe"
)

// floats is s as C's float *: its memory, not a copy. cgo lets C have Go
// memory for the call, as long as that memory holds no Go pointers, which
// a []float32 does not.
func floats(s []float32) *C.float {
	if len(s) == 0 {
		return nil
	}
	return (*C.float)(&s[0])
}

func main() {
	if len(os.Args) != 3 && len(os.Args) != 4 {
		fmt.Fprintln(os.Stderr, "usage: transcribe MODEL.pkf FILE.wav [ENCODER]")
		os.Exit(2)
	}
	encoder := ""
	if len(os.Args) == 4 {
		encoder = os.Args[3]
	}
	os.Exit(run(os.Args[1], os.Args[2], encoder))
}

func run(modelPath, wavPath, encoder string) int {
	// The library's paths are UTF-8 on every system, and a Go string is
	// one: os.Args has Windows' UTF-16 command line as UTF-8, whole.
	var err [256]C.char
	cpath := C.CString(modelPath)
	defer C.free(unsafe.Pointer(cpath))
	m := C.pk_model_load(cpath, &err[0], C.size_t(len(err)))
	if m == nil {
		fmt.Fprintln(os.Stderr, C.GoString(&err[0]))
		return 1
	}
	rate := int(C.pk_model_rate(m))

	// the whole recording, as float in [-1, 1]
	var info C.pk_wav_info
	cwav := C.CString(wavPath)
	defer C.free(unsafe.Pointer(cwav))
	w := C.pk_wav_open(cwav, &info, &err[0], C.size_t(len(err)))
	if w == nil || int(info.rate) != rate {
		if w != nil {
			fmt.Fprintln(os.Stderr, "want a 16 kHz file")
		} else {
			fmt.Fprintln(os.Stderr, C.GoString(&err[0]))
		}
		return 1
	}
	var x []float32
	block := make([]float32, 1<<20)
	for {
		k := int(C.pk_wav_read(w, floats(block), C.size_t(len(block))))
		if k == 0 {
			break
		}
		x = append(x, block[:k]...)
	}
	C.pk_wav_close(w)
	n := len(x)

	// Silero's speech segments, ended at a pause of 64 ms, then chunks of
	// at most 30.72 s cut between them, the silence left out; a recording
	// that fits is one chunk. ./piquito-c cuts so (core/transcribe.c)
	frames := (n + C.PK_VAD_SAMPLES - 1) / C.PK_VAD_SAMPLES
	padded := make([]float32, frames*C.PK_VAD_SAMPLES)
	copy(padded, x)
	probs := make([]float32, frames)
	seg := make([]C.pk_seg, 2*frames+1)
	v := C.pk_vad_new(m)
	C.pk_vad_probs(v, floats(padded), C.size_t(frames), floats(probs))
	var sp C.pk_seg_params
	C.pk_seg_defaults(&sp)
	sp.min_silence_ms = 32               // two of Silero's 32 ms frames
	sp.max_speech_s = 30.72 - 0.06 - 0.1 // a segment and Silero's 30 ms pads fit in a chunk
	maxLen := int(30.72 * float64(rate))
	ns := int(C.pk_segments(floats(probs), C.size_t(frames), C.int(rate), C.int64_t(n), &sp, &seg[0], C.size_t(len(seg))))
	chunk := make([]C.pk_seg, 2*ns+2+n/maxLen)
	// the recording as the library reads it, x read in place: a pk_audio
	// keeps x's address past the call that made it, which cgo allows of
	// memory pinned for as long
	var pin runtime.Pinner
	if n > 0 {
		pin.Pin(&x[0])
	}
	defer pin.Unpin()
	rec := C.pk_audio_floats(floats(x), C.size_t(n))
	nc := int(C.pk_chunks(&rec, &seg[0], C.size_t(ns), C.int64_t(maxLen), &chunk[0]))
	if nc < 0 {
		fmt.Fprintln(os.Stderr, "out of memory")
		return 1
	}

	// each chunk through the transcriber, as NeMo would hear it as a file;
	// the transcriber runs its own threads, and a cgo call holds only the
	// goroutine that makes it
	a := C.pk_asr_new(m, 0)
	if encoder != "" {
		cenc := C.CString(encoder)
		defer C.free(unsafe.Pointer(cenc))
		if C.pk_asr_use_encoder(a, cenc, &err[0], C.size_t(len(err))) != 0 {
			fmt.Fprintf(os.Stderr, "%s: %s\n", encoder, C.GoString(&err[0]))
			return 1
		}
	}
	var heard C.pk_heard
	for _, c := range chunk[:nc] {
		xs := x[c.start:c.end]
		nt := C.pk_asr_run(a, floats(xs), C.size_t(len(xs)), nil, &heard)
		if nt < 0 {
			fmt.Fprintln(os.Stderr, "no transcript: out of memory, or the encoder could not run (a slim model has none of its own)")
			return 1
		}
		fmt.Printf("%.2f %.2f %s\n", float64(c.start)/float64(rate), float64(c.end)/float64(rate), C.GoString(heard.text))
	}
	C.pk_asr_free(a)
	C.pk_vad_free(v)
	C.pk_model_free(m)
	return 0
}
