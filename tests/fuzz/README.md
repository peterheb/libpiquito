# Fuzzing

The fuzzers are a development check built with Clang's libFuzzer, ASan and
UBSan, on Linux or macOS (`wav_bytes` needs POSIX's `fmemopen`). They add
no dependency to libpiquito itself.

```
make fuzz                         # build and make the seed corpora
make fuzz-replay                  # every input in the corpora once
make fuzz-smoke FUZZ_TIME=30      # every target for about 30 seconds
make fuzz-run FUZZ=wav_bytes FUZZ_TIME=3600
```

Their live corpora are under `build/fuzz/corpus`, which git ignores and
`make clean` and `make remote` leave alone. A crash is
reproduced with the command libFuzzer prints and minimized with
`-minimize_crash=1`. Its fix also gets a focused case in the ordinary check
that owns the rule; a parser finding belongs in `pkfcheck.c` or `wavcheck.c`,
not only in an opaque corpus file.

## A box that fuzzes for good

`tests/fuzz/campaign.sh` runs every target at once in hour-long cycles.
Each target gets its share of the workers. What crashed is replayed and
grouped by its sanitizer's kind and first three frames in the tree. The
first input of each group goes to `findings/` and the rest are counted.
Each corpus is minimized with `-merge=1`, and `STATUS` is written. Its
defaults suit 16 threads and 32 GB; its head lists what can be changed.
On Linux, a user unit keeps it running:

```
# ~/.config/systemd/user/piquito-fuzz.service
[Unit]
Description=libpiquito fuzzing
[Service]
ExecStart=%h/libpiquito/tests/fuzz/campaign.sh
Environment=UPDATE=1
Nice=10
Restart=on-failure
RestartSec=60
[Install]
WantedBy=default.target
```

`systemctl --user enable --now piquito-fuzz`, then `loginctl enable-linger`
so it runs without a login. `cat ~/piquito-fuzz/STATUS` shows it. A finding
is reproduced with `build/fuzz/<target> findings/<id>/input`.

## Targets

- `pkf_bytes` sends arbitrary bytes through `pk_pkf_validate` and, once they
  are byte-valid, through the semantic model binder. A model the binder
  accepts is inspected through the public metadata and vocabulary API. Its
  4 MB input limit holds the complete 1.2 MB tiny model while keeping
  mutations cheap; the format's size arithmetic itself remains covered by
  `pkfcheck.c`'s synthetic maximum fields.
- `wav_bytes` opens the same WAV or AIFF bytes three times. Mono reads of one
  and 4096 frames must be bit-identical, and interleaved reads of seven frames
  must contain the same frames and average to the mono result. The target
  includes core/wav.c and hands its parser an `fmemopen` stream, so the
  library keeps one way in and no iteration writes a file. On Linux it opens
  them a fourth time as a memfd, a regular file in memory, which
  `pk_wav_seekable` takes: its frames and status must be the front to back
  read's, and a read from each of five frames that read's samples there. And
  the `fmemopen` stream, which can't seek, has its samples copied into an
  empty memfd (`pk_wav_spool`, as piquito-c copies a pipe's), which must give
  the same.
- `resample` makes bounded rate pairs and arbitrary float bit patterns. The
  output sent in one call and in fuzz-selected pieces must have the same bits,
  the documented room must bound every call, and the final count must be
  `ceil(to * input / from)`. A run started at a fuzz-picked output
  (`pk_resampler_seek`) must give the whole run's bits from there on.
- `state` selects probabilities and segmentation parameters, a valid sorted
  speech layout and audio, or caption words and timings. It checks capacity
  independence, ordered and bounded output, speech coverage, and caption cue
  coverage. Invalid pointers, undersized caller buffers and unsorted speech
  are outside the public contracts and are not generated.
- `diar` loads the synthetic tiny diarizer once (`PK_FUZZ_DIAR`, by default
  tests/data/tiny-diar.pkf). Its engine case takes exact float bit patterns
  as a recording: heard whole and in fuzz-selected pieces it must give the
  same rows, bit for bit, every probability in [0, 1]; stopped by its
  function at a fuzz-picked row, it must hear the recording again as if it
  had not. Its speakers case sends rows of probabilities and words of any
  place and length through `pk_speakers` and `pk_speaker_segments`, the
  second in exactly the room piquito.h asks for.
- `audio_pipeline` loads the synthetic tiny model once and interprets every
  remaining four bytes as an exact float bit pattern. It checks ASR token,
  text and word contracts; VAD batch and frame-at-a-time identity; segment and
  chunk bounds; and, on selected inputs, transcribes every derived chunk.
- `model_semantic` treats its first bytes as typed patches to the tiny model:
  arbitrary q8 weights, finite float tensors, bounded durations and
  `max_symbols`, and same-size ASCII changes to pieces and metadata. The
  patch language preserves the file layout so most inputs reach inference;
  the remaining bytes are exact float audio samples. This is deliberately a
  slower target than `pkf_bytes`.

The fast targets link only `backend/ref`: their coverage does not change with
the host CPU, and failures reproduce anywhere. Native vector instructions
are checked separately against ref's bits.
