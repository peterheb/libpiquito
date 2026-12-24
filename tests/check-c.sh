#!/bin/sh
# make check-c's commands (the Makefile says what each one holds), as a
# script so that a board without make runs the same ones: an Android device,
# over adb (tests/adb.sh). Run from anywhere with the programs built; MODEL
# is the model kcheck and the test.wav checks use. The first failure ends
# the run, as it ends make's. tests/check-c.ps1 has the same commands for
# Windows without sh, and a check added here goes there too.
cd "$(dirname "$0")/.." || exit 1
MODEL=${MODEL:-models/parakeet-tdt-0.6b-v2.pkf}
TINY=tests/data/tiny.pkf
TINY_DIAR=tests/data/tiny-diar.pkf
TINY_EMBED=tests/data/tiny-embed.pkf
TINY_COHERE=tests/data/tiny-cohere.pkf
TINY_GIGAAM=tests/data/tiny-gigaam.pkf
TINY_HAAS=tests/data/tiny-haas.pkf
# A --json document without the one line a release changes, the engine's
# version: what tests/data's documents are kept as
doc() { grep -v '^  "engine": '; }

run() {
    echo "$*"
    "$@" || exit 1
}
run ./tests/mathcheck
run ./tests/kcheck "$MODEL"
run ./tests/poolcheck
run ./tests/vkcheck
run ./tests/cucheck
run ./tests/mtlcheck
run ./tests/q8check
run ./tests/pkfcheck $TINY tests/pkfcheck.wav
run ./tests/pkfcheck $TINY_DIAR
run ./tests/pkfcheck $TINY_EMBED
run ./tests/pkfcheck $TINY_COHERE
run ./tests/pkfcheck $TINY_GIGAAM
run ./tests/pkfcheck $TINY_HAAS
run ./tests/wavcheck tests/wavcheck.tmp
run ./tests/pathcheck $TINY
run ./tests/capcheck
run ./tests/langcheck
run ./tests/markcheck
run ./tests/editioncheck tests/editions.tsv
run ./tests/editioncheck tests/editions-rules.tsv
run ./tests/editioncheck --best tests/best.tsv
run ./tests/editioncheck --best-rules tests/best-rules.tsv
run ./tests/editioncheck --bolts tests/bolts.tsv
run ./tests/probecheck tests/hybrid.tsv
run ./tests/chunkcheck
run env PIQUITO_GPU=0 ./tests/transcheck "$MODEL" tests/data/test.wav
run env PIQUITO_GPU=0 ./tests/growcheck "$MODEL" tests/data/test.wav
run env PIQUITO_GPU=0 ./tests/sentcheck "$MODEL" tests/data/test.wav
run ./tests/voicecheck

./piquito-c -m $TINY --json tests/pkfcheck.wav > tests/pkfcheck.json \
  && ./piquito-c -m $TINY --srt tests/pkfcheck.wav > /dev/null \
  && ./piquito-c -m $TINY tests/pkfcheck.wav tests/pkfcheck.wav > /dev/null \
  && ./piquito-c -m $TINY --fast tests/pkfcheck.wav > /dev/null \
  && echo "piquito-c: the tiny model through the CLI, chunked, four ways" \
  || { echo "piquito-c: FAIL on the tiny model"; exit 1; }
./piquito-c -m $TINY --diarizer $TINY_DIAR --json tests/pkfcheck.wav > /dev/null \
  && ./piquito-c -m $TINY --diarizer $TINY_DIAR tests/pkfcheck.wav tests/pkfcheck.wav > /dev/null \
  && ./piquito-c -m $TINY --diarizer $TINY_DIAR --srt tests/pkfcheck.wav > /dev/null \
  && ./piquito-c --diarizer $TINY_DIAR speakers --json tests/pkfcheck.wav > /dev/null \
  && ./piquito-c --diarizer $TINY_DIAR probs tests/pkfcheck.wav > /dev/null \
  && echo "piquito-c --speakers: the tiny models through the CLI, five ways" \
  || { echo "piquito-c: FAIL on the tiny models with --speakers"; exit 1; }
# a recording with no samples is refused, and the files beside it are heard;
# a name that is not UTF-8, where the file system takes one, is written with
# U+FFFD in its place, so that --json is JSON
e=tests/empty.wav
printf 'RIFF\044\000\000\000WAVEfmt \020\000\000\000\001\000\001\000\200\076\000\000\000\175\000\000\002\000\020\000data\000\000\000\000' > $e
./piquito-c --json -m $TINY $e > tests/empty.out 2> /dev/null; r=$?
[ $r = 1 ] && [ ! -s tests/empty.out ] && ./piquito-c -m $TINY $e tests/pkfcheck.wav > tests/empty.out 2> /dev/null; r=$?
[ $r = 1 ] && [ -s tests/empty.out ]; r=$?
b=$(printf 'tests/bad\377name.wav')
case $(uname -s) in MINGW*|MSYS*|UCRT*|CLANG*|CYGWIN*) w=1;; *) w=0;; esac  # their cp renames it to one that is
if [ $r = 0 ] && [ $w = 0 ] && cp tests/pkfcheck.wav "$b" 2> /dev/null; then
  ./piquito-c --json -m $TINY "$b" | grep -q "$(printf '"file": "bad\357\277\275name.wav"')"; r=$?
fi
rm -f $e tests/empty.out "$b"
[ $r = 0 ] && echo "piquito-c: a recording with no samples refused, a name that is not UTF-8 written as JSON" \
  || { echo "piquito-c: FAIL on a recording with no samples, or a name that is not UTF-8"; exit 1; }
# the WAV keeps its own name, which --json writes, in a folder named past ASCII
d="tests/pathcheck-tést-ñ-я"; mkdir -p "$d" && cp $TINY "$d/tiny-é.pkf" && cp tests/pkfcheck.wav "$d/pkfcheck.wav" \
  && ./piquito-c -m "$d/tiny-é.pkf" --json "$d/pkfcheck.wav" | cmp -s - tests/pkfcheck.json \
  && PIQUITO_MODEL="$d/tiny-é.pkf" ./piquito-c --json "$d/pkfcheck.wav" | cmp -s - tests/pkfcheck.json; r=$?; rm -rf "$d"
[ $r = 0 ] && echo "piquito-c: a model and a WAV named past ASCII, from its command line and \$PIQUITO_MODEL" \
  || { echo "piquito-c: FAIL on a model and a WAV named past ASCII"; exit 1; }
rm -f tests/pkfcheck.wav tests/pkfcheck.json

./piquito-c probs -m "$MODEL" tests/data/test.wav | cmp -s - tests/data/test.probs.txt \
  && echo "test.wav: VAD probabilities are vadito's, bit for bit" \
  || { echo "test.wav: FAIL - VAD probabilities differ from tests/data/test.probs.txt"; exit 1; }
# a voice's embedding: the tiny embedder's (its odd shapes) and B4's, each
# 2 s and 4 s of test.wav, ref's numbers on one thread and on every core, and
# the cosine between two excerpts printed
./piquito-c embed -m $TINY_EMBED --at 10 --seconds 2 tests/data/test.wav | cmp -s - tests/data/test.tiny-embed.txt \
  && ./piquito-c embed -t 1 -m $TINY_EMBED --at 10 --seconds 2 tests/data/test.wav | cmp -s - tests/data/test.tiny-embed.txt \
  && ./piquito-c embed --cosine -m $TINY_EMBED --seconds 2 tests/data/test.wav tests/data/test.wav | grep -q '	1.000000$' \
  && echo "piquito-c embed: the tiny embedder's numbers are ref's" \
  || { echo "piquito-c embed: FAIL - the tiny embedder's differ from tests/data/test.tiny-embed.txt"; exit 1; }
f=models/redimnet2-b4-vox2-lm.pkf
if [ ! -f $f ]; then echo "test.wav: no $f - skipped"
else
  ./piquito-c embed -m $f --at 20 --seconds 4 tests/data/test.wav | cmp -s - tests/data/test.b4.txt \
    && ./piquito-c embed -t 1 -m $f --at 20 --seconds 4 tests/data/test.wav | cmp -s - tests/data/test.b4.txt \
    && echo "test.wav: B4's embedding of 4 s is ref's" \
    || { echo "test.wav: FAIL - B4's embedding differs from tests/data/test.b4.txt"; exit 1; }
fi
# A Cohere Transcribe 2 model's words and their times, in the JSON document: the
# tiny model's (its odd shapes), and nano's, each the bytes ref wrote, on
# every thread and on one. Twelve threads give the tiny model's three
# unequal chunks a lane each, even on a small CPU.
./piquito-c -m $TINY_COHERE --json tests/data/test.wav | doc | cmp -s - tests/data/test.tiny-cohere.json \
  && ./piquito-c -t 1 -m $TINY_COHERE --json tests/data/test.wav | doc | cmp -s - tests/data/test.tiny-cohere.json \
  && ./piquito-c --cpu -t 12 -m $TINY_COHERE --json tests/data/test.wav | doc | cmp -s - tests/data/test.tiny-cohere.json \
  && ./piquito-c -m $TINY_COHERE tests/data/test.wav tests/data/test.wav > /dev/null \
  && echo "piquito-c: the tiny Cohere model's words and times are ref's" \
  || { echo "piquito-c: FAIL - the tiny Cohere model's differ from tests/data/test.tiny-cohere.json"; exit 1; }
# A Haas TDT model's, the tiny one's, in its clean style: the bytes ref
# wrote, on every thread, on one, and with a lane a chunk
./piquito-c --cpu --clean -m $TINY_HAAS --json tests/data/test.wav | doc | cmp -s - tests/data/test.tiny-haas.json \
  && ./piquito-c --cpu -t 1 --clean -m $TINY_HAAS --json tests/data/test.wav | doc | cmp -s - tests/data/test.tiny-haas.json \
  && ./piquito-c --cpu -t 12 --clean -m $TINY_HAAS --json tests/data/test.wav | doc | cmp -s - tests/data/test.tiny-haas.json \
  && echo "piquito-c: the tiny Haas model's words and times are ref's" \
  || { echo "piquito-c: FAIL - the tiny Haas model's differ from tests/data/test.tiny-haas.json"; exit 1; }
# On the CPU a chunk takes the slot of one handed over (core/cohere.c,
# co_run_chunks_cpu). Eight-second chunks of test.wav, more than the slots:
# through five slots on two lanes, two slots on one thread and three on one
# lane, each the document of a chunk at a time; and down a pipe, where the
# batch grows as chunks are handed over, through five slots on two lanes and
# three on one, each the pipe's document of a chunk at a time.
one=$(PIQUITO_COHERE_BATCH=1 ./piquito-c --cpu -m $TINY_COHERE --max-chunk 8 --json tests/data/test.wav | doc)
piped=$(PIQUITO_COHERE_BATCH=1 ./piquito-c --cpu -m $TINY_COHERE --max-chunk 8 --json - < tests/data/test.wav | doc)
[ "$(PIQUITO_COHERE_BATCH=5 PIQUITO_COHERE_LANES=2 ./piquito-c --cpu -t 12 -m $TINY_COHERE --max-chunk 8 --json tests/data/test.wav | doc)" = "$one" ] \
  && [ "$(PIQUITO_COHERE_BATCH=2 ./piquito-c --cpu -t 1 -m $TINY_COHERE --max-chunk 8 --json tests/data/test.wav | doc)" = "$one" ] \
  && [ "$(PIQUITO_COHERE_BATCH=3 PIQUITO_COHERE_LANES=1 ./piquito-c --cpu -t 4 -m $TINY_COHERE --max-chunk 8 --json tests/data/test.wav | doc)" = "$one" ] \
  && [ "$(PIQUITO_COHERE_BATCH=5 PIQUITO_COHERE_LANES=2 ./piquito-c --cpu -t 12 -m $TINY_COHERE --max-chunk 8 --json - < tests/data/test.wav | doc)" = "$piped" ] \
  && [ "$(PIQUITO_COHERE_BATCH=3 PIQUITO_COHERE_LANES=1 ./piquito-c --cpu -t 4 -m $TINY_COHERE --max-chunk 8 --json - < tests/data/test.wav | doc)" = "$piped" ] \
  && echo "piquito-c: the tiny Cohere model's chunks, taking freed slots, are a chunk at a time's" \
  || { echo "piquito-c: FAIL - the tiny Cohere model's chunks differ through fewer slots than chunks"; exit 1; }
f=models/cohere-transcribe-2.0-nano.pkf
if [ ! -f $f ]; then echo "test.wav: no $f - skipped"
else
  ./piquito-c --cpu -m $f --json tests/data/test.wav | doc | cmp -s - tests/data/test.cohere-nano.json \
    && ./piquito-c --cpu -t 1 -m $f --json tests/data/test.wav | doc | cmp -s - tests/data/test.cohere-nano.json \
    && echo "test.wav: Cohere nano's document is ref's, every word and time" \
    || { echo "test.wav: FAIL - Cohere nano's subtitles differ from tests/data/test.cohere-nano.json"; exit 1; }
  # Words of text without spaces, from nano's own tokens (tests/data/
  # cocheck.in, a chunk a line) for two of FLEURS's recordings: a Chinese
  # one with characters in byte pieces (采 阻 宗 增), a Japanese one with
  # marks inside a name (・), and a mixed Chinese/English chunk (where Latin
  # outnumbers CJK, as after a language-switch retry); and the word mark
  # alone, which Cohere writes for a chunk with no words in it, and the same
  # after a chunk's last word, which make no word (an empty one shows as
  # "∅"); "+" joins two with no space in tests/data/cocheck.words
  ./tests/cocheck $f --words < tests/data/cocheck.in | cmp -s - tests/data/cocheck.words \
    && echo "cocheck: Chinese and Japanese tokens make whole words, their marks with them, and a lone mark none" \
    || { echo "cocheck: FAIL - nano's words differ from tests/data/cocheck.words"; exit 1; }
fi
# A GigaAM Multilingual RNN-T model's words and times: the tiny model's on
# every thread, on one, on three lanes, with --fast, and with --language
./piquito-c -m $TINY_GIGAAM --json tests/data/test.wav | doc | cmp -s - tests/data/test.tiny-gigaam.json \
  && ./piquito-c -t 1 -m $TINY_GIGAAM --json tests/data/test.wav | doc | cmp -s - tests/data/test.tiny-gigaam.json \
  && ./piquito-c --cpu -t 12 -m $TINY_GIGAAM --json tests/data/test.wav | doc | cmp -s - tests/data/test.tiny-gigaam.json \
  && ./piquito-c --fast -m $TINY_GIGAAM tests/data/test.wav > /dev/null \
  && ./piquito-c --language ru -m $TINY_GIGAAM tests/data/test.wav > /dev/null \
  && echo "piquito-c: the tiny GigaAM model's words and times are ref's" \
  || { echo "piquito-c: FAIL - the tiny GigaAM model's differ from tests/data/test.tiny-gigaam.json"; exit 1; }
for v in v2 v3; do f=models/parakeet-tdt-0.6b-$v.pkf
  if [ ! -f $f ]; then echo "test.wav: no $f - skipped"; continue; fi
  ./piquito-c --cpu --json -m $f tests/data/test.wav | doc | cmp -s - tests/data/test.$v.json \
    && echo "test.wav: $v transcript is ref's, every token and time" \
    || { echo "test.wav: FAIL - $v transcript differs from tests/data/test.$v.json"; exit 1; }
  ./piquito-c --cpu --fast --json -m $f tests/data/test.wav | doc | cmp -s - tests/data/test.$v.fast.json \
    && echo "test.wav: $v transcript in the fast mode is ref's" \
    || { echo "test.wav: FAIL - $v --fast transcript differs from tests/data/test.$v.fast.json"; exit 1; }
done
# default mode and GPU verification (determinism across repeated runs +
# bounded word distance from CPU ref; also tests --gpu when a GPU is present)
g=tests/gpucheck
has_gpu=0
if ./piquito-c info -m "$MODEL" 2>/dev/null | grep -q '^gpu ' && ! ./piquito-c info -m "$MODEL" 2>/dev/null | grep -q '^gpu *none'; then
  has_gpu=1
fi
# The transcripts and speakers forced onto the GPU are run where this machine takes its GPU
# unasked, or where FORCED_GPU=1 asks (a change to gpu/ on a machine that declines its own):
# a declined GPU is one no run uses unless told to, and it is declined for being slow. On
# pi5a (V3D, 0.02 of its CPU's rate) check-c is 525 s without them and 1787 s with
# (f5201fa, 2026-12-03); vkcheck and gpucheck stay, 1.5 s and 1.2 s there.
gpu_runs=0
if [ "$has_gpu" = 1 ]; then
  if [ "${FORCED_GPU:-0}" = 1 ] || ! ./piquito-c info -m "$MODEL" 2>/dev/null | grep -q '^gpu .*not used'; then
    gpu_runs=1
  else
    echo "piquito-c --gpu: this machine's default does not take its GPU - its forced runs skipped (FORCED_GPU=1 runs them)"
  fi
fi
# --cpu, --gpu and --npu: one at most, and each that device or exit 1 with the reason, never
# another device quietly. A build with no GPU path, or a machine with no GPU, refuses --gpu
o=$(./piquito-c --cpu --gpu -m "$MODEL" tests/data/test.wav 2>&1) && { echo "piquito-c: FAIL - --cpu --gpu ran"; exit 1; }
[ "$has_gpu" = 1 ] || { o=$(./piquito-c --gpu -m "$MODEL" tests/data/test.wav 2>&1) && { echo "piquito-c: FAIL - --gpu ran with no GPU"; exit 1; }
  echo "$o" | grep -q '^piquito-c: --gpu: no GPU runs the encoder here' || { echo "piquito-c: FAIL - --gpu with no GPU said: $o"; exit 1; }; }
echo "piquito-c: --cpu, --gpu and --npu name one device, and --gpu stops where there is no GPU$([ "$has_gpu" = 1 ] && echo " (one is here: not tried)")"
# a command line that cannot be acted on ends 2, a run that failed 1; past -- every argument
# is a file; --fast is the CPU's and Parakeet's, refused beside --gpu and of a Cohere model; a variable of core/env.c holding
# what it does not take is refused by the model's load, and PIQUITO_GPU=0 keeps --gpu off the GPU
rc() { want=$1; shift; "$@" > /dev/null 2>&1; got=$?
  [ $got = $want ] || { echo "piquito-c: FAIL - $* ended $got, not $want"; exit 1; }; }
rc 2 ./piquito-c --nope -m "$MODEL" tests/data/test.wav
rc 2 ./piquito-c --cpu --gpu -m "$MODEL" tests/data/test.wav
rc 2 ./piquito-c --fast --gpu -m "$MODEL" tests/data/test.wav
rc 2 ./piquito-c --fast --cpu -m $TINY_COHERE tests/data/test.wav
rc 2 ./piquito-c bench --fast --cpu -m $TINY_COHERE tests/data/test.wav
rc 2 ./piquito-c --language xx -m $TINY_GIGAAM tests/data/test.wav
rc 2 ./piquito-c -m "$MODEL" -m "$MODEL" tests/data/test.wav
rc 2 ./piquito-c -m "$MODEL"
rc 1 ./piquito-c -m "$MODEL" tests/data/no-such.wav
rc 1 ./piquito-c --cpu -m "$TINY_COHERE" tests/data/no-such.wav
rc 1 ./piquito-c bench --cpu -m "$TINY_COHERE" tests/data/no-such.wav
rc 1 ./piquito-c embed --cpu -m "$TINY_EMBED" tests/data/no-such.wav
rc 1 ./piquito-c --encoder tests/data/no-such.qnn -m "$TINY_COHERE" tests/data/test.wav
rc 1 ./piquito-c -m "$MODEL" --diarizer "$MODEL" tests/data/test.wav
rc 0 ./piquito-c --cpu -m "$MODEL" -- tests/data/test.wav
rc 1 env PIQUITO_GPU=1 ./piquito-c -m "$MODEL" tests/data/test.wav
rc 1 env PIQUITO_GPU_TIER=tier1 ./piquito-c -m "$MODEL" tests/data/test.wav
rc 1 env PIQUITO_GPU_CUDA=1 ./piquito-c -m "$MODEL" tests/data/test.wav
rc 1 env PIQUITO_GPU_CHECK=yes ./piquito-c -m "$MODEL" tests/data/test.wav
rc 1 env PIQUITO_GPU=0 ./piquito-c --gpu -m "$MODEL" tests/data/test.wav
rc 1 env PIQUITO_GPU=0 ./piquito-c --gpu -m "$TINY_COHERE" tests/data/test.wav
rc 1 env PIQUITO_GPU=0 ./piquito-c speakers --gpu --diarizer "$TINY_DIAR" tests/data/conv2.wav
[ "$has_gpu" = 0 ] || PIQUITO_GPU=0 ./piquito-c --gpu -m "$MODEL" tests/data/test.wav 2>&1 | grep -q 'PIQUITO_GPU=0' \
  || { echo "piquito-c: FAIL - PIQUITO_GPU=0 --gpu did not name the variable"; exit 1; }
echo "piquito-c: ends 2 for a command line it cannot act on and 1 for a run that failed; PIQUITO_GPU=0 keeps --gpu off the GPU"

# With both of NVIDIA's recognizers in models/ and no -m, --language picks
# the one ed_best recommends of the files found (core/editions.h): of those
# that run well here the most accurate, then the fastest, then the
# smallest. Of the Parakeets and Cohere nano, linked into a models/ of
# their own, that is nano on every machine for English and German (5 units)
# and Japanese, which it alone of them takes; without nano, v2 for English
# (4 units, as v3 and Ultra, and the smallest file), Ultra for German (5
# units to v3's 4), v3 where there is no Ultra, and no model for Japanese;
# and nothing else does. Not of all that models/ has: with the 2B or Haas
# there, Japanese is theirs where they run well (5 units to nano's 4),
# which is the machine's to say, and tests/best.tsv's.
picked() { ./piquito-c info $1 2>/dev/null | sed -n 's/^model  *\([^,]*\),.*/\1/p'; }
if [ -f models/parakeet-tdt-0.6b-v2.pkf ] && [ -f models/parakeet-tdt-0.6b-v3.pkf ] && [ -z "${PIQUITO_MODEL:-}" ]; then
  english=parakeet-tdt-0.6b-v2
  german=parakeet-tdt-0.6b-v3
  [ ! -f models/parakeet-ultra.pkf ] || german=parakeet-ultra
  japanese=
  [ ! -f models/cohere-transcribe-2.0-nano.pkf ] \
    || english=cohere-transcribe-2.0-nano japanese=cohere-transcribe-2.0-nano german=cohere-transcribe-2.0-nano
  t=tests/langpick.tmp
  rm -rf $t && mkdir -p $t/models
  for m in parakeet-tdt-0.6b-v2 parakeet-tdt-0.6b-v3 parakeet-ultra cohere-transcribe-2.0-nano; do
    [ ! -f models/$m.pkf ] || ln -s "$PWD/models/$m.pkf" $t/models/
  done
  of() { (cd $t && ../../piquito-c info $1 2>/dev/null | sed -n 's/^model  *\([^,]*\),.*/\1/p'); }
  got="$(of "--language en") $(of "--language de") $(of "--language ja") $(of "")"
  [ "$got" = "$english $german $japanese " ] \
    || { rm -rf $t; echo "piquito-c: --language en, de, ja and none pick \"$got\", not \"$english $german $japanese \""; exit 1; }
  (cd $t && ../../piquito-c --language en ../data/test.wav > /dev/null 2>&1) \
    || { rm -rf $t; echo "piquito-c: --language en, with two models: the run failed"; exit 1; }
  rm -rf $t
  echo "piquito-c: with two models and no -m, --language picks the one measured best for it"
else echo "piquito-c: --language's picks need v2 and v3 in models/ and no PIQUITO_MODEL - skipped"
fi
# and ranks each model by what this run gives it: under --cpu the CPU's
# speed, where nano runs well and the 2B does not (models.json: 80.6x to
# 18.5x on a computer's CPU, 43.6x to 8.3x on a phone's, 21.7x to 5.3x on a
# small computer's), so nano for Chinese whatever NPU or GPU the build and
# the machine have, where their editions would give the 2B (22.7x on Core
# ML, 51.8x on QNN, 44.1x on a GPU; tests/best.tsv)
if [ -f models/cohere-transcribe-2.0.pkf ] && [ -f models/cohere-transcribe-2.0-nano.pkf ] && [ -z "${PIQUITO_MODEL:-}" ]; then
  [ "$(picked "--cpu --language zh")" = cohere-transcribe-2.0-nano ] \
    || { echo "piquito-c: --cpu --language zh does not pick nano by the CPU's speeds"; exit 1; }
  echo "piquito-c: --cpu --language zh ranks the 2B and nano by the CPU's speeds"
else echo "piquito-c: --cpu's pick needs the 2B and nano in models/ and no PIQUITO_MODEL - skipped"
fi
# and under --npu by an NPU's edition only where it runs: on Core ML the 2B
# runs well (22.7x) and is the more accurate for Chinese, but with only
# nano's encoder beside the models the 2B runs on no NPU (asr_device would
# stop on it), so nano. A QNN=1 build builds the 2B's graph, and runs it.
if grep -q 'ANE=1' build.opts 2>/dev/null && [ -f models/cohere-transcribe-2.0.pkf ] \
  && [ -f models/cohere-transcribe-2.0-nano.pkf ] && [ -z "${PIQUITO_MODEL:-}" ]; then
  t=tests/npupick.tmp
  rm -rf $t && mkdir -p $t/models/cohere-transcribe-2.0-nano-encoder.mlmodelc
  : > $t/models/cohere-transcribe-2.0-nano-encoder.mlmodelc/model.mil
  ln -s "$PWD/models/cohere-transcribe-2.0.pkf" "$PWD/models/cohere-transcribe-2.0-nano.pkf" $t/models/
  got=$(cd $t && ../../piquito-c info --npu --language zh 2>/dev/null | sed -n 's/^model  *\([^,]*\),.*/\1/p')
  rm -rf $t
  [ "$got" = cohere-transcribe-2.0-nano ] \
    || { echo "piquito-c: --npu --language zh picks $got, not nano, whose encoder alone is there"; exit 1; }
  echo "piquito-c: --npu --language zh ranks only the models whose NPU encoder is there"
else echo "piquito-c: --npu's pick by the encoders there needs ANE=1, the 2B and nano in models/ and no PIQUITO_MODEL - skipped"
fi
# the speaker embedder has the CPU's path alone: embed, and bench with its model, take --cpu
# and refuse --gpu and --npu, and every option that is a transcript's; --at and --seconds are
# its own, refused of a transcript and of bench with a recognizer's model; a model of the
# wrong kind is a run that failed
rc 0 ./piquito-c embed --cpu -m $TINY_EMBED --seconds 2 tests/data/test.wav
rc 0 ./piquito-c bench --cpu -m $TINY_EMBED --seconds 2 tests/data/test.wav
for x in --gpu --npu --fast --json --speakers --no-retry "--max-chunk 20" "--encoder x.qnn"; do
  rc 2 ./piquito-c embed $x -m $TINY_EMBED --seconds 2 tests/data/test.wav
  rc 2 ./piquito-c bench $x -m $TINY_EMBED --seconds 2 tests/data/test.wav
done
rc 2 ./piquito-c embed --cosine -m $TINY_EMBED tests/data/test.wav
rc 2 ./piquito-c embed --at -m $TINY_EMBED tests/data/test.wav
rc 2 ./piquito-c --at 0 -m "$MODEL" tests/data/test.wav
rc 2 ./piquito-c bench --seconds 2 -m "$MODEL" tests/data/test.wav
rc 2 ./piquito-c bench --speakers --seconds 2 --diarizer $TINY_DIAR tests/data/test.wav
rc 1 ./piquito-c embed tests/data/test.wav
rc 1 ./piquito-c embed -m "$MODEL" tests/data/test.wav
rc 1 ./piquito-c -m $TINY_EMBED tests/data/test.wav
rc 1 ./piquito-c embed -m $TINY_EMBED --at 100 tests/data/test.wav
o=$(./piquito-c embed --gpu -m $TINY_EMBED tests/data/test.wav 2>&1)
echo "$o" | grep -q 'runs on the CPU alone' || { echo "piquito-c: FAIL - embed --gpu said: $o"; exit 1; }
echo "piquito-c embed: --cpu or no device, and --gpu, --npu and a transcript's options end 2; a model of the wrong kind ends 1"
def_n=3
[ "$gpu_runs" = 1 ] && def_n=10
./piquito-c --cpu -m "$MODEL" tests/data/test.wav | tr -s ' \t\r\n' '\n' > $g-cpu.w \
  && ./piquito-c --json -m "$MODEL" tests/data/test.wav > $g-def1.json \
  && grep -q '"text":' $g-def1.json
gok=$?
i=2
while [ "$gok" = 0 ] && [ "$i" -le "$def_n" ]; do
  ./piquito-c --json -m "$MODEL" tests/data/test.wav > $g-defi.json && cmp -s $g-def1.json $g-defi.json
  gok=$?
  i=$((i + 1))
done
if [ "$gok" = 0 ]; then
  ./piquito-c -m "$MODEL" tests/data/test.wav | tr -s ' \t\r\n' '\n' > $g-def.w \
    && wdiff=$(diff -u $g-cpu.w $g-def.w | grep -c '^[+-][^+-]' || true) \
    && [ "$wdiff" -le 8 ]
  gok=$?
fi
[ "$gok" = 0 ] \
  && echo "test.wav: default (auto GPU/CPU) stable $def_n/$def_n and within CPU ref ($wdiff word lines)" \
  || { rm -f $g-*; echo "test.wav: FAIL - default transcript unstable or diverged from CPU"; exit 1; }
if [ "$gpu_runs" = 1 ]; then
  ./piquito-c --gpu --json -m "$MODEL" tests/data/test.wav > $g-g1.json \
    && ./piquito-c --gpu --json -m "$MODEL" tests/data/test.wav > $g-g2.json && cmp -s $g-g1.json $g-g2.json \
    && ./piquito-c --gpu --json -m "$MODEL" tests/data/test.wav > $g-g3.json && cmp -s $g-g1.json $g-g3.json \
    && ./piquito-c --gpu -m "$MODEL" tests/data/test.wav | tr -s ' \t\r\n' '\n' > $g-gpu.w \
    && gdiff=$(diff -u $g-cpu.w $g-gpu.w | grep -c '^[+-][^+-]' || true) \
    && [ "$gdiff" -le 8 ] \
    && echo "test.wav: --gpu stable 3/3 and within CPU ref ($gdiff word lines)" \
    || { rm -f $g-*; echo "test.wav: FAIL - --gpu transcript unstable or diverged from CPU"; exit 1; }
  # A device that is lost (gpu/vk_device.c): Windows resets a GPU that does not answer, and a
  # driver may never return from destroying what the device held. PIQUITO_GPU_STALL=n gives up on
  # the process's nth wait at once, wherever it falls - the probe's timing, a weight's upload, an
  # encode - which is the same path. Each run must end, and with a whole transcript where it has
  # one: unasked, the CPU takes the encoder and the run ends 0; under --gpu it ends 1 and says
  # either that the CPU ran the rest or that no GPU runs the encoder here. Past the last wait
  # the run is the GPU's.
  st_cpu=0 st_none=0 st_gpu=0
  for n in 1 2 3 5 8 13 21 34 55 89 144 233 377 610 987; do
    PIQUITO_GPU_STALL=$n ./piquito-c -m "$MODEL" tests/data/test.wav 2> $g-st.err | tr -s ' \t\r\n' '\n' > $g-st.w \
      && [ "$(diff -u $g-cpu.w $g-st.w | grep -c '^[+-][^+-]' || true)" -le 8 ] \
      || { cat $g-st.err >&2; rm -f $g-*; echo "test.wav: FAIL - PIQUITO_GPU_STALL=$n, unasked: no whole transcript"; exit 1; }
    if PIQUITO_GPU_STALL=$n ./piquito-c --gpu -m "$MODEL" tests/data/test.wav > $g-st.out 2> $g-st.err; then
      st_gpu=$((st_gpu + 1))
    elif grep -q 'the CPU ran the rest' $g-st.err; then
      st_cpu=$((st_cpu + 1))
      tr -s ' \t\r\n' '\n' < $g-st.out > $g-st.w
      [ "$(diff -u $g-cpu.w $g-st.w | grep -c '^[+-][^+-]' || true)" -le 8 ] \
        || { rm -f $g-*; echo "test.wav: FAIL - PIQUITO_GPU_STALL=$n --gpu: the CPU's rest is not whole"; exit 1; }
    elif grep -q 'no GPU runs the encoder here' $g-st.err; then
      st_none=$((st_none + 1))
    else
      cat $g-st.err >&2; rm -f $g-*; echo "test.wav: FAIL - PIQUITO_GPU_STALL=$n --gpu ended another way"; exit 1
    fi
  done
  echo "test.wav: a GPU lost at any wait leaves the run whole (--gpu: $st_none before the model, $st_cpu the CPU ran the rest, $st_gpu past the last wait)"
  # and in a program that stays up, the next transcriber made opens the GPU again (tests/lostcheck.c)
  for f in "$MODEL" models/cohere-transcribe-2.0-nano.pkf models/haas-ja-v1.5.pkf; do
    [ -f "$f" ] || continue
    o=$(./tests/lostcheck "$f" tests/data/test.wav) || { echo "$o"; exit 1; }
    echo "$o" | grep -v '^lostcheck: ok'
  done
  cf=models/cohere-transcribe-2.0-nano.pkf
  if [ -f "$cf" ]; then
    ./piquito-c --cpu -m "$cf" tests/data/test.wav | tr -s ' \t\r\n' '\n' > $g-ccpu.w \
      && ./piquito-c --gpu --json -m "$cf" tests/data/test.wav > $g-cg1.json \
      && ./piquito-c --gpu --json -m "$cf" tests/data/test.wav > $g-cg2.json && cmp -s $g-cg1.json $g-cg2.json \
      && ./piquito-c --gpu --json -m "$cf" tests/data/test.wav > $g-cg3.json && cmp -s $g-cg1.json $g-cg3.json \
      && ./piquito-c --gpu -m "$cf" tests/data/test.wav | tr -s ' \t\r\n' '\n' > $g-cgpu.w \
      && cgdiff=$(diff -u $g-ccpu.w $g-cgpu.w | grep -c '^[+-][^+-]' || true) \
      && [ "$cgdiff" -le 8 ] \
      && echo "test.wav: Cohere nano --gpu stable 3/3 and within CPU ref ($cgdiff word lines)" \
      || { rm -f $g-*; echo "test.wav: FAIL - Cohere nano --gpu transcript unstable or diverged from CPU"; exit 1; }
    # With twelve workers the CPU could take three lanes. A GPU
    # check must compare all three chunks and keep the GPU's word times.
    (unset PIQUITO_GPU_CHECK; PIQUITO_GPU_BATCH=1 ./piquito-c --gpu --json --no-retry -t 12 -m "$cf" tests/data/test.wav > $g-c1.json) \
      && PIQUITO_GPU_BATCH=1 PIQUITO_GPU_CHECK=1 ./piquito-c --gpu --json --no-retry -t 12 -m "$cf" tests/data/test.wav > $g-c2.json 2> $g-c2.err \
      && [ "$(grep -c '^cohere gpu check:' $g-c2.err)" -eq 3 ] && cmp -s $g-c1.json $g-c2.json \
      && echo "test.wav: Cohere nano compared all three GPU chunks and kept the GPU document" \
      || { cat $g-c2.err >&2; rm -f $g-*; echo "test.wav: FAIL - Cohere GPU check"; exit 1; }
  fi
  hf=models/haas-ja-v1.5.pkf
  if [ -f "$hf" ]; then
    ./piquito-c --gpu --clean --json -m "$hf" tests/data/test.wav > $g-hg1.json \
      && ./piquito-c --gpu --clean --json -m "$hf" tests/data/test.wav > $g-hg2.json && cmp -s $g-hg1.json $g-hg2.json \
      && ./piquito-c --gpu --clean --json -m "$hf" tests/data/test.wav > $g-hg3.json && cmp -s $g-hg1.json $g-hg3.json \
      && ./tests/gpucheck "$hf" > /dev/null \
      && echo "test.wav: Haas --gpu --clean stable 3/3 and gpucheck ok" \
      || { rm -f $g-*; echo "test.wav: FAIL - Haas --gpu unstable or gpucheck failed"; exit 1; }
  fi
fi
rm -f $g-*
# a minute of two LibriSpeech readers in conversation: the diarizer's
# stretches of speech, and v2's words with their speakers
d=models/nemotron-3-diarization.pkf
if [ ! -f $d ]; then echo "conv2.wav: no $d - skipped"
else
  ./piquito-c --cpu speakers --diarizer $d tests/data/conv2.wav | cmp -s - tests/data/conv2.speakers.txt \
    && echo "conv2.wav: the diarizer's stretches of speech are ref's" \
    || { echo "conv2.wav: FAIL - the diarizer's stretches differ from tests/data/conv2.speakers.txt"; exit 1; }
  if [ "$gpu_runs" = 1 ]; then
    gd=tests/gpudiar
    ./piquito-c --gpu speakers --diarizer $d tests/data/conv2.wav > $gd-1.txt \
      && ./piquito-c --gpu speakers --diarizer $d tests/data/conv2.wav > $gd-2.txt && cmp -s $gd-1.txt $gd-2.txt \
      && ./piquito-c --gpu speakers --diarizer $d tests/data/conv2.wav > $gd-3.txt && cmp -s $gd-1.txt $gd-3.txt \
      && awk 'NR==FNR{a[NR]=$1;b[NR]=$2;s[NR]=$3;n=NR;next}
              {if(FNR>n||$3!=s[FNR]){exit 1}
               d1=$1-a[FNR]; if(d1<0)d1=-d1; d2=$2-b[FNR]; if(d2<0)d2=-d2;
               if(d1>0.055||d2>0.055){exit 1}}
              END{if(FNR!=n)exit 1}' tests/data/conv2.speakers.txt $gd-1.txt \
      && echo "conv2.wav: --gpu diarizer stable 3/3 and turn edges within 0.05 s of ref" \
      || { rm -f $gd-*; echo "conv2.wav: FAIL - --gpu diarizer unstable or turn edges > 0.05 s from ref"; exit 1; }
    rm -f $gd-*
  fi
  # the held run as the recording is heard, against it read whole (CPU ref, plus GPU when present)
  o=$(./tests/holdcheck --cpu $d tests/data/conv2.wav) || { echo "$o"; exit 1; }
  echo "$o" | tail -1
  if [ "$gpu_runs" = 1 ]; then
    o=$(./tests/holdcheck --gpu $d tests/data/conv2.wav) || { echo "$o"; exit 1; }
    echo "gpu $(echo "$o" | tail -1)"
  fi
  # what a transcriber and a diarizer say of the GPU before they hear anything, against the
  # machine's probe: as the build is, and with PIQUITO_GPU=0
  pm=models/parakeet-tdt-0.6b-v2.pkf
  [ -f $pm ] || pm=models/parakeet-tdt-0.6b-v3.pkf
  if [ -f $pm ]; then
    o=$(./tests/gpucheck $pm $d) || { echo "$o"; exit 1; }
    echo "$o" | grep -v '^gpucheck: ok'
    o=$(PIQUITO_GPU=0 ./tests/gpucheck $pm $d) || { echo "$o"; exit 1; }
    echo "$o" | tail -1
  fi
  f=models/parakeet-tdt-0.6b-v2.pkf
  if [ ! -f $f ]; then echo "conv2.wav: no $f - skipped"
  else
    ./piquito-c --cpu --speakers --json -m $f --diarizer $d tests/data/conv2.wav | doc | cmp -s - tests/data/conv2.v2.json \
      && echo "conv2.wav: v2 transcript's words and speakers are ref's" \
      || { echo "conv2.wav: FAIL - v2 --speakers transcript differs from tests/data/conv2.v2.json"; exit 1; }
    for x in txt srt vtt; do o=; [ $x = txt ] || o=--$x
      ./piquito-c --cpu $o -m $f --diarizer $d tests/data/conv2.wav | cmp -s - tests/data/conv2.v2.$x \
        || { echo "conv2.wav: FAIL - v2 --speakers ${o:-text} differs from tests/data/conv2.v2.$x"; exit 1; }
    done
    # --speakers alone finds the diarizer in models/, and without it no one is named
    ./piquito-c --cpu --speakers -m $f tests/data/conv2.wav | cmp -s - tests/data/conv2.v2.txt \
      && ! ./piquito-c --cpu -m $f tests/data/conv2.wav | grep -q '^Speaker ' \
      || { echo "conv2.wav: FAIL - --speakers did not find models/'s diarizer, or it ran unasked"; exit 1; }
    # the diarizer hears a recording a stretch at a time, as the transcriber
    # reads it: down a pipe, at 16 kHz and at 48 kHz, the file's document
    q=tests/spkpipe
    ./tests/streamcheck tests/data/conv2.wav 48000 $q-48k.wav $q-16k.wav; r=$?
    for w in tests/data/conv2.wav $q-48k.wav; do
      [ $r = 0 ] && ./piquito-c --cpu --speakers --json -m $f --diarizer $d - < $w > $q-a.json \
        && cat $w | ./piquito-c --cpu --speakers --json -m $f --diarizer $d - > $q-b.json && cmp -s $q-a.json $q-b.json; r=$?
    done
    rm -f $q-48k.wav $q-16k.wav $q-a.json $q-b.json
    [ $r = 0 ] && echo "conv2.wav: --speakers down a pipe at 16 and 48 kHz, as the file reads" \
      || { echo "conv2.wav: FAIL - --speakers down a pipe is not the file's document"; exit 1; }
    echo "conv2.wav: v2 --speakers sentences, SRT and WebVTT are ref's"
  fi
fi
# --stream resamples as it reads: at 8 kHz (a telephone's) and 48 kHz (most
# microphones'), the lines of the same samples resampled first
s=tests/streamcheck
for hz in 8000 48000; do
  ./tests/streamcheck tests/data/test.wav $hz $s-in.wav $s-16k.wav \
    && ./piquito-c --cpu --stream --json -m "$MODEL" $s-in.wav > $s-in.json && [ -s $s-in.json ] \
    && ./piquito-c --cpu --stream --json -m "$MODEL" $s-16k.wav | cmp -s - $s-in.json \
    && echo "piquito-c --stream: test.wav at $hz Hz, resampled as it streams, as resampled first" \
    || { echo "piquito-c --stream: FAIL at $hz Hz - not the lines of the same samples resampled first"; exit 1; }
done
rm -f $s-in.wav $s-16k.wav $s-in.json
# stdin from a pipe, transcribed as it is read, its samples kept in a scratch
# file: the file's document, at 16 kHz and at 48 kHz (the file as stdin too,
# which seeks, so that both are named "-")
p=tests/pipecheck
./tests/streamcheck tests/data/test.wav 48000 $p-48k.wav $p-16k.wav; r=$?
for w in tests/data/test.wav $p-48k.wav; do
  [ $r = 0 ] && ./piquito-c --cpu --json -m "$MODEL" - < $w > $p-a.json \
    && cat $w | ./piquito-c --cpu --json -m "$MODEL" - > $p-b.json && cmp -s $p-a.json $p-b.json; r=$?
done
if [ $r = 0 ] && [ "$gpu_runs" = 1 ]; then
  ./piquito-c --json -m "$MODEL" - < tests/data/test.wav > $p-a.json \
    && cat tests/data/test.wav | ./piquito-c --json -m "$MODEL" - > $p-b.json && cmp -s $p-a.json $p-b.json; r=$?
fi
[ $r = 0 ] && cat tests/data/test.wav | ./piquito-c --cpu -v -m "$MODEL" - 2>&1 >/dev/null | grep -q 'transcribed as it is read'; r=$?
rm -f $p-48k.wav $p-16k.wav $p-a.json $p-b.json
[ $r = 0 ] && echo "piquito-c -: a pipe at 16 and 48 kHz, transcribed as it is read, as the file reads" \
  || { echo "piquito-c -: FAIL - a pipe's lines are not the file's, or it was not transcribed as it was read"; exit 1; }
# the example writes a chunk a line, the CLI a sentence: the words held in order
PIQUITO_GPU=0 ./examples/transcribe "$MODEL" tests/data/test.wav | tr -d '\r' | cut -d' ' -f3- | tr -s '\n' ' ' > tests/example.out
./piquito-c --cpu --no-context --no-retry -m "$MODEL" tests/data/test.wav | tr -s '\n' ' ' | cmp -s - tests/example.out \
  && echo "examples/transcribe: the CLI's transcript without the context and the retry, through the library alone" \
  || { echo "examples/transcribe: FAIL - not the CLI's transcript"; exit 1; }
rm -f tests/example.out
