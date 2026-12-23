# tests/check-c.sh's commands for Windows without MSYS2, which has no make
# or sh: a build made elsewhere and copied over (Windows' own tar.exe, from
# Windows 10 1803, unpacks a tar of the tree). Run from anywhere with the
# programs built (make check-c's prerequisites: piquito-c, the Makefile's
# TESTS and examples/transcribe, whose transcript is the last check),
#
#   powershell -File tests\check-c.ps1 [-V2 v2.pkf] [-V3 v3.pkf] [-Diar d.pkf] [-Embed e.pkf] [-Model m.pkf] [-ForcedGpu]
#
# with -ExecutionPolicy RemoteSigned before -File where the policy is
# Restricted (Windows 10's and 11's default), which runs no script. -V2 and
# -V3 are the models test.wav's transcripts are held with, and -Diar the
# diarizer conv2.wav's speakers are, -Embed the speaker embedder whose
# numbers test.wav's are held to, models\'s by default, each skipped
# with a line when it is not there; -Model is the one kcheck and the other
# test.wav checks use, -V2 by default. A relative path is the tree's, as
# check-c.sh takes MODEL. -ForcedGpu runs the transcripts forced onto the GPU
# on a machine whose default declines it, as check-c.sh's FORCED_GPU=1. The
# first failure ends the run.
#
# A program's output goes to a file through cmd's > and is compared by its
# hash: PowerShell's own > and | decode it in the console's code page and
# write it out again, and that file is not the program's bytes.
param([string]$V2 = 'models\parakeet-tdt-0.6b-v2.pkf',
      [string]$V3 = 'models\parakeet-tdt-0.6b-v3.pkf',
      [string]$Diar = 'models\nemotron-3-diarization.pkf',
      [string]$Embed = 'models\redimnet2-b4-vox2-lm.pkf',
      [string]$Model = $V2,
      [switch]$ForcedGpu)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot)
$tiny = 'tests\data\tiny.pkf'
$tinydiar = 'tests\data\tiny-diar.pkf'
$tinyembed = 'tests\data\tiny-embed.pkf'
$tinycohere = 'tests\data\tiny-cohere.pkf'
$tinygigaam = 'tests\data\tiny-gigaam.pkf'
$tinyhaas = 'tests\data\tiny-haas.pkf'

function run([string]$cmd) {
    $cmd
    cmd /c $cmd
    if ($LASTEXITCODE) { "FAIL ($LASTEXITCODE): $cmd"; exit 1 }
}
function same([string]$a, [string]$b) { (Get-FileHash $a).Hash -eq (Get-FileHash $b).Hash }
# a JSON document against tests\data's: the same but for its "engine" line,
# which names the build that made it (check-c.sh's doc)
function samedoc([string]$a, [string]$b) {
    $x = @(Get-Content -Encoding UTF8 $a | Where-Object { $_ -notmatch '^  "engine": ' }) -join "`n"
    $y = @(Get-Content -Encoding UTF8 $b | Where-Object { $_ -notmatch '^  "engine": ' }) -join "`n"
    $x -ceq $y
}

run 'tests\mathcheck.exe'
run "tests\kcheck.exe `"$Model`""
run 'tests\poolcheck.exe'
run 'tests\vkcheck.exe'
run 'tests\cucheck.exe'
run 'tests\q8check.exe'
run "tests\pkfcheck.exe $tiny tests\pkfcheck.wav"
run "tests\pkfcheck.exe $tinydiar"
run "tests\pkfcheck.exe $tinyembed"
run "tests\pkfcheck.exe $tinycohere"
run "tests\pkfcheck.exe $tinygigaam"
run "tests\pkfcheck.exe $tinyhaas"
run 'tests\wavcheck.exe tests\wavcheck.tmp'
run "tests\pathcheck.exe $tiny"
run 'tests\capcheck.exe'
run 'tests\langcheck.exe'
run 'tests\markcheck.exe'
run 'tests\editioncheck.exe tests\editions.tsv'
run 'tests\editioncheck.exe tests\editions-rules.tsv'
run 'tests\editioncheck.exe --best tests\best.tsv'
run 'tests\editioncheck.exe --best-rules tests\best-rules.tsv'
run 'tests\editioncheck.exe --bolts tests\bolts.tsv'
run 'tests\probecheck.exe tests\hybrid.tsv'
run 'tests\chunkcheck.exe'
$wasGpu = $env:PIQUITO_GPU
$env:PIQUITO_GPU = '0'
run "tests\transcheck.exe `"$Model`" tests\data\test.wav"
run "tests\growcheck.exe `"$Model`" tests\data\test.wav"
run "tests\sentcheck.exe `"$Model`" tests\data\test.wav"
$env:PIQUITO_GPU = $wasGpu
run "tests\voicecheck.exe"

cmd /c "piquito-c.exe -m $tiny --json tests\pkfcheck.wav > tests\pkfcheck.json"
$r = $LASTEXITCODE
foreach ($a in '--srt tests\pkfcheck.wav', 'tests\pkfcheck.wav tests\pkfcheck.wav', '--fast tests\pkfcheck.wav') {
    if (-not $r) { cmd /c "piquito-c.exe -m $tiny $a > NUL"; $r = $LASTEXITCODE }
}
if ($r) { 'piquito-c: FAIL on the tiny model'; exit 1 }
'piquito-c: the tiny model through the CLI, chunked, four ways'
$r = 0
foreach ($a in "-m $tiny --diarizer $tinydiar --json tests\pkfcheck.wav", "-m $tiny --diarizer $tinydiar tests\pkfcheck.wav tests\pkfcheck.wav",
               "-m $tiny --diarizer $tinydiar --srt tests\pkfcheck.wav", "--diarizer $tinydiar speakers --json tests\pkfcheck.wav",
               "--diarizer $tinydiar probs tests\pkfcheck.wav") {
    if (-not $r) { cmd /c "piquito-c.exe $a > NUL"; $r = $LASTEXITCODE }
}
if ($r) { 'piquito-c: FAIL on the tiny models with --speakers'; exit 1 }
'piquito-c --speakers: the tiny models through the CLI, five ways'

# check-c.sh's recording with no samples: refused, and the file beside it
# heard (a name that is not UTF-8 is not a name Windows has)
$e = 'tests\empty.wav'
[IO.File]::WriteAllBytes("$PWD\$e", [byte[]](0x52,0x49,0x46,0x46,36,0,0,0,0x57,0x41,0x56,0x45,0x66,0x6D,0x74,0x20,16,0,0,0,1,0,1,0,
    0x80,0x3E,0,0,0,0x7D,0,0,2,0,16,0,0x64,0x61,0x74,0x61,0,0,0,0))
cmd /c "piquito-c.exe --json -m $tiny $e > tests\empty.out 2> NUL"
$ok = $LASTEXITCODE -eq 1 -and (Get-Item tests\empty.out).Length -eq 0
if ($ok) {
    cmd /c "piquito-c.exe -m $tiny $e tests\pkfcheck.wav > tests\empty.out 2> NUL"
    $ok = $LASTEXITCODE -eq 1 -and (Get-Item tests\empty.out).Length -gt 0
}
Remove-Item $e, tests\empty.out -ErrorAction SilentlyContinue
if (-not $ok) { 'piquito-c: FAIL on a recording with no samples'; exit 1 }
'piquito-c: a recording with no samples refused'

# check-c.sh's names past ASCII, made from their code points so that this
# file means the same in every code page: Windows PowerShell 5.1 reads a
# script without a byte order mark in the system's.
$e, $n, $ya = [char]0xE9, [char]0xF1, [char]0x44F
$d = "tests\pathcheck-t${e}st-$n-$ya"
New-Item -ItemType Directory -Force $d | Out-Null
Copy-Item $tiny "$d\tiny-$e.pkf"
# the WAV keeps its own name, which --json writes, in a folder named past ASCII
Copy-Item tests\pkfcheck.wav "$d\pkfcheck.wav"
cmd /c "piquito-c.exe -m `"$d\tiny-$e.pkf`" --json `"$d\pkfcheck.wav`" > tests\pathcheck.json"
$ok = (-not $LASTEXITCODE) -and (same tests\pathcheck.json tests\pkfcheck.json)
# and the model through the environment, which getenv gives in the ANSI
# code page, as main's argv
$was = $env:PIQUITO_MODEL
$env:PIQUITO_MODEL = "$d\tiny-$e.pkf"
cmd /c "piquito-c.exe --json `"$d\pkfcheck.wav`" > tests\pathcheck.json"
$ok = $ok -and (-not $LASTEXITCODE) -and (same tests\pathcheck.json tests\pkfcheck.json)
$env:PIQUITO_MODEL = $was
Remove-Item -Recurse -Force $d, tests\pathcheck.json
if (-not $ok) { 'piquito-c: FAIL on a model and a WAV named past ASCII'; exit 1 }
'piquito-c: a model and a WAV named past ASCII, from its command line and $PIQUITO_MODEL'
Remove-Item tests\pkfcheck.wav, tests\pkfcheck.json

# a voice's embedding: the tiny embedder's and B4's, ref's numbers on one
# thread and on every core
foreach ($t in '', '-t 1 ') {
    cmd /c "piquito-c.exe embed $t-m $tinyembed --at 10 --seconds 2 tests\data\test.wav > tests\e.out"
    if (-not (same tests\e.out tests\data\test.tiny-embed.txt)) {
        "piquito-c embed: FAIL - the tiny embedder's differ from tests\data\test.tiny-embed.txt"; exit 1
    }
}
"piquito-c embed: the tiny embedder's numbers are ref's"
if (-not $Embed -or -not (Test-Path $Embed)) { "test.wav: no $Embed - skipped" } else {
    foreach ($t in '', '-t 1 ') {
        cmd /c "piquito-c.exe embed $t-m `"$Embed`" --at 20 --seconds 4 tests\data\test.wav > tests\e.out"
        if (-not (same tests\e.out tests\data\test.b4.txt)) {
            "test.wav: FAIL - B4's embedding differs from tests\data\test.b4.txt"; exit 1
        }
    }
    "test.wav: B4's embedding of 4 s is ref's"
}
Remove-Item tests\e.out

# a Cohere Transcribe 2 model's words and their times, in the JSON document: the tiny
# model's, ref's bytes on one thread, every core and three encoder lanes
foreach ($t in '', '-t 1 ', '--cpu -t 12 ') {
    cmd /c "piquito-c.exe $t-m $tinycohere --json tests\data\test.wav > tests\c.out"
    if (-not (samedoc tests\c.out tests\data\test.tiny-cohere.json)) {
        "piquito-c: FAIL - the tiny Cohere model's differ from tests\data\test.tiny-cohere.json"; exit 1
    }
}
"piquito-c: the tiny Cohere model's words and times are ref's"
Remove-Item tests\c.out
# nano's document, ref's bytes on every thread and on one, and the words of
# text without spaces its own tokens make (check-c.sh's, the tokens in
# tests\data\cocheck.in and the words in cocheck.words)
$nano = 'models\cohere-transcribe-2.0-nano.pkf'
if (-not (Test-Path $nano)) { "test.wav: no $nano - skipped" }
else {
    foreach ($t in '', '-t 1 ') {
        cmd /c "piquito-c.exe --cpu $t-m $nano --json tests\data\test.wav > tests\c.out"
        if (-not (samedoc tests\c.out tests\data\test.cohere-nano.json)) {
            "test.wav: FAIL - Cohere nano's document differs from tests\data\test.cohere-nano.json"; exit 1
        }
    }
    "test.wav: Cohere nano's document is ref's, every word and time"
    cmd /c "tests\cocheck.exe $nano --words < tests\data\cocheck.in > tests\c.out"
    if ($LASTEXITCODE -or -not (same tests\c.out tests\data\cocheck.words)) {
        "cocheck: FAIL - nano's words differ from tests\data\cocheck.words"; exit 1
    }
    "cocheck: Chinese and Japanese tokens make whole words, their marks with them, and a lone mark none"
    Remove-Item tests\c.out
}

# a Haas TDT model's, the tiny one's, in its clean style: ref's bytes on every
# thread, on one, and with a lane a chunk
foreach ($t in '', '-t 1 ', '-t 12 ') {
    cmd /c "piquito-c.exe --cpu $t--clean -m $tinyhaas --json tests\data\test.wav > tests\h.out"
    if (-not (samedoc tests\h.out tests\data\test.tiny-haas.json)) {
        "piquito-c: FAIL - the tiny Haas model's differ from tests\data\test.tiny-haas.json"; exit 1
    }
}
"piquito-c: the tiny Haas model's words and times are ref's"
Remove-Item tests\h.out

# a GigaAM Multilingual RNN-T model's words and times: the tiny model's,
# ref's bytes on one thread, every core and three lanes, with --fast and --language
foreach ($t in '', '-t 1 ', '--cpu -t 12 ') {
    cmd /c "piquito-c.exe $t-m $tinygigaam --json tests\data\test.wav > tests\g.out"
    if (-not (samedoc tests\g.out tests\data\test.tiny-gigaam.json)) {
        "piquito-c: FAIL - the tiny GigaAM model's differ from tests\data\test.tiny-gigaam.json"; exit 1
    }
}
cmd /c "piquito-c.exe --fast -m $tinygigaam tests\data\test.wav > NUL"
if ($LASTEXITCODE) { "piquito-c: FAIL - the tiny GigaAM model failed with --fast"; exit 1 }
cmd /c "piquito-c.exe --language ru -m $tinygigaam tests\data\test.wav > NUL"
if ($LASTEXITCODE) { "piquito-c: FAIL - the tiny GigaAM model failed with --language ru"; exit 1 }
"piquito-c: the tiny GigaAM model's words and times are ref's"
Remove-Item tests\g.out

cmd /c "piquito-c.exe probs -m `"$Model`" tests\data\test.wav > tests\probs.out"
if (-not (same tests\probs.out tests\data\test.probs.txt)) {
    'test.wav: FAIL - VAD probabilities differ from tests\data\test.probs.txt'; exit 1
}
"test.wav: VAD probabilities are vadito's, bit for bit"
Remove-Item tests\probs.out
foreach ($v in @(@('v2', $V2), @('v3', $V3))) {
    $name, $f = $v
    if (-not $f -or -not (Test-Path $f)) { "test.wav: no $f - skipped"; continue }
    cmd /c "piquito-c.exe --cpu --json -m `"$f`" tests\data\test.wav > tests\t.json"
    if (-not (samedoc tests\t.json "tests\data\test.$name.json")) {
        "test.wav: FAIL - $name transcript differs from tests\data\test.$name.json"; exit 1
    }
    "test.wav: $name transcript is ref's, every token and time"
    cmd /c "piquito-c.exe --cpu --fast --json -m `"$f`" tests\data\test.wav > tests\t.json"
    if (-not (samedoc tests\t.json "tests\data\test.$name.fast.json")) {
        "test.wav: FAIL - $name --fast transcript differs from tests\data\test.$name.fast.json"; exit 1
    }
    "test.wav: $name transcript in the fast mode is ref's"
    Remove-Item tests\t.json
}
$g = 'tests\gpucheck'
$info = cmd /c "piquito-c.exe info -m `"$Model`" 2> NUL"
$hasGpu = [bool](($info | Where-Object { $_ -match '^gpu ' -and $_ -notmatch '^gpu\s+none' }))
# The transcripts and speakers forced onto the GPU are run where this machine takes its GPU
# unasked, or where -ForcedGpu asks (a change to gpu\ on a machine that declines its own):
# a declined GPU is one no run uses unless told to, and it is declined for being slow.
$gpuRuns = $hasGpu -and ($ForcedGpu -or -not ($info | Where-Object { $_ -match '^gpu .*not used' }))
if ($hasGpu -and -not $gpuRuns) { "piquito-c --gpu: this machine's default does not take its GPU - its forced runs skipped (-ForcedGpu runs them)" }
$defN = if ($gpuRuns) { 10 } else { 3 }
# a command line that cannot be acted on ends 2, a run that failed 1; past -- every argument
# is a file; --fast is refused beside --gpu; a variable of core\env.c holding what it does
# not take is refused by the model's load, and PIQUITO_GPU=0 keeps --gpu off the GPU
function rc([int]$want, [string]$cmd) {
    cmd /c "$cmd > NUL 2>&1"
    if ($LASTEXITCODE -ne $want) { "piquito-c: FAIL - $cmd ended $LASTEXITCODE, not $want"; exit 1 }
}
rc 2 "piquito-c.exe --nope -m `"$Model`" tests\data\test.wav"
rc 2 "piquito-c.exe --cpu --gpu -m `"$Model`" tests\data\test.wav"
rc 2 "piquito-c.exe --fast --gpu -m `"$Model`" tests\data\test.wav"
rc 2 "piquito-c.exe -m `"$Model`" -m `"$Model`" tests\data\test.wav"
rc 2 "piquito-c.exe --language xx -m $tinygigaam tests\data\test.wav"
rc 1 "piquito-c.exe -m `"$Model`" tests\data\no-such.wav"
rc 1 "piquito-c.exe --cpu -m $tinycohere tests\data\no-such.wav"
rc 1 "piquito-c.exe bench --cpu -m $tinycohere tests\data\no-such.wav"
rc 1 "piquito-c.exe embed --cpu -m $tinyembed tests\data\no-such.wav"
rc 1 "piquito-c.exe --encoder tests\data\no-such.qnn -m $tinycohere tests\data\test.wav"
rc 1 "piquito-c.exe -m `"$Model`" --diarizer `"$Model`" tests\data\test.wav"
rc 0 "piquito-c.exe --cpu -m `"$Model`" -- tests\data\test.wav"
$wasGpuEnv = $env:PIQUITO_GPU
$env:PIQUITO_GPU = '1'
rc 1 "piquito-c.exe -m `"$Model`" tests\data\test.wav"
$wasCudaEnv = $env:PIQUITO_GPU_CUDA
$env:PIQUITO_GPU_CUDA = '1'
rc 1 "piquito-c.exe -m `"$Model`" tests\data\test.wav"
$env:PIQUITO_GPU_CUDA = $wasCudaEnv
$env:PIQUITO_GPU = '0'
rc 1 "piquito-c.exe --gpu -m `"$Model`" tests\data\test.wav"
rc 1 "piquito-c.exe --gpu -m $tinycohere tests\data\test.wav"
rc 1 "piquito-c.exe speakers --gpu --diarizer $tinydiar tests\data\conv2.wav"
$env:PIQUITO_GPU = $wasGpuEnv
'piquito-c: ends 2 for a command line it cannot act on and 1 for a run that failed; PIQUITO_GPU=0 keeps --gpu off the GPU'

# check-c.sh's --language picks: with both of NVIDIA's recognizers in models\
# and no -m, the catalog's best for the language of the files found. Of the
# Parakeets and Cohere nano, linked into a models\ of their own (hard links,
# which need no rights a symbolic one does): nano for English, German and
# Japanese where it is there; else v2 for English, the smallest at 4 units,
# Ultra for German, v3 without Ultra, and no model for Japanese; and nothing
# else does. Not of all that models\ has: with the 2B or Haas there,
# Japanese is theirs where they run well, which is the machine's to say
function picked([string]$lang) {
    $o = cmd /c "piquito-c.exe info $lang 2>nul"
    foreach ($l in $o) { if ($l -match '^model +([^,]*),') { return $Matches[1] } }
    ''
}
if ((Test-Path 'models\parakeet-tdt-0.6b-v2.pkf') -and (Test-Path 'models\parakeet-tdt-0.6b-v3.pkf') -and -not $env:PIQUITO_MODEL) {
    $english = 'parakeet-tdt-0.6b-v2'
    $german = if (Test-Path 'models\parakeet-ultra.pkf') { 'parakeet-ultra' } else { 'parakeet-tdt-0.6b-v3' }
    $japanese = ''
    if (Test-Path 'models\cohere-transcribe-2.0-nano.pkf') {
        $english = $german = $japanese = 'cohere-transcribe-2.0-nano'
    }
    $t = 'tests\langpick.tmp'
    Remove-Item -Recurse -Force $t -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force "$t\models" | Out-Null
    foreach ($m in 'parakeet-tdt-0.6b-v2', 'parakeet-tdt-0.6b-v3', 'parakeet-ultra', 'cohere-transcribe-2.0-nano') {
        if (Test-Path "models\$m.pkf") {
            New-Item -ItemType HardLink -Path "$t\models\$m.pkf" -Target (Resolve-Path "models\$m.pkf").Path -ErrorAction Stop | Out-Null
        }
    }
    Push-Location $t
    function of([string]$lang) {
        $o = cmd /c "..\..\piquito-c.exe info $lang 2>nul"
        foreach ($l in $o) { if ($l -match '^model +([^,]*),') { return $Matches[1] } }
        ''
    }
    $got = "$(of '--language en') $(of '--language de') $(of '--language ja') $(of '')"
    cmd /c "..\..\piquito-c.exe --language en ..\data\test.wav > nul 2>&1"
    $ran = $LASTEXITCODE
    Pop-Location
    Remove-Item -Recurse -Force $t
    if ($got -ne "$english $german $japanese ") {
        "piquito-c: FAIL - --language en, de, ja and none pick '$got', not '$english $german $japanese '"; exit 1
    }
    if ($ran) { "piquito-c: FAIL - --language en, with two models: the run failed"; exit 1 }
    'piquito-c: with two models and no -m, --language picks the one measured best for it'
} else { "piquito-c: --language's picks need v2 and v3 in models\ and no PIQUITO_MODEL - skipped" }
# and ranks each model by what this run gives it: under --cpu the CPU's
# speed, where nano runs well and the 2B does not (models.json: 80.6x to
# 18.5x on a computer's CPU, 43.6x to 8.3x on a phone's, 21.7x to 5.3x on a
# small computer's), so nano for Chinese whatever NPU or GPU the build and
# the machine have, where their editions would give the 2B (22.7x on Core
# ML, 51.8x on QNN, 44.1x on a GPU; tests\best.tsv)
if ((Test-Path 'models\cohere-transcribe-2.0.pkf') -and (Test-Path 'models\cohere-transcribe-2.0-nano.pkf') -and -not $env:PIQUITO_MODEL) {
    if ((picked '--cpu --language zh') -ne 'cohere-transcribe-2.0-nano') {
        "piquito-c: FAIL - --cpu --language zh does not pick nano by the CPU's speeds"; exit 1
    }
    "piquito-c: --cpu --language zh ranks the 2B and nano by the CPU's speeds"
} else { "piquito-c: --cpu's pick needs the 2B and nano in models\ and no PIQUITO_MODEL - skipped" }
# and under --npu by an NPU's edition only where it runs (tests/check-c.sh):
# a case for Core ML's, where the encoder has to be beside the model; a
# QNN=1 build builds the graph, and runs every whole model on the NPU
"piquito-c: --npu's pick by the encoders there needs ANE=1, a Mac's build - skipped"
# the speaker embedder has the CPU's path alone: embed, and bench with its model, take --cpu
# and refuse --gpu and --npu, and every option that is a transcript's; --at and --seconds are
# its own, refused of a transcript and of bench with a recognizer's model; a model of the
# wrong kind is a run that failed
rc 0 "piquito-c.exe embed --cpu -m $tinyembed --seconds 2 tests\data\test.wav"
rc 0 "piquito-c.exe bench --cpu -m $tinyembed --seconds 2 tests\data\test.wav"
foreach ($x in '--gpu', '--npu', '--fast', '--json', '--speakers', '--no-retry', '--max-chunk 20', '--encoder x.qnn') {
    rc 2 "piquito-c.exe embed $x -m $tinyembed --seconds 2 tests\data\test.wav"
    rc 2 "piquito-c.exe bench $x -m $tinyembed --seconds 2 tests\data\test.wav"
}
rc 2 "piquito-c.exe embed --cosine -m $tinyembed tests\data\test.wav"
rc 2 "piquito-c.exe embed --at -m $tinyembed tests\data\test.wav"
rc 2 "piquito-c.exe --at 0 -m `"$Model`" tests\data\test.wav"
rc 2 "piquito-c.exe bench --seconds 2 -m `"$Model`" tests\data\test.wav"
rc 2 "piquito-c.exe bench --speakers --seconds 2 --diarizer $tinydiar tests\data\test.wav"
rc 1 "piquito-c.exe embed tests\data\test.wav"
rc 1 "piquito-c.exe embed -m `"$Model`" tests\data\test.wav"
rc 1 "piquito-c.exe -m $tinyembed tests\data\test.wav"
rc 1 "piquito-c.exe embed -m $tinyembed --at 100 tests\data\test.wav"
"piquito-c embed: --cpu or no device, and --gpu, --npu and a transcript's options end 2; a model of the wrong kind ends 1"
cmd /c "piquito-c.exe --cpu -m `"$Model`" tests\data\test.wav > $g-cpu.txt"
$gok = -not $LASTEXITCODE
if ($gok) { cmd /c "piquito-c.exe --json -m `"$Model`" tests\data\test.wav > $g-def1.json"; $gok = -not $LASTEXITCODE }
if ($gok) { $gok = [bool](Select-String -Path "$g-def1.json" -Pattern '"text":' -Quiet) }
for ($i = 2; $gok -and $i -le $defN; $i++) {
    cmd /c "piquito-c.exe --json -m `"$Model`" tests\data\test.wav > $g-defi.json"
    $gok = (-not $LASTEXITCODE) -and (same "$g-def1.json" "$g-defi.json")
}
if ($gok) {
    cmd /c "piquito-c.exe -m `"$Model`" tests\data\test.wav > $g-def.txt"
    $cw = ((Get-Content "$g-cpu.txt" -Raw) -split '\s+') | Where-Object { $_ }
    $dw = ((Get-Content "$g-def.txt" -Raw) -split '\s+') | Where-Object { $_ }
    $wdiff = (Compare-Object $cw $dw).Count
    $gok = ($wdiff -le 8)
}
if (-not $gok) { Remove-Item "$g-*" -ErrorAction SilentlyContinue; 'test.wav: FAIL - default transcript unstable or diverged from CPU'; exit 1 }
"test.wav: default (auto GPU/CPU) stable $defN/$defN and within CPU ref ($wdiff word diffs)"
if ($gpuRuns) {
    $gok = $true
    foreach ($i in 1, 2, 3) {
        if ($gok) { cmd /c "piquito-c.exe --gpu --json -m `"$Model`" tests\data\test.wav > $g-g$i.json"; $gok = -not $LASTEXITCODE }
    }
    if ($gok) { $gok = (same "$g-g1.json" "$g-g2.json") -and (same "$g-g1.json" "$g-g3.json") }
    if ($gok) {
        cmd /c "piquito-c.exe --gpu -m `"$Model`" tests\data\test.wav > $g-gpu.txt"
        $gw = ((Get-Content "$g-gpu.txt" -Raw) -split '\s+') | Where-Object { $_ }
        $gdiff = (Compare-Object $cw $gw).Count
        $gok = ($gdiff -le 8)
    }
    if (-not $gok) { Remove-Item "$g-*" -ErrorAction SilentlyContinue; 'test.wav: FAIL - --gpu transcript unstable or diverged from CPU'; exit 1 }
    "test.wav: --gpu stable 3/3 and within CPU ref ($gdiff word diffs)"
    # A device that is lost (gpu\vk_device.c): Windows resets a GPU that does not answer, and a
    # driver may never return from destroying what the device held. PIQUITO_GPU_STALL=n gives up on
    # the process's nth wait at once, wherever it falls, which is the same path. Each run must
    # end, and with a whole transcript where it has one: unasked, the CPU takes the encoder and
    # the run ends 0; under --gpu it ends 1 and says either that the CPU ran the rest or that no
    # GPU runs the encoder here. Past the last wait the run is the GPU's.
    $stCpu = 0; $stNone = 0; $stGpu = 0
    foreach ($n in 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987) {
        cmd /c "set PIQUITO_GPU_STALL=$n&& piquito-c.exe -m `"$Model`" tests\data\test.wav > $g-st.txt 2> $g-st.err"
        $sw = if (-not $LASTEXITCODE) { ((Get-Content "$g-st.txt" -Raw) -split '\s+') | Where-Object { $_ } } else { @() }
        if ($LASTEXITCODE -or (Compare-Object $cw $sw).Count -gt 8) {
            Get-Content "$g-st.err"; Remove-Item "$g-*" -ErrorAction SilentlyContinue
            "test.wav: FAIL - PIQUITO_GPU_STALL=$n, unasked: no whole transcript"; exit 1
        }
        cmd /c "set PIQUITO_GPU_STALL=$n&& piquito-c.exe --gpu -m `"$Model`" tests\data\test.wav > $g-st.txt 2> $g-st.err"
        $src = $LASTEXITCODE
        $serr = Get-Content "$g-st.err" -Raw
        if (-not $src) { $stGpu++ }
        elseif ($serr -match 'the CPU ran the rest') {
            $stCpu++
            $sw = ((Get-Content "$g-st.txt" -Raw) -split '\s+') | Where-Object { $_ }
            if ((Compare-Object $cw $sw).Count -gt 8) {
                Remove-Item "$g-*" -ErrorAction SilentlyContinue
                "test.wav: FAIL - PIQUITO_GPU_STALL=$n --gpu: the CPU's rest is not whole"; exit 1
            }
        }
        elseif ($serr -match 'no GPU runs the encoder here') { $stNone++ }
        else {
            $serr; Remove-Item "$g-*" -ErrorAction SilentlyContinue
            "test.wav: FAIL - PIQUITO_GPU_STALL=$n --gpu ended another way"; exit 1
        }
    }
    "test.wav: a GPU lost at any wait leaves the run whole (--gpu: $stNone before the model, $stCpu the CPU ran the rest, $stGpu past the last wait)"
    # and in a program that stays up, the next transcriber made opens the GPU again (tests\lostcheck.c)
    foreach ($f in $Model, $nano) {
        if (Test-Path $f) { run "tests\lostcheck.exe `"$f`" tests\data\test.wav" }
    }
    if (Test-Path $nano) {
        # Even where twelve workers could take three CPU lanes,
        # check all three GPU chunks and keep the GPU's word times.
        $co = "piquito-c.exe --gpu --json --no-retry -t 12 -m $nano tests\data\test.wav"
        cmd /c "set PIQUITO_GPU_CHECK=& set PIQUITO_GPU_BATCH=1&& $co > $g-c1.json"
        $ok = -not $LASTEXITCODE
        cmd /c "set PIQUITO_GPU_BATCH=1&& set PIQUITO_GPU_CHECK=1&& $co > $g-c2.json 2> $g-c2.err"
        $ok = $ok -and -not $LASTEXITCODE -and (same "$g-c1.json" "$g-c2.json")
        if (-not $ok -or @(Select-String -Path "$g-c2.err" -Pattern '^cohere gpu check:').Count -ne 3) {
            Get-Content "$g-c2.err"; Remove-Item "$g-*" -ErrorAction SilentlyContinue
            'test.wav: FAIL - Cohere GPU check'; exit 1
        }
        "test.wav: Cohere nano compared all three GPU chunks and kept the GPU document"
    }
}
Remove-Item "$g-*" -ErrorAction SilentlyContinue

# check-c.sh's minute of two LibriSpeech readers in conversation: the
# diarizer's stretches of speech, and v2's words with their speakers
if (-not $Diar -or -not (Test-Path $Diar)) { "conv2.wav: no $Diar - skipped" }
else {
    cmd /c "piquito-c.exe --cpu speakers --diarizer `"$Diar`" tests\data\conv2.wav > tests\t.txt"
    if (-not (same tests\t.txt tests\data\conv2.speakers.txt)) {
        "conv2.wav: FAIL - the diarizer's stretches differ from tests\data\conv2.speakers.txt"; exit 1
    }
    "conv2.wav: the diarizer's stretches of speech are ref's"
    if ($gpuRuns) {
        $gd = 'tests\gpudiar'
        $dok = $true
        foreach ($i in 1, 2, 3) {
            if ($dok) { cmd /c "piquito-c.exe --gpu speakers --diarizer `"$Diar`" tests\data\conv2.wav > $gd-$i.txt"; $dok = -not $LASTEXITCODE }
        }
        if ($dok) { $dok = (same "$gd-1.txt" "$gd-2.txt") -and (same "$gd-1.txt" "$gd-3.txt") }
        if ($dok) {
            $rl = Get-Content tests\data\conv2.speakers.txt | Where-Object { $_.Trim() }
            $gl = Get-Content "$gd-1.txt" | Where-Object { $_.Trim() }
            if ($rl.Count -ne $gl.Count) { $dok = $false }
            else {
                for ($i = 0; $i -lt $rl.Count; $i++) {
                    $ra = $rl[$i] -split '\s+'; $ga = $gl[$i] -split '\s+'
                    if ($ra[2] -ne $ga[2] -or [Math]::Abs([double]$ra[0] - [double]$ga[0]) -gt 0.055 -or [Math]::Abs([double]$ra[1] - [double]$ga[1]) -gt 0.055) {
                        $dok = $false; break
                    }
                }
            }
        }
        Remove-Item "$gd-*" -ErrorAction SilentlyContinue
        if (-not $dok) { "conv2.wav: FAIL - --gpu diarizer unstable or turn edges > 0.05 s from ref"; exit 1 }
        "conv2.wav: --gpu diarizer stable 3/3 and turn edges within 0.05 s of ref"
    }
    # the held run as the recording is heard, against it read whole (CPU ref, plus GPU when present)
    $wasGpu = $env:PIQUITO_GPU
    run "tests\holdcheck.exe --cpu `"$Diar`" tests\data\conv2.wav"
    if ($gpuRuns) { run "tests\holdcheck.exe --gpu `"$Diar`" tests\data\conv2.wav" }
    # what a transcriber and a diarizer say of the GPU before they hear anything, against the
    # machine's probe: as the build is, and with PIQUITO_GPU=0
    if (Test-Path $Model) {
        run "tests\gpucheck.exe `"$Model`" `"$Diar`""
        $env:PIQUITO_GPU = '0'
        run "tests\gpucheck.exe `"$Model`" `"$Diar`""
        $env:PIQUITO_GPU = $wasGpu
    }
    Remove-Item tests\t.txt
    if (-not $V2 -or -not (Test-Path $V2)) { "conv2.wav: no $V2 - skipped" }
    else {
        cmd /c "piquito-c.exe --cpu --speakers --json -m `"$V2`" --diarizer `"$Diar`" tests\data\conv2.wav > tests\t.json"
        if (-not (samedoc tests\t.json tests\data\conv2.v2.json)) {
            "conv2.wav: FAIL - v2 --speakers transcript differs from tests\data\conv2.v2.json"; exit 1
        }
        "conv2.wav: v2 transcript's words and speakers are ref's"
        Remove-Item tests\t.json
        foreach ($x in 'txt', 'srt', 'vtt') {
            $o = if ($x -eq 'txt') { '' } else { "--$x" }
            cmd /c "piquito-c.exe --cpu $o -m `"$V2`" --diarizer `"$Diar`" tests\data\conv2.wav > tests\t.$x"
            if (-not (same tests\t.$x tests\data\conv2.v2.$x)) {
                "conv2.wav: FAIL - v2 --speakers $x differs from tests\data\conv2.v2.$x"; exit 1
            }
            Remove-Item tests\t.$x
        }
        "conv2.wav: v2 --speakers sentences, SRT and WebVTT are ref's"
        # --speakers alone finds the diarizer where it is models\'s, and without it no one is named
        if ($Diar -eq 'models\nemotron-3-diarization.pkf') {
            cmd /c "piquito-c.exe --cpu --speakers -m `"$V2`" tests\data\conv2.wav > tests\t.txt"
            $found = same tests\t.txt tests\data\conv2.v2.txt
            cmd /c "piquito-c.exe --cpu -m `"$V2`" tests\data\conv2.wav > tests\t.txt"
            $unasked = [bool](Select-String -Path tests\t.txt -Pattern '^Speaker ' -Quiet)
            Remove-Item tests\t.txt
            if (-not $found -or $unasked) {
                "conv2.wav: FAIL - --speakers did not find models\'s diarizer, or it ran unasked"; exit 1
            }
        }
        # check-c.sh's --speakers down a pipe: the file's document
        $q = 'tests\spkpipe'
        cmd /c "tests\streamcheck.exe tests\data\conv2.wav 48000 $q-48k.wav $q-16k.wav"
        $ok = -not $LASTEXITCODE
        foreach ($w in 'tests\data\conv2.wav', "$q-48k.wav") {
            if ($ok) { cmd /c "piquito-c.exe --cpu --speakers --json -m `"$V2`" --diarizer `"$Diar`" - < $w > $q-a.json"; $ok = -not $LASTEXITCODE }
            if ($ok) { cmd /c "type $w | piquito-c.exe --cpu --speakers --json -m `"$V2`" --diarizer `"$Diar`" - > $q-b.json"; $ok = -not $LASTEXITCODE }
            $ok = $ok -and (same "$q-a.json" "$q-b.json")
        }
        Remove-Item "$q-48k.wav", "$q-16k.wav", "$q-a.json", "$q-b.json" -ErrorAction SilentlyContinue
        if (-not $ok) { "conv2.wav: FAIL - --speakers down a pipe is not the file's document"; exit 1 }
        'conv2.wav: --speakers down a pipe at 16 and 48 kHz, as the file reads'
    }
}

# check-c.sh's --stream at 8 and 48 kHz, against the same samples resampled first
$s = 'tests\streamcheck'
foreach ($hz in 8000, 48000) {
    cmd /c "tests\streamcheck.exe tests\data\test.wav $hz $s-in.wav $s-16k.wav"
    $ok = -not $LASTEXITCODE
    if ($ok) { cmd /c "piquito-c.exe --cpu --stream --json -m `"$Model`" $s-in.wav > $s-in.json"; $ok = -not $LASTEXITCODE }
    if ($ok) { cmd /c "piquito-c.exe --cpu --stream --json -m `"$Model`" $s-16k.wav > $s-16k.json"; $ok = -not $LASTEXITCODE }
    $ok = $ok -and ((Get-Item "$s-in.json").Length -gt 0) -and (same "$s-in.json" "$s-16k.json")
    if (-not $ok) { "piquito-c --stream: FAIL at $hz Hz - not the lines of the same samples resampled first"; exit 1 }
    "piquito-c --stream: test.wav at $hz Hz, resampled as it streams, as resampled first"
}
Remove-Item "$s-in.wav", "$s-16k.wav", "$s-in.json", "$s-16k.json"

# check-c.sh's pipe, through cmd's, which passes the bytes as they are; the
# file as stdin too, which seeks, so that both documents are named "-"
$p = 'tests\pipecheck'
cmd /c "tests\streamcheck.exe tests\data\test.wav 48000 $p-48k.wav $p-16k.wav"
$ok = -not $LASTEXITCODE
foreach ($w in 'tests\data\test.wav', "$p-48k.wav") {
    if ($ok) { cmd /c "piquito-c.exe --cpu --json -m `"$Model`" - < $w > $p-a.json"; $ok = -not $LASTEXITCODE }
    if ($ok) { cmd /c "type $w | piquito-c.exe --cpu --json -m `"$Model`" - > $p-b.json"; $ok = -not $LASTEXITCODE }
    $ok = $ok -and (same "$p-a.json" "$p-b.json")
}
if ($ok -and $gpuRuns) {
    cmd /c "piquito-c.exe --json -m `"$Model`" - < tests\data\test.wav > $p-a.json"; $ok = -not $LASTEXITCODE
    if ($ok) { cmd /c "type tests\data\test.wav | piquito-c.exe --json -m `"$Model`" - > $p-b.json"; $ok = -not $LASTEXITCODE }
    $ok = $ok -and (same "$p-a.json" "$p-b.json")
}
if ($ok) {
    $v = cmd /c "type tests\data\test.wav | piquito-c.exe --cpu -v -m `"$Model`" - 2>&1 > NUL"
    $ok = ($v -join ' ') -match 'transcribed as it is read'
}
Remove-Item "$p-48k.wav", "$p-16k.wav", "$p-a.json", "$p-b.json" -ErrorAction SilentlyContinue
if (-not $ok) { "piquito-c -: FAIL - a pipe's lines are not the file's, or it was not transcribed as it was read"; exit 1 }
"piquito-c -: a pipe at 16 and 48 kHz, transcribed as it is read, as the file reads"

# Line by line, as PowerShell gives a program's output, without the line
# ends (examples/transcribe writes the C runtime's CR LF) and less the two
# times it puts before a chunk's text, then joined: the example writes a
# chunk a line, the CLI a sentence. -cne, since -ne ignores case.
$wasGpu = $env:PIQUITO_GPU
$env:PIQUITO_GPU = '0'
$ex = cmd /c "examples\transcribe.exe `"$Model`" tests\data\test.wav" | ForEach-Object { ($_ -split ' ', 3)[2] }
$cli = cmd /c "piquito-c.exe --cpu --no-context --no-retry -m `"$Model`" tests\data\test.wav"
$env:PIQUITO_GPU = $wasGpu
if ((($ex -join ' ') -replace ' +', ' ') -cne (($cli -join ' ') -replace ' +', ' ')) { "examples/transcribe: FAIL - not the CLI's transcript"; exit 1 }
"examples/transcribe: the CLI's transcript without the context and the retry, through the library alone"
'check-c: all passed'
