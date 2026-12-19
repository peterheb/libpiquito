#!/bin/sh
# What a make check run skipped, from its log ($1), in two lists. A step
# skipped for what the machine lacks (a CPU feature, a GPU, a build without
# CUDA or Vulkan) is in the nature of the machine: another board runs it.
# A step skipped for a missing file or package (a model, a corpus, a
# checkout, sentencepiece, torchaudio) is a check this machine could have
# run and did not, and a run with one is not a clean run: a published
# Ultra without its languages and the int8 cross-attention's 14 -> 16 both
# passed every run on a Mac whose models/ lacked Ultra and the Cohere
# golden, and failed on the 9950X, which had them.
hw='this CPU has no|built without|no CUDA GPU|no Vulkan GPU|no GPU runs|does not take its GPU'
grep -i 'skipped' "$1" | grep -E "$hw" > "$1.hw"
grep -i 'skipped' "$1" | grep -v -E "$hw" > "$1.data"
if [ -s "$1.hw" ]; then
  echo "make check: $(wc -l < "$1.hw" | tr -d ' ') skipped for what this machine lacks:"
  sed 's/^/  /' "$1.hw"
fi
if [ -s "$1.data" ]; then
  echo "make check: $(wc -l < "$1.data" | tr -d ' ') skipped for a missing file or package - not a clean run:"
  sed 's/^/  /' "$1.data"
else
  echo "make check: nothing skipped for a missing file or package"
fi
rm -f "$1.hw" "$1.data"
