"""core/qwen_text.c's tokenizer and word split against transformers', on awkward
text. Needs transformers.

    python tests/qwentok.py models/src/Qwen3-ASR-0.6B-hf tests/qwencheck models/qwen3-asr-0.6b.pkf
"""

import subprocess
import sys

from transformers import AutoProcessor

LINES = [
    "system\\n",
    "user\\n",
    "assistant\\n",
    "\\n",
    "language Chinese",
    "language English",
    "甚至出现交易几乎停滞的情况。",
    "Hello, world! It's a test: don't we'll they've I'm he'd she's THEY'RE.",
    "  leading and  double   spaces  ",
    "trailing newline\\n\\n",
    "mixed\\r\\nline\\rends\\n x",
    "数字 123 and 4.5% of $6,789.00",
    "日本語のテキストとカタカナ、한국어 텍스트",
    "Ελληνικά русский العربية हिन्दी ไทย",
    "emoji 😀👍🏽 and symbols ©®™ — – … “quotes” «guillemets»",
    "tabs\there",
    "'s 're 'x '",
    "a'b ''  ' '",
    "١٢٣ ٤٥٦ ½ ² Ⅷ",
    "ＦＵＬＬ　ｗｉｄｔｈ　１２３，。！？",
    "café naïve Ångström ß ı",
    "​ zero width   nbsp 　 ideographic",
    "你好，世界！Hello世界123你好 foo-bar_baz",
    "a \\n b \\n\\n  c  \\r\\n\\n d",
    "x.\\n\\n y!\\r\\n z",
    "don't-stop it's 他's 123abc abc123",
]


def main():
    tok = AutoProcessor.from_pretrained(sys.argv[1])
    out = subprocess.run(
        [sys.argv[2], "-e", sys.argv[3]],
        input="\n".join(LINES) + "\n",
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\n")
    bad = 0
    for line, got in zip(LINES, out):
        text = line.replace("\\n", "\n").replace("\\r", "\r")
        ids, words = got.split("\t")
        want = tok.tokenizer(text, add_special_tokens=False)["input_ids"]
        want_words = tok.split_words_for_alignment(text, "English")
        ok = [int(x) for x in ids.split()] == want and (
            words.split("|") if words else []
        ) == [w for w in want_words]
        if not ok:
            bad += 1
            print(
                "DIFFER %r\n  C  %s\n     %s\n  hf %s\n     %s"
                % (line, ids, words, want, want_words)
            )
    print("%d lines, %d differ" % (len(LINES), bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
