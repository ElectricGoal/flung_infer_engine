#!/usr/bin/env bash
# Needle-in-haystack over ~N tokens of filler: tests/long_context.sh [filler_paragraphs] [engine flags]
set -e
cd "$(dirname "$0")/.."
n=${1:-60}; shift || true
para="The archive room held shelves of ledgers, maps and letters, sorted by year and by the family that had donated them. "
p=""; for i in $(seq $n); do p+="$para"; [ $i -eq $((n / 3)) ] && p+="The secret code word is PERIWINKLE-47. "; done
.venv/bin/python tools/flung "$p
What is the secret code word mentioned in the text above? Answer with the code word only." --max-new 128 --ctx 4608 "$@"
