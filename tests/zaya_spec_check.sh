#!/usr/bin/env bash
# Greedy self-speculative decoding must give the autoregressive output token for token.
#   tests/zaya_spec_check.sh ENGINE_FILE IDS_FILE [MAX_NEW]   (IDS_FILE: one prompt of token ids per line)
set -e
B=$(dirname "$0")/../build/zaya_engine
N=${3:-256}
"$B" "$1" --ar --max-new "$N" < "$2" > /tmp/zaya_ar.$$.jsonl
"$B" "$1" --max-new "$N" < "$2" > /tmp/zaya_spec.$$.jsonl
python3 - /tmp/zaya_ar.$$.jsonl /tmp/zaya_spec.$$.jsonl <<'P'
import json, sys
a = [json.loads(l) for l in open(sys.argv[1])]
b = [json.loads(l) for l in open(sys.argv[2])]
same = sum(x["ids"] == y["ids"] for x, y in zip(a, b))
ta, tb = sum(x["n_tokens"] - 1 for x in a), sum(y["n_tokens"] - 1 for y in b)
da, db = sum(x["decode_ms"] for x in a), sum(y["decode_ms"] for y in b)
fb = sum(y["forwards"] for y in b)
for i, (x, y) in enumerate(zip(a, b)):
    if x["ids"] != y["ids"]:
        k = next((j for j, (p, q) in enumerate(zip(x["ids"], y["ids"])) if p != q), min(len(x["ids"]), len(y["ids"])))
        print(f"prompt {i}: first difference at token {k} of {len(x['ids'])} / {len(y['ids'])}")
print(f"identical: {same} of {len(a)} prompts | AR {1e3 * ta / da:.1f} tok/s, {da / max(1, sum(x['forwards'] for x in a)):.2f} ms/forward | "
      f"speculative {1e3 * tb / db:.1f} tok/s, {db / fb:.2f} ms/forward, {tb / fb:.3f} tokens/forward")
sys.exit(0 if same == len(a) else 1)
P
rm -f /tmp/zaya_ar.$$.jsonl /tmp/zaya_spec.$$.jsonl
