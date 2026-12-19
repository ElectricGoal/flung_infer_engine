#!/usr/bin/env bash
# Sampling with speculation: (1) the same seed gives the same reply; (2) at temperature 1e-3 the reply is the greedy one
# (block verification of near one-hot distributions accepts exactly the drafts greedy verification accepts).
#   tests/zaya_sample_check.sh ENGINE_FILE IDS_FILE [MAX_NEW]
set -e
B=$(dirname "$0")/../build/zaya_engine
N=${3:-128}
T=/tmp/zaya_sample.$$
"$B" "$1" --max-new "$N" --temperature 0.6 --top-p 0.95 --seed 7 < "$2" > $T.a
"$B" "$1" --max-new "$N" --temperature 0.6 --top-p 0.95 --seed 7 < "$2" > $T.b
"$B" "$1" --max-new "$N" --temperature 0.001 --seed 7 < "$2" > $T.c
"$B" "$1" --max-new "$N" --ar < "$2" > $T.g
python3 - $T.a $T.b $T.c $T.g <<'P'
import json, sys
a, b, c, g = ([json.loads(l) for l in open(p)] for p in sys.argv[1:])
same_seed = sum(x["ids"] == y["ids"] for x, y in zip(a, b))
cold = sum(x["ids"] == y["ids"] for x, y in zip(c, g))
differs = sum(x["ids"] != y["ids"] for x, y in zip(a, g))
tpf = sum(x["n_tokens"] - 1 for x in a) / sum(x["forwards"] for x in a)
print(f"same seed identical {same_seed}/{len(a)} | temperature 1e-3 == greedy {cold}/{len(c)} | "
      f"temperature 0.6 differs from greedy in {differs}/{len(a)}, {tpf:.3f} tokens/forward")
sys.exit(0 if same_seed == len(a) and cold == len(c) else 1)
P
rm -f $T.a $T.b $T.c $T.g
