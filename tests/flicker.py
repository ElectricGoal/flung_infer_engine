#!/usr/bin/env python3
"""Which positions change argmax between consecutive golden steps (the stop rule compares all positions)?
  flicker.py golden/<run> [engine_forced_steps.bin]"""
import ast, json, sys
import numpy as np
from safetensors.numpy import load_file
sys.path.insert(0, "tests")
from compare_golden import read_steps

run = sys.argv[1]
m = json.load(open(f"{run}/manifest.json"))
g = load_file(f"{run}/steps.safetensors")
blocks = m["blocks"] if isinstance(m["blocks"], list) else ast.literal_eval(m["blocks"])
ids = np.array(blocks[0]["ids"])
end = int(np.where(ids == 151645)[0][0]) if (ids == 151645).any() else len(ids)
nsteps = blocks[0]["nfe"]
am = np.stack([g[f"s{j:04d}.argmax"] for j in range(nsteps)])
print(f"block 0: {nsteps} steps, <|im_end|> at position {end}; positions > {end} are the tail")
last_change = {}
for j in range(1, nsteps):
    ch = np.where(am[j] != am[j - 1])[0]
    for p in ch:
        last_change[int(p)] = j
    if j >= 10:
        desc = ", ".join(f"{p}:{am[j-1][p]}->{am[j][p]}" for p in ch[:8])
        print(f"step {j:2d}: {len(ch):3d} changed  tail-only={bool(len(ch)) and bool((ch > end).all())}  {desc}")
late = {p: j for p, j in last_change.items() if j >= 16}
print("positions changing at step >= 16:", sorted(late), "(tail-only)" if all(p > end for p in late) else "(includes reply)")
if len(sys.argv) > 2:
    recs = read_steps(sys.argv[2])
    for j in (16, 25, 35, 43):
        if j >= len(recs):
            continue
        e = recs[j][3]
        v, ix = g[f"s{j:04d}.top5_val"], g[f"s{j:04d}.top5_idx"]
        margin = v[:, 0] - v[:, 1]
        dis = np.where(e != am[j])[0]
        print(f"step {j}: engine!=golden at {dis.tolist()}; golden top1-top2 margin there {np.round(margin[dis], 3).tolist()}; "
              f"median margin reply {np.median(margin[:end+1]):.2f} tail {np.median(margin[end+1:]):.2f}")
        for p in sorted(late)[:6]:
            print(f"   pos {p}: golden top2 {ix[p,:2].tolist()} vals {np.round(v[p,:2],3).tolist()} engine {int(e[p])}")
