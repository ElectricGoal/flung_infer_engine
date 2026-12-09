#!/usr/bin/env python3
"""Compare an engine --step-dump against golden steps.safetensors, and FLUNG_DUMP hidden states against
golden hidden_*.safetensors.
  compare_golden.py steps  golden/<run> engine_steps.bin
  compare_golden.py hidden golden/<run>/hidden_X.safetensors engine_dump.bin N_ROWS
"""
import ast, json, sys
import numpy as np
from safetensors.numpy import load_file

D, L = 3584, 34


def cos(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def rel(a, b):
    return float(np.linalg.norm(a.astype(np.float64) - b) / (np.linalg.norm(b) + 1e-30))


def read_steps(path):
    buf = open(path, "rb").read()
    o, recs = 0, []
    while o < len(buf):
        blk, step, n = np.frombuffer(buf, np.int32, 3, o); o += 12
        x_in = np.frombuffer(buf, np.float32, n * D, o).reshape(n, D); o += 4 * n * D
        am = np.frombuffer(buf, np.int32, n, o); o += 4 * n
        x0 = np.frombuffer(buf, np.float32, n * D, o).reshape(n, D); o += 4 * n * D
        recs.append((int(blk), int(step), x_in, am, x0))
    return recs


def steps_cmp(run, path):
    m = json.load(open(f"{run}/manifest.json"))
    gsteps = m["steps"] if isinstance(m["steps"], list) else ast.literal_eval(m["steps"])
    g = load_file(f"{run}/steps.safetensors")
    recs = read_steps(path)
    first_div, agree_all = None, []
    print(" j blk stp  argmax_agree  x_in_cos   x0_cos   top1_in_golden_top5")
    for j, (blk, step, x_in, am, x0) in enumerate(recs):
        if j >= len(gsteps):
            print(f"engine ran past golden ({len(recs)} vs {len(gsteps)} steps)")
            break
        assert gsteps[j]["block"] == blk and gsteps[j]["step"] == step, (j, gsteps[j], blk, step)
        ga = g[f"s{j:04d}.argmax"]
        agree = float((ga == am).mean())
        top5 = g[f"s{j:04d}.top5_idx"]
        in5 = float((top5 == am[:, None]).any(1).mean())
        gx0 = g.get(f"s{j:04d}.x0")
        c0 = cos(x0, gx0) if gx0 is not None else float("nan")
        agree_all.append(agree)
        if agree < 1 and first_div is None:
            first_div = j
        print(f"{j:2d} {blk:3d} {step:3d}  {agree:12.4f}  {cos(x_in, g[f's{j:04d}.x_in']):8.6f}  {c0:8.6f}  {in5:.4f}")
    print(f"mean argmax agreement {np.mean(agree_all):.4f}; first step with any disagreement: {first_div}")


def hidden_cmp(gpath, dump, n):
    g = load_file(gpath)
    d = np.fromfile(dump, np.float32)
    hs = d[: (L + 1) * 128 * D].reshape(L + 1, 128, D)[:, :n]
    print(f"h_in   cos {cos(hs[0], g['h_in']):.6f} rel {rel(hs[0], g['h_in']):.4f}")
    for i in range(L):
        print(f"h_{i:02d}  cos {cos(hs[i + 1], g[f'h_{i:02d}']):.6f} rel {rel(hs[i + 1], g[f'h_{i:02d}']):.4f}")


if __name__ == "__main__":
    if sys.argv[1] == "steps":
        steps_cmp(sys.argv[2], sys.argv[3])
    else:
        hidden_cmp(sys.argv[2], sys.argv[3], int(sys.argv[4]))
