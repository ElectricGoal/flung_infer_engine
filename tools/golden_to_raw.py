#!/usr/bin/env python3
"""Golden run -> engine replay inputs:  golden_to_raw.py golden/<run> out/<run>
Writes ids.txt (manifest prompt_ids), noise.raw (all draws in order, fp32), force.raw (teacher forcing:
per block int32 [nsteps, n] + committed ids, then per step x_in and hint (0, then previous step's x0))."""
import ast, json, os, sys
import numpy as np
from safetensors.numpy import load_file


def field(m, k):
    v = m[k]
    return ast.literal_eval(v) if isinstance(v, str) and v[:1] in "[{" else v


def main(run, out):
    os.makedirs(out, exist_ok=True)
    m = json.load(open(os.path.join(run, "manifest.json")))
    ids = field(m, "prompt_ids")
    with open(os.path.join(out, "ids.txt"), "w") as f:
        f.write(" ".join(map(str, ids)) + "\n")
    noise = load_file(os.path.join(run, "noise.safetensors"))
    with open(os.path.join(out, "noise.raw"), "wb") as f:
        for k in sorted(noise):
            f.write(noise[k].astype(np.float32).tobytes())
    st = load_file(os.path.join(run, "steps.safetensors"))
    steps, blocks = field(m, "steps"), field(m, "blocks")
    with open(os.path.join(out, "force.raw"), "wb") as f:
        j = 0
        for b, blk in enumerate(blocks):
            n = len(blk["ids"])
            f.write(np.array([blk["nfe"], n], np.int32).tobytes() + np.array(blk["ids"], np.int32).tobytes())
            hint = np.zeros((n, 3584), np.float32)
            for i in range(blk["nfe"]):
                assert steps[j]["block"] == b and steps[j]["step"] == i, (j, steps[j])
                f.write(st[f"s{j:04d}.x_in"].astype(np.float32).tobytes() + hint.tobytes())
                hint = st.get(f"s{j:04d}.x0")
                j += 1
    s = m["settings"]
    json.dump({"pad": m["pad"], "n_prompt": len(ids), "steps": s["steps"], "max_new": s["max_new_tokens"],
               "nfe_per_block": m["nfe_per_block"], "n_blocks": len(blocks), "n_draws": len(noise)},
              open(os.path.join(out, "meta.json"), "w"))
    print(out, len(ids), "prompt ids,", len(noise), "draws,", len(blocks), "blocks,", j, "steps")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
