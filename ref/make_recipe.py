"""Mixed-precision recipe for the converter from the layer units (golden/quant/layers.jsonl) and the
per-matrix error proxy (golden/quant/matrix_error_proxy.json).

Measured: gain G_j of raising block j (all 4 matrices) to W8 over the all-GPTQ-W4 base, and gain of
raising one matrix type in every block. Estimated: per-matrix gain g_jm = G_j * share_jm, with
share_jm = matrix m's share of block j's GPTQ output-error energy on the golden states.
Greedy by g_jm / extra_bytes under each budget. Prediction = base + sum of picked g_jm (additive model).

  python ref/make_recipe.py --quant golden/quant [--budgets 0.5,1.0]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PARAMS = {"attn.qkv.weight": 10752 * 3584, "attn.proj.weight": 3584 * 3584,
          "mlp.0.weight": 19200 * 3584, "mlp.2.weight": 3584 * 9600}
SHORT = {"attn.qkv.weight": "qkv", "attn.proj.weight": "proj", "mlp.0.weight": "up", "mlp.2.weight": "down"}
EXTRA_BYTES_PER_PARAM = 0.5  # W8 g128 (1 + 4/128 B) minus W4 g128 (0.5 + 4/128 B)


def score(m: dict) -> float:
    return m["all"]["argmax_agree"] + m["all"]["x0_cos"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", default="golden/quant")
    ap.add_argument("--budgets", default="0.5,1.0")
    a = ap.parse_args()
    q = Path(a.quant)
    rows = {}
    for line in (q / "layers.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "metrics" in r:
            rows[r["config"]] = r["metrics"]
    base = rows["gptq_base"]
    proxy = json.loads((q / "matrix_error_proxy.json").read_text())
    energy = {(p["layer"], p["linear"]): p["err_energy"] for p in proxy}
    depth = 1 + max(l for l, _ in energy)

    def delta(cfg):
        m = rows[cfg]
        return {k: {"agree": m[k]["argmax_agree"] - base[k]["argmax_agree"], "cos": m[k]["x0_cos"] - base[k]["x0_cos"]}
                for k in ("early", "mid", "late", "all") if k in m}

    blocks = []
    mats = []
    for j in range(depth):
        cfg = f"gptq_w8_L{j:02d}"
        if cfg not in rows:
            continue
        G = score(rows[cfg]) - score(base)
        tot = sum(energy[(j, n)] for n in PARAMS)
        blocks.append({"layer": j, "gain_score": G, "delta": delta(cfg)})
        for n in PARAMS:
            share = energy[(j, n)] / tot
            g = G * share
            cost = PARAMS[n] * EXTRA_BYTES_PER_PARAM
            mats.append({"layer": j, "matrix": SHORT[n], "name": f"blocks.{j}.{n[:-len('.weight')]}",
                         "gain_est": g, "share": share, "extra_mb": cost / 2**20, "gain_per_mb": g / (cost / 2**20)})
    types = {SHORT[n]: delta(f"gptq_w8_{n}") for n in PARAMS if f"gptq_w8_{n}" in rows}
    type_est = {SHORT[n]: sum(m["gain_est"] for m in mats if m["matrix"] == SHORT[n]) for n in PARAMS}
    mats.sort(key=lambda m: -m["gain_per_mb"])
    out = {"base_all_gptq_w4": base, "bf16_floor": rows.get("bf16_floor"),
           "block_ranking": sorted(blocks, key=lambda b: -b["gain_score"]),
           "matrix_type_measured": types, "matrix_type_estimated_score_gain": type_est,
           "matrix_ranking": mats, "recipes": {}}
    for b in map(float, a.budgets.split(",")):
        picked, used = [], 0.0
        for m in mats:
            if m["gain_est"] <= 0:
                break
            if used + m["extra_mb"] <= b * 1024:
                picked.append(m)
                used += m["extra_mb"]
        recipe = {m["name"]: 8 for m in sorted(picked, key=lambda m: (m["layer"], m["matrix"]))}
        (q / f"mixed_recipe_{b:g}gb.json").write_text(json.dumps(recipe, indent=1) + "\n")
        pred = score(base) + sum(m["gain_est"] for m in picked)
        out["recipes"][f"{b:g}gb"] = {"extra_mb": used, "n_matrices": len(picked), "predicted_score": pred,
                                      "base_score": score(base), "file": f"mixed_recipe_{b:g}gb.json",
                                      "validate_spec": {"w": "gptq", "w8": [[m["layer"], k] for m in picked
                                                                           for k, v in SHORT.items() if v == m["matrix"]]}}
        print(f"budget {b:g} GB: {len(picked)} matrices, {used:.0f} MB, predicted score {pred:.4f} "
              f"(base {score(base):.4f}; score = agree_all + x0cos_all)")
    (q / "mixed_recipe_analysis.json").write_text(json.dumps(out, indent=1))
    print("top blocks:", [(b["layer"], round(b["gain_score"], 4)) for b in out["block_ranking"][:10]])
    print("types measured:", {k: {kk: round(vv, 4) for kk, vv in v["all"].items()} for k, v in types.items()})


if __name__ == "__main__":
    main()
