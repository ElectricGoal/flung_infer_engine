"""Proxy-based mixed-precision ranking over all 136 (layer, matrix) entries (CPU only).

proxy_ij = GPTQ output-error energy of matrix j in block i (matrix_error_proxy.json) divided by the
mean residual-stream energy entering block i (golden per-layer dumps; the next LayerNorm divides by
that norm, so this is the error the block actually injects). Per-type multipliers k_m are fitted so
that, per matrix type, the predicted gains sum to the measured "type m everywhere at W8" gains
(layers.jsonl). Validation: Spearman correlation of predicted vs measured per-block gains for every
block with a measured gptq_w8_L unit. Greedy by predicted gain / extra MB under each budget.

  python ref/proxy_recipe.py --quant golden/quant --golden golden
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from make_recipe import EXTRA_BYTES_PER_PARAM, PARAMS, SHORT, score

RUNS = ("gsm8k0_s32", "chat0_s64", "humaneval0_s32")


def residual_energy(golden: Path, depth: int) -> list[float]:
    """Geometric mean over runs of the mean per-token ||h||^2 entering each block (b0s0 + clean pass)."""
    from safetensors.torch import load_file

    logs = [0.0] * depth
    for run in RUNS:
        t = load_file(str(golden / run / "hidden_denoise_b0s0.safetensors"))
        c = load_file(str(golden / run / "hidden_clean_lastprefill.safetensors"))
        for i, k in enumerate(["h_in"] + [f"h_{j:02d}" for j in range(depth - 1)]):
            e = 0.5 * (t[k].pow(2).sum(-1).mean().item() + c[k].pow(2).sum(-1).mean().item())
            logs[i] += math.log(e) / len(RUNS)
    return [math.exp(x) for x in logs]


def spearman(a: list[float], b: list[float]) -> float:
    def ranks(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        for k, i in enumerate(order):
            r[i] = k
        return r

    ra, rb = ranks(a), ranks(b)
    n = len(a)
    return 1 - 6 * sum((x - y) ** 2 for x, y in zip(ra, rb)) / (n * (n * n - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", default="golden/quant")
    ap.add_argument("--golden", default="golden")
    ap.add_argument("--budgets", default="0.5,1.0")
    a = ap.parse_args()
    q = Path(a.quant)
    rows = {}
    for line in (q / "layers.jsonl").read_text().splitlines():
        r = json.loads(line)
        rows[r["config"]] = r["metrics"]
    base = score(rows["gptq_base"])
    proxy = json.loads((q / "matrix_error_proxy.json").read_text())
    depth = 1 + max(p["layer"] for p in proxy)
    resid = residual_energy(Path(a.golden), depth)
    raw = {(p["layer"], p["linear"]): p["err_energy"] / resid[p["layer"]] for p in proxy}
    k = {}
    for n in PARAMS:
        measured = score(rows[f"gptq_w8_{n}"]) - base
        k[n] = measured / sum(raw[(i, n)] for i in range(depth))
    entries = []
    for (i, n), v in raw.items():
        g = k[n] * v
        mb = PARAMS[n] * EXTRA_BYTES_PER_PARAM / 2**20
        entries.append({"layer": i, "matrix": SHORT[n], "name": f"blocks.{i}.{n[:-len('.weight')]}",
                        "proxy": v, "gain_pred": g, "extra_mb": mb, "gain_per_mb": g / mb})
    entries.sort(key=lambda e: -e["gain_per_mb"])
    measured_blocks = sorted(int(c[-2:]) for c in rows if c.startswith("gptq_w8_L"))
    pred_b = [sum(e["gain_pred"] for e in entries if e["layer"] == i) for i in measured_blocks]
    meas_b = [score(rows[f"gptq_w8_L{i:02d}"]) - base for i in measured_blocks]
    rho = spearman(pred_b, meas_b) if len(measured_blocks) > 2 else float("nan")
    noise = (sum(x * x for x in meas_b) / len(meas_b)) ** 0.5 if meas_b else float("nan")
    out = {"method": __doc__.split("\n\n")[1], "type_multipliers": {SHORT[n]: v for n, v in k.items()},
           "validation": {"blocks": measured_blocks, "pred_block_gain": pred_b, "measured_block_gain": meas_b,
                          "spearman": rho, "rms_measured_block_gain": noise},
           "score": "argmax_agree_all + x0_cos_all on the 4 replay runs", "base_score": base,
           "ranking": entries, "recipes": {}}
    for b in map(float, a.budgets.split(",")):
        picked, used = [], 0.0
        for e in entries:
            if used + e["extra_mb"] <= b * 1024:
                picked.append(e)
                used += e["extra_mb"]
        out["recipes"][f"{b:g}gb"] = {"extra_mb": used, "predicted_score": base + sum(e["gain_pred"] for e in picked),
                                      "recipe": {e["name"]: 8 for e in sorted(picked, key=lambda e: (e["layer"], e["matrix"]))}}
        print(f"+{b:g} GB: {len(picked)} matrices {used:.0f} MB, predicted score {out['recipes'][f'{b:g}gb']['predicted_score']:.4f} "
              f"(base {base:.4f}); picks: {[(e['layer'], e['matrix']) for e in picked]}")
    (q / "mixed_recipe_proxy.json").write_text(json.dumps(out, indent=1))
    print(f"spearman(pred, measured) over blocks {measured_blocks}: {rho:.3f}; rms measured block gain {noise:.5f}")
    print("type multipliers:", {SHORT[n]: f"{v:.3g}" for n, v in k.items()})


if __name__ == "__main__":
    main()
