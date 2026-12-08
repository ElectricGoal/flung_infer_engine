"""Paired per-problem comparison of engine configs on HumanEval (or GSM8K) over 3 seeds.

  python eval/compare.py --task humaneval --steps 64 gptq gptq_ss6 qp_kvfp8 pd_kvfp8   # table vs first tag
  python eval/compare.py --winner gptq gptq_ss6 ...                                    # prints best tag

Per problem p: pass rate r_p = mean over seeds. Difference vs the base config: d_p = r_p(B) - r_p(A).
Sign test on problems with d_p != 0 (two-sided exact binomial), and a 10k bootstrap over problems of
mean(d_p) (95% CI). Seed spread = max - min of per-seed accuracy.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"


def load(tag: str, task: str, steps: int) -> dict:
    path = RES / f"engine_{tag}_{task}_s{steps}.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
    per = {}
    for r in rows:
        per.setdefault(r["id"].split("@")[0], {})[r["seed"]] = r["correct"]
    return {"rows": rows, "per": per}


def sign_test(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)


def summary(d: dict) -> dict:
    rows = d["rows"]
    seeds = sorted({r["seed"] for r in rows})
    acc = {s: round(100 * statistics.mean(r["correct"] for r in rows if r["seed"] == s), 2) for s in seeds}
    nfe = [b["nfe"] for r in rows for b in r["per_block"]]
    return {"n": len(rows), "acc_per_seed": acc, "acc_mean": round(statistics.mean(acc.values()), 2) if acc else None,
            "seed_spread": round(max(acc.values()) - min(acc.values()), 2) if acc else None,
            "nfe_block_mean": round(statistics.mean(nfe), 2) if nfe else None,
            "nfe_block_median": statistics.median(nfe) if nfe else None,
            "tok_s": round(statistics.mean(r["tok_s"] for r in rows), 1) if rows else None,
            "peak_vram_mb": max((r["peak_vram_mb"] for r in rows), default=None)}


def paired(a: dict, b: dict, boot: int = 10000) -> dict:
    common = [p for p in a["per"] if p in b["per"] and len(a["per"][p]) == len(b["per"][p]) == 3]
    d = [statistics.mean(b["per"][p].values()) - statistics.mean(a["per"][p].values()) for p in common]
    if not d:
        return {"n_problems": 0}
    wins, losses = sum(x > 0 for x in d), sum(x < 0 for x in d)
    rng = random.Random(0)
    bs = sorted(statistics.mean(rng.choice(d) for _ in d) for _ in range(boot))
    return {"n_problems": len(common), "mean_diff_pts": round(100 * statistics.mean(d), 2),
            "ci95_pts": [round(100 * bs[int(0.025 * boot)], 2), round(100 * bs[int(0.975 * boot)], 2)],
            "problems_better": wins, "problems_worse": losses, "sign_test_p": round(sign_test(wins, losses), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--task", default="humaneval")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--winner", action="store_true")
    a = ap.parse_args()
    data = {t: load(t, a.task, a.steps) for t in a.tags}
    if a.winner:
        print(max(a.tags, key=lambda t: summary(data[t])["acc_mean"] or -1))
        return
    base = a.tags[0]
    for t in a.tags:
        row = {"tag": t, "task": a.task, "steps": a.steps, **summary(data[t])}
        if t != base:
            row[f"vs_{base}"] = paired(data[base], data[t])
        print(json.dumps(row))


if __name__ == "__main__":
    main()
