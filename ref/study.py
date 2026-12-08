"""Quantization sensitivity study on the golden runs (layer-major teacher-forced replay).

  python ref/study.py calib  --golden golden          # calib stats, AWQ scales, GPTQ weights -> golden/quant
  python ref/study.py sweep  --golden golden --runs gsm8k0_s32,humaneval0_s32,chat0_s64
  python ref/study.py layers --golden golden --runs chat0_s32     # per-block / per-linear RTN sensitivity

Results are appended as JSON lines to golden/quant/study.jsonl (one line per config).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

import quant as Q
from configs import LIN, Artifacts, make_hooks
from replay import Hooks, Replay, compare, load_run
from stream_model import DEFAULT_MODEL_DIR, load_streamed

N_AWQ_TOKENS = 4096


def calibrate(rp: Replay, runs, qdir: Path):
    (qdir / "gptq").mkdir(parents=True, exist_ok=True)
    buf = {}
    stats, awq, awq_loss = {}, {}, {}

    def observe(layer, name, x):
        x = x.reshape(-1, x.shape[-1]).float()
        b = buf.setdefault(name, {"xmax": torch.zeros(x.shape[1], device=x.device),
                                  "H": torch.zeros(x.shape[1], x.shape[1], device=x.device), "n": 0, "xs": []})
        b["xmax"] = torch.maximum(b["xmax"], x.abs().amax(0))
        b["H"] += x.T @ x
        b["n"] += x.shape[0]
        b["xs"].append(x[torch.randperm(x.shape[0], device=x.device)[: max(1, N_AWQ_TOKENS // 32)]].bfloat16())

    def post_layer(layer, replay):
        t0 = time.perf_counter()
        out = {}
        for name in LIN:
            b = buf.pop(name)
            w = replay.worker.get_parameter(name).data
            xs = torch.cat(b["xs"])[:N_AWQ_TOKENS]
            s, losses = Q.awq_search(w, xs)
            awq[f"L{layer}.{name}.s"] = s.cpu()
            awq_loss[f"L{layer}.{name}"] = {"rtn": losses[0], "best": min(losses), "alpha": losses.index(min(losses)) / 20}
            stats[f"L{layer}.{name}.xmax"] = b["xmax"].cpu()
            q, sc, z = Q.gptq(w, b["H"] / b["n"])
            out[f"{name}.q"], out[f"{name}.scale"], out[f"{name}.zero"] = q.cpu(), sc.half().cpu(), z.to(torch.uint8).cpu()
        save_file(out, str(qdir / "gptq" / f"L{layer:02d}.safetensors"))
        print(f"calib layer {layer} {time.perf_counter() - t0:.1f}s", flush=True)

    rp.run(runs, Hooks(observe=observe, post_layer=post_layer), outputs=False)
    save_file(stats, str(qdir / "calib_stats.safetensors"))
    save_file(awq, str(qdir / "awq.safetensors"))
    (qdir / "awq_loss.json").write_text(json.dumps(awq_loss, indent=1))


def act_stats(rp: Replay, runs, qdir: Path):
    """Activation outlier profile of every trunk linear input on the golden states (bf16 stream)."""
    acc = {}

    def observe(layer, name, x):
        x = x.reshape(-1, x.shape[-1]).float()
        ch = x.abs().amax(0)
        err = ((Q.act_int8(x) - x).pow(2).sum() / x.pow(2).sum()).item()
        a = acc.setdefault((layer, name), {"ch": torch.zeros_like(ch), "err": [], "tokmax": 0.0})
        a["ch"] = torch.maximum(a["ch"], ch)
        a["err"].append(err)

    rp.run(runs, Hooks(observe=observe), outputs=False)
    rows = []
    for (layer, name), a in sorted(acc.items()):
        ch = a["ch"]
        rows.append({"layer": layer, "linear": name, "chmax_over_median": (ch.max() / ch.median()).item(),
                     "absmax": ch.max().item(), "top_channels": ch.topk(4).indices.tolist(),
                     "a8_rel_mse": sum(a["err"]) / len(a["err"])})
    (qdir / "act_outliers.json").write_text(json.dumps(rows, indent=1))
    return rows


def evaluate(rp, runs, ref, name, spec, art, out_path: Path):
    t0 = time.perf_counter()
    res = rp.run(runs, make_hooks(spec, art))
    m = compare(runs, ref, res)
    per_run = {r.name: compare([r], [a], [b])["all"] for r, a, b in zip(runs, ref, res)}
    row = {"config": name, "spec": {k: (sorted(v) if isinstance(v, set) else v) for k, v in spec.items()},
           "metrics": m, "per_run": per_run, "seconds": time.perf_counter() - t0}
    with out_path.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"{name:28s} agree={m['all']['argmax_agree']:.4f} cos={m['all']['x0_cos']:.4f} "
          + " ".join(f"{k}:{v['argmax_agree']:.3f}/{v['x0_cos']:.3f}" for k, v in m.items() if k != "all")
          + f" ({row['seconds']:.0f}s)", flush=True)
    return res


SWEEP = [
    ("w4_rtn", {"w": "rtn"}),
    ("w4_awq", {"w": "awq"}),
    ("w4_gptq", {"w": "gptq"}),
    ("w4_rtn_a8", {"w": "rtn", "a8": "all"}),
    ("w4_awq_a8", {"w": "awq", "a8": "all"}),
    ("w4_gptq_a8", {"w": "gptq", "a8": "all"}),
    ("w4_gptq_a8_no_down", {"w": "gptq", "a8": "no_down"}),
    ("w4_gptq_a8_smooth_down", {"w": "gptq", "a8": "smooth_down"}),
    ("w4_awq_a8_no_down", {"w": "awq", "a8": "no_down"}),
    ("bf16_a8", {"a8": "all"}),
    ("head_w8", {"head": "w8"}),
    ("head_w4", {"head": "w4"}),
    ("kv_fp8", {"kv": "fp8"}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calib", "sweep", "layers"])
    ap.add_argument("--golden", default="golden")
    ap.add_argument("--runs", default="gsm8k0_s32,humaneval0_s32,chat0_s64")
    ap.add_argument("--configs", default=None, help="comma list of SWEEP names (default all)")
    ap.add_argument("--extra", default=None, help='extra config as JSON: {"name": spec}')
    a = ap.parse_args()
    g = Path(a.golden)
    qdir = g / "quant"
    qdir.mkdir(parents=True, exist_ok=True)
    model, st, (mf, gf, cf) = load_streamed()
    rp = Replay(model, mf, gf, DEFAULT_MODEL_DIR / "model.safetensors")
    if a.cmd == "calib":
        runs = [load_run(d, stride=3) for d in sorted((g / "calib").iterdir()) if (d / "manifest.json").exists()]
        print(f"calibration: {len(runs)} runs, {sum(len(r.steps) for r in runs)} denoise states")
        calibrate(rp, runs, qdir)
        return
    runs = [load_run(g / n) for n in a.runs.split(",")]
    ref = rp.run(runs, Hooks())
    sanity = {r.name: sum((s["argmax"] == x["argmax"]).float().mean().item() for s, x in zip(r.steps, rr)) / len(r.steps)
              for r, rr in zip(runs, ref)}
    print("bf16 replay vs sequential golden argmax agreement:", sanity, flush=True)
    art = Artifacts(qdir)
    out = qdir / ("study.jsonl" if a.cmd == "sweep" else "layers.jsonl")
    with out.open("a") as f:
        f.write(json.dumps({"config": "_replay_sanity", "runs": a.runs, "bf16_replay_vs_golden": sanity}) + "\n")
    if a.cmd == "sweep":
        act_stats(rp, runs, qdir)
        todo = SWEEP if not a.configs else [c for c in SWEEP if c[0] in a.configs.split(",")]
        if a.extra:
            todo = todo + list(json.loads(a.extra).items())
        for name, spec in todo:
            evaluate(rp, runs, ref, name, spec, art, out)
    else:
        for lin in LIN:
            evaluate(rp, runs, ref, f"rtn_only_{lin}", {"w": "rtn", "linears": {lin}}, art, out)
        for layer in range(model.config.depth):
            evaluate(rp, runs, ref, f"rtn_only_L{layer:02d}", {"w": "rtn", "layers": {layer}}, art, out)


if __name__ == "__main__":
    main()
