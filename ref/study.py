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

    @torch.autocast("cuda", enabled=False)  # fp32 Gram matrix: bf16 autocast breaks positive-definiteness
    def observe(layer, name, x):
        x = x.reshape(-1, x.shape[-1]).float()
        b = buf.setdefault(name, {"xmax": torch.zeros(x.shape[1], device=x.device),
                                  "H": torch.zeros(x.shape[1], x.shape[1], device=x.device), "n": 0, "xs": []})
        b["xmax"] = torch.maximum(b["xmax"], x.abs().amax(0))
        b["H"] += x.T @ x
        b["n"] += x.shape[0]
        b["xs"].append(x[torch.randperm(x.shape[0], device=x.device)[: max(1, N_AWQ_TOKENS // 32)]].bfloat16())

    @torch.autocast("cuda", enabled=False)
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

    @torch.autocast("cuda", enabled=False)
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
        # calibration needs no logits: park the head, normalize(E) and the streaming worker on CPU
        for t in [model.output_head.proj.weight, model.normalized_embed_bf16, *st.worker.parameters()]:
            t.data = t.data.cpu()
        torch.cuda.empty_cache()
        calibrate(rp, runs, qdir)
        return
    runs = [load_run(g / n) for n in a.runs.split(",")]
    art = Artifacts(qdir)
    out = qdir / ("study.jsonl" if a.cmd == "sweep" else "layers.jsonl")
    ref = bf16_reference(rp, runs, qdir, a.runs, out)
    if a.configs == "proxy":
        matrix_error_proxy(rp, runs, qdir, art)
        return
    if a.cmd == "sweep":
        todo = SWEEP if not a.configs else [c for c in SWEEP if c[0] in a.configs.split(",")]
        if a.configs and "act_stats" in a.configs.split(","):
            act_stats(rp, runs, qdir)
    else:
        todo = LAYER_CONFIGS if not a.configs else [c for c in LAYER_CONFIGS if c[0] in a.configs.split(",")]
    if a.extra:
        todo = todo + list(json.loads(a.extra).items())
    for name, spec in todo:
        evaluate(rp, runs, ref, name, spec, art, out)


# Mixed-precision study: all-GPTQ W4 base, one matrix type / one block raised to W8.
LAYER_CONFIGS = [("gptq_base", {"w": "gptq"})] + [
    (f"gptq_w8_{lin}", {"w": "gptq", "w8_names": [lin]}) for lin in LIN] + [
    (f"gptq_w8_L{layer:02d}", {"w": "gptq", "w8_layers": [layer]}) for layer in range(34)] + [
    # type-based recipe candidates (single-block gains are noise-level, per-type gains are not)
    ("gptq_w8_qkv+proj_all", {"w": "gptq", "w8_names": ["attn.qkv.weight", "attn.proj.weight"]}),
    ("gptq_w8_proj_all+down_L18-33", {"w": "gptq", "w8_names": ["attn.proj.weight"],
                                      "w8": [[i, "mlp.2.weight"] for i in range(18, 34)]})]


def matrix_error_proxy(rp: Replay, runs, qdir: Path, art):
    """Per (layer, matrix): output error of the GPTQ weight on the actual (all-W4 stream) inputs:
    sum ||(Wq - W) x||^2 and its ratio to sum ||W x||^2. One replay."""
    acc = {}
    orig = {}

    @torch.autocast("cuda", enabled=False)
    def observe(layer, name, x):
        x = x.reshape(-1, x.shape[-1]).float()
        x = x[torch.randperm(x.shape[0], device=x.device)[:1024]]
        if (layer, name) not in orig:
            orig.clear()
            for n in LIN:
                orig[(layer, n)] = rp.f.get_tensor(f"blocks.{layer}.{n}").to(x.device).float()
        w = orig[(layer, name)]
        wq = rp.worker.get_parameter(name).data.float()
        ref = x @ w.T
        err = x @ (wq - w).T
        a = acc.setdefault((layer, name), [0.0, 0.0])
        a[0] += err.pow(2).sum().item()
        a[1] += ref.pow(2).sum().item()

    hooks = make_hooks({"w": "gptq"}, art)
    hooks.observe = observe
    rp.run(runs, hooks, outputs=False)
    rows = [{"layer": l, "linear": n, "err_energy": e, "rel_err": e / r} for (l, n), (e, r) in sorted(acc.items())]
    (qdir / "matrix_error_proxy.json").write_text(json.dumps(rows, indent=1))


def bf16_reference(rp, runs, qdir: Path, key: str, out: Path):
    """bf16 layer-major replay of `runs`, cached on disk (argmax + x0 per step) so that each
    config can run as its own short process (the GPU lock is held per config)."""
    path = qdir / f"ref_{key.replace(',', '+')}.pt"
    if path.exists():
        return torch.load(path)
    ref = rp.run(runs, Hooks())
    ref = [[{"argmax": d["argmax"], "x0": d["x0"].half()} for d in rr] for rr in ref]
    floor = compare(runs, [r.steps for r in runs], ref)  # sequential golden vs layer-major bf16 replay
    print("bf16 floor (sequential golden vs layer-major bf16 replay):", json.dumps(floor), flush=True)
    for o in (qdir / "study.jsonl", qdir / "layers.jsonl"):
        with o.open("a") as f:
            f.write(json.dumps({"config": "bf16_floor", "runs": key, "metrics": floor}) + "\n")
    torch.save(ref, path)
    return ref

if __name__ == "__main__":
    main()
