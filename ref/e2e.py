"""End-to-end sampler runs of the streamed reference under a quant config, vs the bf16 golden runs:
nfe/block, reply match and per-step argmax agreement until the first divergence.

  python ref/e2e.py --golden golden --runs gsm8k0_s32,humaneval0_s32,chat0_s32 \
      --config '{"w4_gptq_a8_no_down": {"w": "gptq", "a8": "no_down"}}'
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from configs import Artifacts, make_hooks
from golden import Recorder
from prompts import GOLDEN_PROMPTS
from stream_model import LINEAR_OF, load_streamed, load_tokenizer


def apply_hooks(model, st, hooks):
    """Install a replay `Hooks` on the streamed model; returns an undo function."""
    st.weight_fn, st.kv_fn = hooks.weight, hooks.kv
    handles = []
    if hooks.act is not None:
        for name, mod in LINEAR_OF.items():
            fn = (lambda n: lambda m, args: (hooks.act(st.layer, n, args[0]),))(name)
            handles.append(st.worker.get_submodule(mod).register_forward_pre_hook(fn))
    head = model.output_head.proj.weight
    saved = None
    if hooks.head is not None:
        saved = head.data.cpu()
        head.data.copy_(hooks.head(head.data).to(head.dtype))

    def undo():
        st.weight_fn = st.kv_fn = None
        for h in handles:
            h.remove()
        if saved is not None:
            head.data.copy_(saved)

    return undo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default="golden")
    ap.add_argument("--runs", default="gsm8k0_s32,humaneval0_s32,chat0_s32")
    ap.add_argument("--config", required=True, help='JSON {"name": spec, ...}')
    a = ap.parse_args()
    g = Path(a.golden)
    model, st, (mf, gf, cf) = load_streamed()
    tok = load_tokenizer()
    art = Artifacts(g / "quant")
    out_path = g / "quant" / "e2e.jsonl"
    for cname, spec in json.loads(a.config).items():
        undo = apply_hooks(model, st, make_hooks(spec, art))
        try:
            for run in a.runs.split(","):
                gm = json.loads((g / run / "manifest.json").read_text())
                pname, steps = run.rsplit("_s", 1)
                with Recorder(model, st, gf, record_tensors=False) as rec:
                    t0 = time.perf_counter()
                    out = model.generate_chat(GOLDEN_PROMPTS[pname], tok, **gm["settings"])
                    wall = time.perf_counter() - t0
                ref_ids, ids = gm["reply_ids"], out["reply_ids"]
                prefix = next((i for i, (x, y) in enumerate(zip(ref_ids, ids)) if x != y), min(len(ref_ids), len(ids)))
                row = {"config": cname, "run": run, "reply_match": ids == ref_ids, "common_prefix": prefix,
                       "len_ref": len(ref_ids), "len": len(ids), "nfe_per_block": out["nfe_per_block"],
                       "nfe_per_block_ref": gm["nfe_per_block"], "blocks": len(rec.blocks), "text": out["text"],
                       "wall_s": wall}
                with out_path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"{cname} {run}: match={row['reply_match']} prefix={prefix}/{len(ref_ids)} "
                      f"nfe/blk={out['nfe_per_block']:.2f} (ref {gm['nfe_per_block']:.2f}) {wall:.0f}s", flush=True)
        finally:
            undo()


if __name__ == "__main__":
    main()
