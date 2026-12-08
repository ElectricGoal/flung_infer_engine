"""Equivalence test on a tiny random FLUNG: official in-memory model vs streamed model (must be
bit-identical through the whole sampler) and layer-major replay vs the recorded steps.

  python ref/test_stream.py      (needs CUDA; copies the official .py files from FLUNG_MODEL_DIR)
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stream_model as sm  # noqa: E402

TINY = {"d_model": 128, "depth": 3, "n_heads": 2, "vocab_size": 512, "embed_rep_dim": 128}


def make_tiny(d: Path):
    for f in ("modeling_flung.py", "generation_flung.py", "configuration_flung.py", "generation_config.json"):
        shutil.copy(sm.DEFAULT_MODEL_DIR / f, d / f)
    cfg = json.loads((sm.DEFAULT_MODEL_DIR / "config.json").read_text())
    cfg.update(TINY)
    (d / "config.json").write_text(json.dumps(cfg))
    mf, gf, cf = sm.import_official(d)
    torch.manual_seed(0)
    model = mf.FlungModel(cf.FlungConfig.from_pretrained(str(d)))
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.normal_(0, 0.05 if p.ndim > 1 else 0.5)
    sd = {k: v.to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(d / "model.safetensors"))
    return mf, gf, cf


def check_replay(model, st, gf, d: Path, prompt, kw):
    """Record a sampler run, replay it layer-major, compare per-step argmax / x0."""
    from golden import Recorder, save_run
    from replay import Hooks, Replay, compare, load_run

    with Recorder(model, st, gf) as rec:
        out = model.generate(prompt, end_id=10**9, **kw)
    out.update(text="", max_new_tokens=kw["max_new_tokens"])
    run_dir = d / "run"
    save_run(rec, out, prompt.tolist(), [], kw["steps"], run_dir, 0.0)
    runs = [load_run(run_dir)]
    rp = Replay(model, model._official_mf, gf, d / "model.safetensors")
    res = rp.run(runs, Hooks())
    agree = sum((s["argmax"] == r["argmax"]).float().mean().item() for s, r in zip(runs[0].steps, res[0])) / len(res[0])
    m = compare(runs, res, rp.run(runs, Hooks()))
    assert agree > 0.98, f"replay argmax agreement with the sequential run too low: {agree}"
    assert m["all"]["argmax_agree"] == 1.0, "replay is not deterministic"
    print(f"replay vs sequential argmax agreement {agree:.4f} over {len(res[0])} steps")


def main():
    d = Path(tempfile.mkdtemp(prefix="tiny_flung_"))
    try:
        mf, gf, cf = make_tiny(d)
        full = mf.FlungModel.from_pretrained(str(d), dtype=torch.bfloat16).cuda().eval()
        streamed, st, _ = sm.load_streamed(d, resident_blocks=1)
        prompt = torch.randint(0, 500, (150,))
        kw = dict(steps=8, stable_stop=0, max_new_tokens=300, seed=7)
        a = full.generate(prompt, end_id=10**9, **kw)
        b = streamed.generate(prompt, end_id=10**9, **kw)
        assert a["ids"] == b["ids"], "streamed sampler output differs from the official model"
        assert st.mod_misses > 0
        print(f"streamed == official: {len(a['ids'])} ids, nfe/block {a['nfe_per_block']}, mod misses {st.mod_misses}")
        check_replay(streamed, st, gf, d, prompt, kw)
    finally:
        shutil.rmtree(d)


if __name__ == "__main__":
    main()
