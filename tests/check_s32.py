#!/usr/bin/env python3
"""steps=32 table check: sched.s32 vs generation_flung arithmetic, mod.s32 rows vs reference modules."""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import convert as cv
from check_convert import Engine, import_reference

model_dir, eng_path = sys.argv[1], sys.argv[2]
modeling, gen = import_reference(model_dir)
eng = Engine(eng_path)
st = cv.SafeTensors(os.path.join(model_dir, "model.safetensors"))
sch = eng.get("sched.s32")
ts = gen.time_grid(32, torch.device("cpu"))
g = torch.Generator().manual_seed(0)
for i in (0, 1, 15, 31):
    _, s = gen.sde_backtrack(torch.zeros(1), ts[i], ts[i + 1], g)
    a = min(1.0, max(0.0, 1.0 - gen.SDE_GAMMA * max(0.0, float(ts[i]) - float(ts[i + 1]))))
    print(f"i={i:2d} engine t={sch[i,0]:.6f} s={sch[i,1]:.6f} t_next={sch[i,2]:.6f} a={sch[i,3]:.6f} | ref s={float(s):.6f} t_next={float(ts[i+1]):.6f} a={a:.6f}")
    assert float(torch.tensor(float(sch[i, 1])).float()) == float(s) and sch[i, 2] == float(ts[i + 1]) and sch[i, 3] == a
te, rte = modeling.TimeEmbedding(3584, 256), modeling.TimeEmbedding(3584, 256)
for m, pre in ((te, "time_embed"), (rte, "ref_time_embed")):
    m.load_state_dict({k: st.get(f"{pre}.{k}") for k in m.state_dict()})
c = te(sch[:, 1].float()) + rte(sch[:, 2].float())
mod = modeling.Modulation(3584)
mod.lin.weight.data = st.get("blocks.5.mod1.lin.weight")
with torch.no_grad():
    ref = torch.cat(mod(c), -1).squeeze(1)
got = eng.get("mod.s32")[:, 5, :3].reshape(32, -1).float()
assert torch.equal(got, ref.half().float())
other = eng.get("mod.s64")[:32, 5, :3].reshape(32, -1).float()
print("mod.s32 rows == reference(time_embed(s32) + ref_time_embed(t_next32)) exactly; differs from s64 rows by",
      float((other - got).abs().max()))
