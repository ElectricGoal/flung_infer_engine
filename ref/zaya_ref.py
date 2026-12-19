"""Plain-torch bf16 reference of ZAYA1.5-8B (transformers `modeling_zaya.py`, same casts), teacher-forced over whole
sequences without a KV cache, streaming one layer (one shard) at a time onto the GPU; plus Orbit fake quantization.

Several weight variants run in the same pass: each layer is read once and every variant carries its own fp32
residual and router state, so KL against bf16 is exact without storing logits.

  python ref/zaya_ref.py texts --out DIR                  16 fixed texts (8 GSM8K + 8 HumanEval) -> DIR/texts.jsonl
  python ref/zaya_ref.py study --texts DIR/texts.jsonl --out DIR [--variants none,A,B,...]
  python ref/zaya_ref.py logits --ids FILE --quant A --out FILE.npy     fp32 logits of every position of one sequence

Variants (quantized linears compute Q(x Pi^T) Q(W Pi^T)^T in fp32, output cast to bf16; everything else is the bf16 path):
  none  bf16
  A     experts gate_up/down and attention q/k/v_current/v_delayed/o: Orbit W4A4 (uniform int4 grid, scale per row / token);
        embedding int8 per row (absmax); lm_head int8 asymmetric RTN, groups of 128, fp16 activations
  B     A with attention bf16          C  A with attention at abits 8   D  A with expert down_proj at abits 8
  E     A with a second rotation on expert down_proj        F  A with lm_head Orbit W4A4    G  A with every linear at abits 8
  R8    A with attention int8 RTN weights (groups of 128, no rotation) and fp16 activations; R8e also bf16 embedding
  more in VARIANTS (H*: parts of attention in bf16, W8*: attention rotated W8A8, A2/A3/C2/G2: other rotation seeds)
abits 8 = int8 absmax activations per token and the 4-bit Lloyd-Max weight codebook per row. Results: eval/zaya/study.md.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import orbit as O  # noqa: E402
from convert import dequant, quantize_rtn  # noqa: E402

MODEL_DIR = Path(os.environ.get("ZAYA_MODEL_DIR", Path(__file__).resolve().parents[1] / "models" / "zaya"))
BF = torch.bfloat16
V_CHUNK = 65536

A_ = dict(attn=4, gate_up=4, down=4, twice=False, head="int8")
VARIANTS = {
    "none": None,
    "A": A_,
    "B": {**A_, "attn": None},
    "C": {**A_, "attn": 8},
    "D": {**A_, "down": 8},
    "E": {**A_, "twice": True},
    "F": {**A_, "head": "orbit4"},
    "G": {**A_, "attn": 8, "gate_up": 8, "down": 8},
    # follow-ups: which attention linears cost the most, and the spread from the rotation seed alone
    "Hq": {**A_, "attn_keep": ("q_proj", "k_proj")},
    "Hv": {**A_, "attn_keep": ("v_proj_current", "v_proj_delayed")},
    "Ho": {**A_, "attn_keep": ("o_proj",)},
    "Hqkv": {**A_, "attn_keep": ("q_proj", "k_proj", "v_proj_current", "v_proj_delayed")},
    "Cg": {**A_, "attn": 8, "gate_up": 8},
    "Hvo": {**A_, "attn_keep": ("v_proj_current", "v_proj_delayed", "o_proj")},
    "W8": {**A_, "attn": 88},  # attention rotated W8A8 (int8 absmax weights per row and activations per token)
    "W8g": {**A_, "attn": 88, "gate_up": 8},
    "W8s2": {**A_, "attn": 88, "seed": 2},
    # attention int8 RTN g128 weights with fp16 activations (no rotation); R8e also with the bf16 embedding
    "R8": {**A_, "attn": "rtn8"},
    "R8e": {**A_, "attn": "rtn8", "embed": False},
    "A2": {**A_, "seed": 2},
    "A3": {**A_, "seed": 3},
    "C2": {**A_, "attn": 8, "seed": 2},
    "G2": {**A_, "attn": 8, "gate_up": 8, "down": 8, "seed": 2},
}
KURT_LAYERS = (0, 20, 39)


# ------------------------------------------------------------------ checkpoint
class Ckpt:
    def __init__(self, d: Path = MODEL_DIR):
        self.d = Path(d)
        self.cfg = json.loads((self.d / "config.json").read_text())
        self.where = {}
        for f in sorted(self.d.glob("model-*.safetensors")):
            with safe_open(str(f), "pt") as h:
                for k in h.keys():
                    self.where[k] = f

    def get(self, names, device) -> dict:
        out = {}
        for n in names:
            with safe_open(str(self.where[n]), "pt", device="cpu") as h:
                out[n] = h.get_tensor(n).to(device)
        return out

    def layer(self, i: int, device) -> dict:
        p = f"model.layers.{i}."
        f = self.where[p + "input_layernorm.weight"]
        with safe_open(str(f), "pt", device="cpu") as h:
            return {k[len(p):]: h.get_tensor(k).to(device) for k in h.keys() if k.startswith(p)}


# ------------------------------------------------------------------ bf16 building blocks (modeling_zaya.py math)
def rms(x_bf16, w, eps):
    xf = x_bf16.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w * xf.to(x_bf16.dtype)


def rope_cs(cfg, T, device):
    rp = cfg["rope_parameters"]["hybrid"]
    dim = int(cfg["head_dim"] * rp["partial_rotary_factor"])
    inv = 1.0 / (rp["rope_theta"] ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    freqs = torch.arange(T, device=device).float()[:, None] * inv.to(device)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(BF), emb.sin().to(BF)


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def resid(W, name, h, res):
    h = (h + W[name + ".hidden_states_bias"]) * W[name + ".hidden_states_scale"]
    return h + (res + W[name + ".residual_bias"]) * W[name + ".residual_scale"]


def attention(W, cfg, x32, ops, cs):
    """One sequence. x32 fp32 residual [T, H] -> attention output bf16 [T, H]."""
    T = x32.shape[0]
    nh, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    g = nh // nkv
    P = "self_attn.qkv_proj."
    h = rms(x32.to(BF), W["input_layernorm.weight"], cfg["rms_norm_eps"])
    q = ops.lin("q_proj", h)
    k = ops.lin("k_proj", h)
    qk = torch.cat([q, k], dim=-1)
    q_res = (q.view(T, nh, hd) + k.view(T, nkv, hd).repeat_interleave(g, dim=1)) * 0.5
    k_res = q_res.view(T, nkv, g, hd).mean(dim=-2)
    c = F.pad(qk.t()[None], (2, 0))  # conv kernel (2-1)+(2-1), causal left pad
    c = F.conv1d(c, W[P + "conv_qk_depthwise.weight"], W[P + "conv_qk_depthwise.bias"], groups=c.shape[1])
    c = F.conv1d(c, W[P + "conv_qk_grouped.weight"], W[P + "conv_qk_grouped.bias"], groups=nh + nkv)[0].t()
    query = c[:, : nh * hd].reshape(T, nh, hd) + q_res
    key = c[:, nh * hd:].reshape(T, nkv, hd) + k_res
    v_cur = ops.lin("v_proj_current", h)
    v_del = ops.lin("v_proj_delayed", h)
    v_del = torch.cat([torch.zeros_like(v_del[:1]), v_del[:-1]])  # v_proj_delayed(0) = 0 (no bias)
    value = torch.cat([v_cur, v_del], dim=-1).view(T, nkv, hd)
    eps = torch.finfo(query.dtype).eps
    query = query * (hd**0.5 / query.norm(p=2, dim=-1, keepdim=True).clamp_min(eps))
    key = key * (hd**0.5 / key.norm(p=2, dim=-1, keepdim=True).clamp_min(eps))
    key = key * W["self_attn.qk_norm.temp"][None, :, None]
    query, key, value = (t.transpose(0, 1)[None] for t in (query, key, value))  # [1, heads, T, hd]
    cos, sin = cs[0][:T], cs[1][:T]
    rd = cos.shape[-1]
    query = torch.cat([query[..., :rd] * cos + rotate_half(query[..., :rd]) * sin, query[..., rd:]], dim=-1)
    key = torch.cat([key[..., :rd] * cos + rotate_half(key[..., :rd]) * sin, key[..., rd:]], dim=-1)
    key, value = key.repeat_interleave(g, dim=1), value.repeat_interleave(g, dim=1)
    o = F.scaled_dot_product_attention(query, key, value, is_causal=True, scale=hd**-0.5)
    return ops.lin("o_proj", o[0].transpose(0, 1).reshape(T, nh * hd))


def router(W, cfg, i, h2, rstate):
    eps = cfg["rms_norm_eps"]
    r = F.linear(h2, W["mlp.gate.down_proj.weight"], W["mlp.gate.down_proj.bias"])
    if i != 0 and rstate is not None:
        r = r + rstate * W["mlp.gate.router_states_scale"]
    z = rms(r, W["mlp.gate.router_mlp.norm.weight"], eps)
    z = F.gelu(F.linear(z, W["mlp.gate.router_mlp.fc1.weight"], W["mlp.gate.router_mlp.fc1.bias"]))
    z = F.gelu(F.linear(z, W["mlp.gate.router_mlp.fc2.weight"], W["mlp.gate.router_mlp.fc2.bias"]))
    probs = torch.softmax(F.linear(z, W["mlp.gate.router_mlp.out_proj.weight"]), dim=-1)
    idx = torch.topk(probs.float() + W["mlp.gate.balancing_biases"], 1, dim=-1).indices[:, 0]
    p = probs.gather(1, idx[:, None])[:, 0]  # top-1 prob, not renormalized
    return idx, p, r


def moe(W, cfg, h2, idx, p, ops):
    out = torch.zeros_like(h2)
    ne = cfg["num_experts"]
    for e in idx.unique().tolist():
        if e == ne:  # skip expert: no compute, zero output
            continue
        t = (idx == e).nonzero()[:, 0]
        gate, up = ops.expert("gate_up_proj", e, h2[t]).chunk(2, dim=-1)
        y = ops.expert("down_proj", e, F.silu(gate) * up) * p[t, None]
        out.index_add_(0, t, y.to(out.dtype))
    return out


def layer_fwd(W, cfg, i, x, rstate, spans, ops, cs):
    """x fp32 [N, H] (all sequences packed), spans [(start, end)] per sequence."""
    att = torch.empty(x.shape, dtype=BF, device=x.device)
    for s, e in spans:
        att[s:e] = attention(W, cfg, x[s:e], ops, cs)
    x = resid(W, "post_attention_residual_scale", att, x)
    h2 = rms(x.to(BF), W["post_attention_layernorm.weight"], cfg["rms_norm_eps"])
    idx, p, rnext = router(W, cfg, i, h2, rstate)
    x = resid(W, "post_mlp_residual_scale", moe(W, cfg, h2, idx, p, ops), x)
    return x, rnext, idx


# ------------------------------------------------------------------ Orbit fake quantization
def rot(x, seeds=(0,)):
    """x Pi^T over the last dim, one RPBH round per seed (block = largest power of two dividing K)."""
    r = x.float()
    for sd in seeds:
        r = O.rotate(r, *O.rpbh(x.shape[-1], sd))
    return r


def orbit_w(Wt, abits, seeds=(0,)):
    """bf16 [.., N, K] -> fp32 Q(W Pi^T): 4-bit per row, uniform midrise grid (abits 4) or Lloyd-Max codebook (abits 8)."""
    if Wt.dim() == 3:  # experts one at a time: keeps the fp32 temporaries to one expert
        return torch.stack([orbit_w(w, abits, seeds) for w in Wt])
    if abits == 88:  # W8A8: int8 absmax weights per row
        return O.quant_rows(rot(Wt, seeds), 8, "absmax")
    return O.quant_rows(rot(Wt, seeds), 4, "uniform" if abits == 4 else "lloyd")


def orbit_x(x, abits, seeds=(0,)):
    """int4 uniform grid per token (abits 4) or int8 absmax per token (abits 8)."""
    r = rot(x, seeds)
    return O.quant_rows(r, 4, "uniform") if abits == 4 else O.quant_rows(r, 8, "absmax")


class Kurt:
    """Pooled excess kurtosis of rotated inputs, per (layer, linear type); z = x' sqrt(K) / |x'| per token."""

    def __init__(self):
        self.acc = {}

    def add(self, key, x, seeds=(0,)):
        K = x.shape[-1]
        r = rot(x, seeds)
        z = r * math.sqrt(K) / r.norm(dim=-1, keepdim=True).clamp(min=1e-30)
        a = self.acc.setdefault(key, [0.0, 0.0, 0, 0])
        a[0] += float(z.pow(2).sum()); a[1] += float(z.pow(4).sum()); a[2] += z.numel()
        a[3] += int((z.abs() > 2.7326).sum())

    def table(self):
        return {f"{k[0]}:{k[1]}": {"kurt": (a[1] / a[2]) / (a[0] / a[2]) ** 2 - 3, "out4": a[3] / a[2]} for k, a in self.acc.items()}


class Ops:
    """The linears of one layer for one variant; quantized weights are cached in `cache` for the layer."""

    ATTN = ("q_proj", "k_proj", "v_proj_current", "v_proj_delayed", "o_proj")

    def __init__(self, W, var, cache, kurt=None, layer=None):
        self.W, self.v, self.cache, self.kurt, self.layer = W, var, cache, kurt, layer

    def _wq(self, key, wt, abits, seeds):
        k = (key, abits, seeds)
        if k not in self.cache:
            self.cache[k] = orbit_w(wt, abits, seeds)
        return self.cache[k]

    def lin(self, name, x):
        w = self.W[("self_attn.o_proj.weight" if name == "o_proj" else f"self_attn.qkv_proj.{name}.weight")]
        if self.kurt is not None and name in ("q_proj", "o_proj"):
            self.kurt.add((self.layer, "attn_in" if name == "q_proj" else "o_proj_in"), x)
        if self.v is None or self.v["attn"] is None or name in self.v.get("attn_keep", ()):
            return F.linear(x, w)
        b, sd = self.v["attn"], (self.v.get("seed", 0),)
        if b == "rtn8":  # int8 asymmetric RTN weights, groups of 128 along K, no rotation; fp16 activations
            k = (name, "rtn8")
            if k not in self.cache:
                self.cache[k] = dequant(*quantize_rtn(w.float(), 8))
            return (x.half().float() @ self.cache[k].t()).to(BF)
        return (orbit_x(x, b, sd) @ self._wq(name, w, b, sd).t()).to(BF)

    def expert(self, kind, e, x):
        w = self.W["mlp.experts." + kind]
        if self.kurt is not None:
            self.kurt.add((self.layer, kind + "_in"), x)
            if kind == "down_proj":
                self.kurt.add((self.layer, "down_proj_in_twice"), x, (0, 1))
        if self.v is None:
            return F.linear(x, w[e])
        b = self.v["gate_up" if kind == "gate_up_proj" else "down"]
        sd = (self.v.get("seed", 0),) + ((1,) if kind == "down_proj" and self.v["twice"] else ())
        return (orbit_x(x, b, sd) @ self._wq(kind, w, b, sd)[e].t()).to(BF)


def embed_rows(E, ids, var):
    rows = E[ids]
    if var is None or not var.get("embed", True):
        return rows
    s = rows.float().abs().amax(-1, keepdim=True).clamp(min=1e-30) / 127  # int8 per row, absmax, round to nearest
    return (rows.float() / s).round() * s


def head_logits(E, hn, var):
    """hn bf16 [T, H] (after the final norm) -> fp32 logits [T, V]. Tied lm_head = embedding matrix."""
    if var is None:
        return F.linear(hn, E).float()
    out = []
    xq = hn.half().float() if var["head"] == "int8" else orbit_x(hn, 4)
    for c in range(0, E.shape[0], V_CHUNK):
        wc = E[c:c + V_CHUNK]
        wq = dequant(*quantize_rtn(wc.float(), 8)) if var["head"] == "int8" else orbit_w(wc, 4)
        out.append(xq @ wq.t())
    return torch.cat(out, dim=-1)


# ------------------------------------------------------------------ the streamed pass
@torch.no_grad()
def run(seqs, variants, on_logits, ck=None, n_layers=None, kurt=None, device="cuda", log=print):
    """seqs: list of token-id lists. on_logits(seq_index, variant, fp32 logits [T, V]) at the end, variants in order.
    Returns routing stats {variant: [flips, total]} against 'none' (if present)."""
    ck = ck or Ckpt()
    cfg = ck.cfg
    L = n_layers or cfg["num_hidden_layers"]
    g = ck.get(["model.embed_tokens.weight", "model.norm.weight", "model.input_hidden_states_scale",
                "model.input_hidden_states_bias"], device)
    E = g["model.embed_tokens.weight"]
    lens = [len(s) for s in seqs]
    spans = [(sum(lens[:j]), sum(lens[:j + 1])) for j in range(len(seqs))]
    ids = torch.tensor([t for s in seqs for t in s], device=device)
    cs = rope_cs(cfg, max(lens), device)
    ib, isc = g["model.input_hidden_states_bias"], g["model.input_hidden_states_scale"]
    x, rs = {}, {}
    for v in variants:
        e = embed_rows(E, ids, VARIANTS[v])
        x[v] = ((e + ib) * isc).float() if e.dtype == BF else (e + ib.float()) * isc.float()
        rs[v] = None
    flips = {v: [0, 0] for v in variants}
    t0 = time.time()
    for i in range(L):
        W = ck.layer(i, device)
        route = {}
        for v in variants:  # quantized weights cached per variant only: sharing them across 10 variants ran out of VRAM
            ops = Ops(W, VARIANTS[v], {}, kurt if (v == "none" and i in KURT_LAYERS) else None, i)
            x[v], rs[v], route[v] = layer_fwd(W, cfg, i, x[v], rs[v], spans, ops, cs)
        if "none" in route:
            for v in variants:
                flips[v][0] += int((route[v] != route["none"]).sum()); flips[v][1] += route[v].numel()
        del W, ops
        torch.cuda.empty_cache()
        log(f"layer {i} done {time.time() - t0:.0f}s peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    for j, (s, e) in enumerate(spans):
        for v in variants:  # one variant's logits alive at a time (T x 262272 fp32 each)
            hn = rms(x[v][s:e].to(BF), g["model.norm.weight"], cfg["rms_norm_eps"])
            if kurt is not None and v == "none":
                kurt.add(("final", "lm_head_in"), hn)
            on_logits(j, v, head_logits(E, hn, VARIANTS[v]))
    return flips


# ------------------------------------------------------------------ fixed texts
def make_texts(out: Path, offset: int = 0, model_dir: Path = MODEL_DIR):
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    he = load_dataset("openai/openai_humaneval", split="test")
    items = [("gsm8k", j, gsm[j]["question"], gsm[j]["answer"]) for j in range(offset, offset + 8)]
    items += [("humaneval", j, he[j]["prompt"], he[j]["canonical_solution"]) for j in range(offset, offset + 8)]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / ("texts.jsonl" if offset == 0 else f"texts_{offset}.jsonl"), "w") as f:
        for src, j, q, a in items:
            prompt = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
            p_ids = tok.encode(prompt, add_special_tokens=False)
            a_ids = tok.encode(a, add_special_tokens=False)
            f.write(json.dumps({"src": src, "idx": j, "ids": p_ids + a_ids, "answer_start": len(p_ids)}) + "\n")
            print(src, j, len(p_ids), len(a_ids))


# ------------------------------------------------------------------ the study pass
def study(texts: Path, out: Path, variants):
    rows = [json.loads(l) for l in open(texts)]
    seqs = [r["ids"] for r in rows]
    out.mkdir(parents=True, exist_ok=True)
    kurt = Kurt()
    acc = {v: {"agree": 0, "kl": 0.0, "n": 0, "by_src": {}} for v in variants if v != "none"}
    ref = {"argmax": [], "top1": [], "lse": [], "last8": []}

    cur = {}

    def on_logits(j, v, lg):
        r = rows[j]
        T = len(r["ids"])
        sel = slice(r["answer_start"] - 1, T - 1)  # positions that predict an answer token
        if v == "none":
            ref["argmax"].append(lg.argmax(-1).cpu().numpy().astype(np.int32))
            ref["top1"].append(lg.amax(-1).cpu().numpy())
            ref["lse"].append(torch.logsumexp(lg, -1).cpu().numpy())
            ref["last8"].append(lg[-8:].cpu().numpy())
            cur["lp0"] = torch.log_softmax(lg[sel], -1)
            return
        lp0, lq = cur["lp0"], torch.log_softmax(lg[sel], -1)
        kl = (lp0.exp() * (lp0 - lq)).sum(-1)
        ag = lq.argmax(-1) == lp0.argmax(-1)
        a, b = acc[v], acc[v]["by_src"].setdefault(r["src"], {"agree": 0, "kl": 0.0, "n": 0})
        for d in (a, b):
            d["agree"] += int(ag.sum()); d["kl"] += float(kl.sum()); d["n"] += ag.numel()
        if v == variants[-1]:
            print(f"text {j} T={T}", {u: f"{acc[u]['agree'] / max(acc[u]['n'], 1):.4f}" for u in acc}, flush=True)

    flips = run(seqs, variants, on_logits, kurt=kurt, log=lambda s: print(s, flush=True))
    pre = "" if texts.stem == "texts" else texts.stem + "_"
    np.savez(out / f"{pre}ref_bf16.npz", **{k: np.concatenate(ref[k]) for k in ("argmax", "top1", "lse")},
             lens=np.array([len(s) for s in seqs]))
    np.save(out / f"{pre}ref_bf16_last8.npy", np.stack(ref["last8"]))  # [16, 8, V] fp32 (bf16 logits cast)
    res = {"variants": {}, "routing_flips": {}, "kurtosis": kurt.table()}
    for v, a in acc.items():
        res["variants"][v] = {"agree": a["agree"] / a["n"], "kl": a["kl"] / a["n"], "n": a["n"],
                              "by_src": {s: {"agree": d["agree"] / d["n"], "kl": d["kl"] / d["n"]} for s, d in a["by_src"].items()}}
    for v, (f_, n) in flips.items():
        res["routing_flips"][v] = {"flips": f_, "total": n, "rate": f_ / max(n, 1)}
    (out / f"study_{texts.stem}_{'_'.join(variants)}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("texts"); a.add_argument("--out", type=Path, required=True)
    a.add_argument("--offset", type=int, default=0, help="first problem of each dataset (0: the fixed set)")
    a = sub.add_parser("study"); a.add_argument("--texts", type=Path, required=True); a.add_argument("--out", type=Path, required=True)
    a.add_argument("--variants", default="none,A,B,C,D,E,F,G")
    a = sub.add_parser("logits"); a.add_argument("--ids", type=Path, required=True); a.add_argument("--quant", default="A")
    a.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "texts":
        make_texts(args.out, args.offset)
    elif args.cmd == "study":
        v = args.variants.split(",")
        assert v[0] == "none", "the bf16 path must be first"
        study(args.texts, args.out, v)
    else:
        ids = [int(t) for t in args.ids.read_text().split()]
        q = "none" if args.quant in ("none", "bf16") else args.quant
        assert q in VARIANTS, q
        res = {}
        run([ids], [q], lambda j, v, lg: res.update({v: lg}), log=lambda s: None)
        np.save(args.out, res[q].cpu().numpy())
        print(f"wrote {args.out} {tuple(res[q].shape)}")


if __name__ == "__main__":
    main()
