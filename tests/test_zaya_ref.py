"""ref/zaya_ref.py against transformers `ZayaForCausalLM`, both cut to the first 2 and 3 layers of the real checkpoint
(plus embedding and final norm), on a 30-token prompt, bf16 on the GPU.

    python tests/test_zaya_ref.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ref"))
import zaya_ref as Z  # noqa: E402

PROMPT = [{"role": "user", "content": "Natalia sold clips to 48 of her friends in April, and then she sold half as many "
                                      "clips in May. How many clips did Natalia sell altogether in April and May?"}]


@torch.no_grad()
def compare(n_layers: int, ids: list[int], ck: Z.Ckpt):
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(str(Z.MODEL_DIR), num_hidden_layers=n_layers)
    cfg.layer_types = cfg.layer_types[:n_layers]
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    names = [k for k in ck.where if k.startswith("model.") and not k.startswith("model.layers.")]
    names += [k for k in ck.where if any(k.startswith(f"model.layers.{i}.") for i in range(n_layers))]
    sd = ck.get(names, "cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing, unexpected)
    model.lm_head.weight = model.model.embed_tokens.weight  # tied
    model = model.to("cuda").eval()
    bb = model.model.layers[0].mlp.gate.balancing_biases
    hf = model(input_ids=torch.tensor([ids], device="cuda")).logits[0].float()
    attn_impl = model.config._attn_implementation
    del model
    torch.cuda.empty_cache()

    mine = {}
    Z.run([ids], ["none"], lambda j, v, lg: mine.update({v: lg}), ck=ck, n_layers=n_layers, log=lambda s: None)
    mine = mine["none"]
    d = (mine - hf).abs()
    res = {"layers": n_layers, "attn": attn_impl, "balancing_biases": str(bb.dtype), "max_abs": float(d.max()),
           "mean_abs": float(d.mean()), "logit_absmax": float(hf.abs().max()),
           "argmax_equal": int((mine.argmax(-1) == hf.argmax(-1)).sum()), "positions": len(ids)}
    print(res, flush=True)
    return res


def test_zaya_ref_matches_transformers():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(Z.MODEL_DIR))
    text = tok.apply_chat_template(PROMPT, tokenize=False, add_generation_prompt=True)
    ids = tok.encode(text, add_special_tokens=False)[:30]
    assert len(ids) == 30
    ck = Z.Ckpt()
    for n in (2, 3):
        r = compare(n, ids, ck)
        assert r["argmax_equal"] == 30, r
        assert r["max_abs"] <= 0.05 * r["logit_absmax"], r


if __name__ == "__main__":
    test_zaya_ref_matches_transformers()
    print("ok")
