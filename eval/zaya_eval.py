"""Exams for the ZAYA engine (build/zaya_engine): GSM8K first 200, HumanEval 164; prompts and scoring of eval/tasks.py.

  python eval/zaya_eval.py --task gsm8k --out eval/results/zaya_gsm8k_spec.jsonl [--ar] [--think off|on|hybrid] [--limit-s 2400]
  python eval/zaya_eval.py --summarize eval/results/zaya_*.jsonl

One engine process per call, prompts fed in order; finished ids (already in --out) are skipped, so a run that hits its time
limit resumes where it stopped. Greedy decoding unless --temperature (with --top-p, --seed; the engine seeds its RNG
again for every prompt, so a resumed run samples the same as an unbroken one). Prompts: the model's chat template via its tokenizer (transformers),
thinking off by default (`<think></think>` prefilled).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from tasks import TASKS

ROOT = Path(__file__).resolve().parent.parent


def summarize(paths):
    for p in paths:
        rows = [json.loads(l) for l in open(p)]
        if not rows:
            continue
        n = len(rows)
        acc = 100 * sum(r["ok"] for r in rows) / n
        tok = sum(r["n_tokens"] - 1 for r in rows)
        dec = sum(r["decode_ms"] for r in rows) / 1e3
        fwd = sum(r["forwards"] for r in rows)
        print(f"{os.path.basename(p)}: n {n} acc {acc:.1f} | decode tok/s {tok / dec:.1f} (tokens after the first / decode time) | "
              f"tokens/forward {tok / max(fwd, 1):.3f} | ms/forward {1e3 * dec / max(fwd, 1):.2f} | "
              f"mean reply {tok / n:.0f} tok | peak VRAM {max(r['peak_vram_mb'] for r in rows):.0f} MB | "
              f"hit max-new {sum(r['truncated'] for r in rows)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["gsm8k", "humaneval"])
    ap.add_argument("--out")
    ap.add_argument("--model", default=str(ROOT / "models" / "zaya"))
    ap.add_argument("--engine", default=str(ROOT / "out" / "zaya8b_orbit.eng"))
    ap.add_argument("--bin", default=str(ROOT / "build" / "zaya_engine"))
    ap.add_argument("--ar", action="store_true")
    ap.add_argument("--think", default="off", choices=["off", "on", "hybrid"])
    ap.add_argument("--max-new", type=int, default=1536)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0)
    ap.add_argument("--top-p", type=float, default=1)
    ap.add_argument("--seed", type=int, default=1973)
    ap.add_argument("--n", type=int, default=0, help="first n items only")
    ap.add_argument("--redo-capped", help="only the items that hit max-new in this earlier results file")
    ap.add_argument("--limit-s", type=float, default=0, help="stop feeding new prompts after this many seconds")
    ap.add_argument("--dump-ids", help="write the prompts' token ids (one line each) to this file and exit")
    ap.add_argument("--summarize", nargs="*")
    args = ap.parse_args()
    if args.summarize is not None:
        return summarize(args.summarize)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    load, score = TASKS[args.task]
    items = load(200) if args.task == "gsm8k" else load(164, 1)
    if args.n:
        items = items[: args.n]
    if args.redo_capped:
        capped = {r["id"] for r in map(json.loads, open(args.redo_capped)) if r["truncated"]}
        items = [it for it in items if it["id"] in capped]
    think = {"off": False, "on": True, "hybrid": "hybrid"}[args.think]

    def encode(it):
        ids = tok.apply_chat_template(it["messages"], add_generation_prompt=True, enable_thinking=think, tokenize=True)
        return list(ids["input_ids"] if hasattr(ids, "keys") else ids)

    if args.dump_ids:
        with open(args.dump_ids, "w") as f:
            for it in items:
                f.write(" ".join(map(str, encode(it))) + "\n")
        return
    done = set()
    if os.path.exists(args.out):
        done = {json.loads(l)["id"] for l in open(args.out)}
    todo = [it for it in items if it["id"] not in done]
    if not todo:
        print("nothing to do")
        return summarize([args.out])
    cmd = [args.bin, args.engine, "--max-new", str(args.max_new), "--ctx", str(args.ctx), "--temperature", str(args.temperature),
           "--top-p", str(args.top_p), "--seed", str(args.seed)] + (["--ar"] if args.ar else [])
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    t0 = time.time()
    with open(args.out, "a") as f:
        for it in todo:
            if args.limit_s and time.time() - t0 > args.limit_s:
                break
            ids = encode(it)
            p.stdin.write(" ".join(map(str, ids)) + "\n")
            p.stdin.flush()
            line = p.stdout.readline()
            if not line:
                raise RuntimeError("engine exited")
            r = json.loads(line)
            out = r.pop("ids")
            text = tok.decode(out, skip_special_tokens=True)
            reply = text.split("</think>")[-1]
            ok = bool(score(it, reply))
            f.write(json.dumps({"id": it["id"], "ok": ok, "truncated": len(out) >= args.max_new, **r, "reply": text}) + "\n")
            f.flush()
            print(f"{it['id']} ok={ok} {r['n_tokens']} tok {r['tok_s']:.1f} tok/s {r['tokens_per_forward']:.2f} tok/fwd", flush=True)
    p.stdin.close()
    p.wait()
    summarize([args.out])


if __name__ == "__main__":
    sys.exit(main())
