"""Accuracy + speed eval of the `build/flung_engine` (one process per batch, GPU lock per batch).

  python eval/engine_eval.py --task gsm8k --steps 32 --seeds 1973,1974,1975
  python eval/engine_eval.py --task humaneval --he-all --steps 64
  python eval/engine_eval.py --summarize            # table over eval/results/engine_*.jsonl

The engine takes one prompt (token ids) per stdin line and prints one JSON line per prompt; steps and
seed are fixed per process. Prompts are rendered with the official `render()` (Qwen3 template, empty
think block removed). `--step-dump` goes to a FIFO we parse on the fly (x arrays discarded) to get the
per-step argmax of every block: that gives the early-stop flicker analysis (resets caused only by
positions after <|im_end|> vs inside the reply) and the nfe a stop rule restricted to the reply would use.
Each batch holds /tmp/flung-gpu.lock for at most --lock-budget seconds; finished items are skipped on rerun.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from tasks import BARS, TASKS, load_humaneval

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
D = 3584
END_ID = 151645  # <|im_end|>
LOCK = "/tmp/flung-gpu.lock"


def make_render():
    sys.path.insert(0, str(ROOT / "ref"))
    from stream_model import import_official, load_tokenizer

    _, gf, _ = import_official()
    tok = load_tokenizer()
    return tok, lambda messages: gf.FlungSamplingMixin.render(tok, messages).tolist()


class StepDumpReader(threading.Thread):
    """Reads the engine's per-prompt step dump from a FIFO: [block, step, n] int32, x_in f32[n*D],
    argmax i32[n], x0 f32[n*D] per denoise step. Keeps argmax only; one list per prompt, in order."""

    def __init__(self, path: str):
        super().__init__(daemon=True)
        self.path, self.prompts, self.stop = path, [], False
        self.cv = threading.Condition()

    def run(self):
        skip = bytearray(4 * D * 128)
        while not self.stop:
            steps = []
            with open(self.path, "rb") as f:  # blocks until the engine opens it for the next prompt
                while True:
                    hdr = f.read(12)
                    if len(hdr) < 12:
                        break
                    block, step, n = np.frombuffer(hdr, dtype=np.int32)
                    f.readinto(memoryview(skip)[: 4 * D * n])
                    ids = np.frombuffer(f.read(4 * n), dtype=np.int32).copy()
                    f.readinto(memoryview(skip)[: 4 * D * n])
                    steps.append((int(block), int(step), ids))
            with self.cv:
                self.prompts.append(steps)
                self.cv.notify_all()

    def take(self, k: int, timeout: float = 600):
        with self.cv:
            self.cv.wait_for(lambda: len(self.prompts) > k, timeout)
            return self.prompts[k]


def flicker_analysis(steps, reply_end: int | None, stable_stop: int):
    """Per block: nfe, resets of the stop counter split into inside-reply vs tail-only (all changed
    positions at/after <|im_end|>), and the nfe of the same stop rule restricted to the reply part.
    reply_end = position of <|im_end|> inside its block (None if the block has none)."""
    blocks = {}
    for b, s, ids in steps:
        blocks.setdefault(b, []).append(ids)
    out = []
    for b in sorted(blocks):
        seq = blocks[b]
        cut = reply_end if (reply_end is not None and b == max(blocks)) else None
        inside = tail = 0
        for p, q in zip(seq, seq[1:]):
            diff = np.nonzero(p != q)[0]
            if len(diff):
                if cut is not None and diff.min() >= cut:
                    tail += 1
                else:
                    inside += 1
        nfe_masked = len(seq)
        unchanged = 0
        view = [x[:cut] if cut is not None else x for x in seq]
        for i in range(1, len(view)):
            unchanged = unchanged + 1 if np.array_equal(view[i], view[i - 1]) else 0
            if stable_stop and unchanged >= stable_stop:
                nfe_masked = i + 1
                break
        out.append({"block": b, "nfe": len(seq), "resets_inside": inside, "resets_tail_only": tail,
                    "nfe_reply_only_rule": nfe_masked, "has_end": cut is not None})
    return out


def run_batch(args, items, seed, render, tok, out_f, done):
    todo = [it for it in items if f"{it['id']}@{seed}" not in done]
    if not todo:
        return 0
    fifo = tempfile.mktemp(prefix="flung_steps_")
    os.mkfifo(fifo)
    lock = open(LOCK, "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    t_lock = time.time()
    p = None
    try:
        reader = StepDumpReader(fifo)
        reader.start()
        cmd = [args.bin, args.engine, "--steps", str(args.steps), "--stable-stop",
               str(args.stable_stop), "--seed", str(seed), "--max-new", str(args.max_new), "--ctx", str(args.ctx),
               "--end-id", str(END_ID), "--step-dump", fifo] + args.engine_args.split()
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             bufsize=1)
        n = 0
        for k, it in enumerate(todo):
            if time.time() - t_lock > args.lock_budget:
                break
            ids = render(it["messages"])
            t0 = time.time()
            p.stdin.write(" ".join(map(str, ids)) + "\n")
            p.stdin.flush()
            line = p.stdout.readline()
            if not line:
                raise RuntimeError(f"engine died: {p.stderr.read()[-2000:]}")
            r = json.loads(line)
            out_ids = r.pop("ids")
            reply = out_ids[: out_ids.index(END_ID)] if END_ID in out_ids else out_ids
            text = tok.decode(reply, skip_special_tokens=True).strip()
            end_pos = out_ids.index(END_ID) % 128 if END_ID in out_ids else None
            blocks = flicker_analysis(reader.take(k), end_pos, args.stable_stop)
            ok = TASKS[args.task][1](it, text)
            row = {"id": f"{it['id']}@{seed}", "task": args.task, "seed": seed, "steps": args.steps,
                   "engine": os.path.realpath(args.engine), "engine_args": args.engine_args, "he_prompt": args.he_prompt, "time": time.time(),
                   "bin": args.bin, "bin_sha256": args.bin_sha256,
                   "correct": bool(ok), "text": text, "reply_tokens": len(reply), "hit_max_new": END_ID not in out_ids,
                   "wall_s": time.time() - t0, **r, "per_block": blocks}
            out_f.write(json.dumps(row) + "\n")
            out_f.flush()
            n += 1
            print(f"{row['id']} s{args.steps}: {'OK ' if ok else 'BAD'} blocks={r['blocks']} nfe/blk={r['nfe_per_block']:.1f} "
                  f"{len(reply)} tok {r['tok_s']:.1f} tok/s", flush=True)
        p.stdin.close()
        p.wait(timeout=120)
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
        if p is not None and p.poll() is None:
            p.kill()
        reader.stop = True
        try:  # unblock the reader waiting in open() so its thread exits
            os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
        except OSError:
            pass
        os.unlink(fifo)
    return n


def summarize(paths):
    rows = [json.loads(l) for p in paths for l in Path(p).read_text().splitlines() if l.strip()]
    table = []
    for (task, steps) in sorted({(r["task"], r["steps"]) for r in rows}):
        sub = [r for r in rows if r["task"] == task and r["steps"] == steps]
        seeds = sorted({r["seed"] for r in sub})
        acc = {s: 100 * statistics.mean(r["correct"] for r in sub if r["seed"] == s) for s in seeds}
        nitems = {s: sum(r["seed"] == s for r in sub) for s in seeds}
        blocks = [b for r in sub for b in r["per_block"]]
        nfe = [b["nfe"] for b in blocks]
        den_fwd = sum(r["nfe_per_block"] * r["blocks"] for r in sub)
        clean_fwd = sum(r["blocks"] - 1 for r in sub)  # commit passes (the last block is never committed)
        toks = sum(r["reply_tokens"] for r in sub)
        tail_blocks = [b for b in blocks if b["has_end"]]
        table.append({
            "task": task, "steps": steps, "n_items_per_seed": nitems, "acc_per_seed": acc,
            "acc_mean": statistics.mean(acc.values()), "acc_spread": max(acc.values()) - min(acc.values()),
            "bar": BARS.get((task, steps)), "nfe_block_mean": statistics.mean(nfe), "nfe_block_median": statistics.median(nfe),
            "tok_per_denoise_fwd": toks / den_fwd, "tok_per_fwd_incl_clean": toks / (den_fwd + clean_fwd),
            "tok_s_mean": statistics.mean(r["tok_s"] for r in sub), "peak_vram_mb": max(r["peak_vram_mb"] for r in sub),
            "reply_len_mean": statistics.mean(r["reply_tokens"] for r in sub),
            "hit_max_new": sum(r["hit_max_new"] for r in sub),
            "end_blocks": len(tail_blocks),
            "end_blocks_with_tail_only_resets": sum(b["resets_tail_only"] > 0 for b in tail_blocks),
            "end_block_nfe_mean": statistics.mean(b["nfe"] for b in tail_blocks) if tail_blocks else None,
            "end_block_nfe_reply_only_rule_mean": statistics.mean(b["nfe_reply_only_rule"] for b in tail_blocks) if tail_blocks else None,
            "nonend_block_nfe_mean": statistics.mean(b["nfe"] for b in blocks if not b["has_end"]) if len(tail_blocks) < len(blocks) else None,
        })
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASKS))
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--stable-stop", type=int, default=4)
    ap.add_argument("--seeds", default="1973,1974,1975")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--he-all", action="store_true", help="all 164 HumanEval problems (default: 41-problem subset)")
    ap.add_argument("--he-prompt", default="ours", choices=["ours", "raw", "evalplus"], help="HumanEval prompt variant")
    ap.add_argument("--engine", required=True, help="engine file; pass the real file, not a symlink that may move")
    ap.add_argument("--bin", required=True, help="frozen engine binary (eval/bin/flung_engine.<sha>)")
    ap.add_argument("--only", default=None, help="comma list of item ids (self-checks)")
    ap.add_argument("--engine-args", default="", help="extra flags, e.g. '--acc16 --kv-fp8'")
    ap.add_argument("--tag", default="w4rtn")
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--lock-budget", type=float, default=240, help="seconds of GPU lock per batch")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    res_dir = HERE / "results"
    res_dir.mkdir(exist_ok=True)
    if a.summarize:
        for path in sorted(res_dir.glob("engine_*.jsonl")):
            for row in summarize([path]):
                print(json.dumps({"file": path.name, **row}))
        return
    load, _ = TASKS[a.task]
    items = load_humaneval(n=164, stride=1, style=a.he_prompt) if (a.task == "humaneval" and a.he_all) else load()
    items = items[: a.limit] if a.limit else items
    if a.only:
        items = [it for it in items if it["id"] in a.only.split(",")]
    import hashlib

    a.bin_sha256 = hashlib.sha256(Path(a.bin).read_bytes()).hexdigest()
    tok, render = make_render()
    path = res_dir / f"engine_{a.tag}_{a.task}_s{a.steps}.jsonl"
    done = {json.loads(l)["id"] for l in path.read_text().splitlines()} if path.exists() else set()
    with path.open("a") as f:
        for seed in map(int, a.seeds.split(",")):
            while run_batch(a, items, seed, render, tok, f, done):
                done = {json.loads(l)["id"] for l in path.read_text().splitlines()}
                time.sleep(10)  # flock is not fair: give other GPU jobs a chance at the lock
    for row in summarize([path]):
        print(json.dumps(row))


if __name__ == "__main__":
    main()
