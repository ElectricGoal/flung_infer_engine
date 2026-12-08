"""Eval harness: GSM8K-200 and a HumanEval subset, 3 seeds, for one backend.

  # streamed bf16 reference (slow: spot checks only)
  python eval/run_eval.py --backend ref --task gsm8k --limit 5 --steps 32 --seeds 1973
  # the engine (JSONL over stdin/stdout, contract in eval/README.md)
  python eval/run_eval.py --backend cmd --cmd "engine/build/flung --model ... --jsonl" --task gsm8k

Writes eval/results/<tag>.jsonl (one line per sample) and prints / appends a summary row to
eval/results/summary.jsonl: accuracy per seed and mean, nfe/block, tok/s, peak VRAM.
"""

from __future__ import annotations

import argparse
import json
import shlex
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

from tasks import BARS, TASKS

HERE = Path(__file__).resolve().parent


class RefBackend:
    """In-process streamed bf16 reference (optionally under a quant spec from ref/configs.py)."""

    def __init__(self, quant: str | None):
        sys.path.insert(0, str(HERE.parent / "ref"))
        import torch
        from stream_model import load_streamed, load_tokenizer

        self.torch = torch
        self.model, self.st, _ = load_streamed()
        self.tok = load_tokenizer()
        if quant:
            from configs import Artifacts, make_hooks
            from e2e import apply_hooks

            apply_hooks(self.model, self.st, make_hooks(json.loads(quant), Artifacts(HERE.parent / "golden/quant")))

    def generate(self, req: dict) -> dict:
        t0 = time.perf_counter()
        out = self.model.generate_chat(req["messages"], self.tok, steps=req["steps"], stable_stop=req["stable_stop"],
                                       seed=req["seed"], max_new_tokens=req["max_new_tokens"])
        return {"text": out["text"], "n_tokens": out["n_tokens"], "nfe_per_block": out["nfe_per_block"],
                "seconds": time.perf_counter() - t0}

    def peak_vram_gib(self) -> float:
        return self.torch.cuda.max_memory_allocated() / 2**30

    def close(self):
        pass


class CmdBackend:
    """Long-running engine process speaking JSONL: one request per stdin line, one response per stdout line."""

    def __init__(self, cmd: str):
        self.p = subprocess.Popen(shlex.split(cmd), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.peak_mib, self._stop = 0, False
        threading.Thread(target=self._poll_vram, daemon=True).start()

    def _poll_vram(self):
        while not self._stop and self.p.poll() is None:
            try:
                q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=5).stdout
                for line in q.splitlines():
                    pid, mib = (x.strip() for x in line.split(","))
                    if int(pid) == self.p.pid:
                        self.peak_mib = max(self.peak_mib, int(mib))
            except (subprocess.SubprocessError, ValueError, OSError):
                pass
            time.sleep(0.5)

    def generate(self, req: dict) -> dict:
        t0 = time.perf_counter()
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"engine exited (code {self.p.poll()})")
        resp = json.loads(line)
        if resp.get("id") != req["id"]:
            raise RuntimeError(f"engine answered id {resp.get('id')} for request {req['id']}")
        resp.setdefault("seconds", time.perf_counter() - t0)
        return resp

    def peak_vram_gib(self) -> float:
        return self.peak_mib / 1024

    def close(self):
        self._stop = True
        self.p.stdin.close()
        self.p.wait(timeout=60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["ref", "cmd"], required=True)
    ap.add_argument("--cmd", help="engine command line (backend cmd)")
    ap.add_argument("--quant", help="ref backend: quant spec JSON, e.g. '{\"w\": \"gptq\"}'")
    ap.add_argument("--task", choices=list(TASKS), required=True)
    ap.add_argument("--limit", type=int, default=None, help="first N items (default: 200 gsm8k / 41 humaneval)")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--stable-stop", type=int, default=4)
    ap.add_argument("--seeds", default="1973,1974,1975")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()

    load, score = TASKS[a.task]
    items = load() if a.limit is None else load()[: a.limit]
    seeds = [int(s) for s in a.seeds.split(",")]
    tag = a.tag or f"{a.backend}_{a.task}_s{a.steps}_{int(time.time())}"
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    backend = RefBackend(a.quant) if a.backend == "ref" else CmdBackend(a.cmd)
    per_seed, nfes, toks, secs = {}, [], 0, 0.0
    try:
        with (out_dir / f"{tag}.jsonl").open("a") as f:
            for seed in seeds:
                correct = 0
                for it in items:
                    req = {"id": f"{it['id']}@{seed}", "messages": it["messages"], "steps": a.steps,
                           "stable_stop": a.stable_stop, "seed": seed, "max_new_tokens": a.max_new_tokens,
                           "temperature": 0.3, "top_p": 0.9}
                    r = backend.generate(req)
                    ok = score(it, r["text"])
                    correct += ok
                    nfes.append(r["nfe_per_block"])
                    toks += r["n_tokens"]
                    secs += r["seconds"]
                    f.write(json.dumps({"id": req["id"], "seed": seed, "correct": ok, **r}) + "\n")
                    f.flush()
                    print(f"{req['id']}: {'OK ' if ok else 'BAD'} nfe/blk={r['nfe_per_block']:.1f} "
                          f"{r['n_tokens']} tok {r['seconds']:.1f}s", flush=True)
                per_seed[seed] = 100.0 * correct / len(items)
    finally:
        peak = backend.peak_vram_gib()
        backend.close()
    accs = list(per_seed.values())
    summary = {"tag": tag, "backend": a.backend, "quant": a.quant, "task": a.task, "n_items": len(items),
               "steps": a.steps, "stable_stop": a.stable_stop, "acc_per_seed": per_seed,
               "acc_mean": statistics.mean(accs), "acc_sd": statistics.stdev(accs) if len(accs) > 1 else 0.0,
               "bar": BARS.get((a.task, a.steps)), "nfe_per_block": statistics.mean(nfes), "tok_per_s": toks / secs,
               "peak_vram_gib": peak}
    with (out_dir / "summary.jsonl").open("a") as f:
        f.write(json.dumps(summary) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
