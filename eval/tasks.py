"""GSM8K-200 and HumanEval-subset: prompts, answer extraction, scoring, sandboxed execution."""

from __future__ import annotations

import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ref"))
from prompts import gsm8k_messages, humaneval_messages  # noqa: E402

EXEC_TIMEOUT_S = 10
EXEC_MEM_BYTES = 2 << 30


# -- GSM8K -------------------------------------------------------------------------------------
def load_gsm8k(n: int = 200) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    return [{"id": f"gsm8k/{i}", "messages": gsm8k_messages(ds[i]["question"]),
             "gold": ds[i]["answer"].split("####")[-1].strip()} for i in range(min(n, len(ds)))]


_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _to_num(s: str):
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def extract_number(text: str):
    """Last \\boxed{...} if present, else the last number in the text."""
    boxed = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    cand = boxed[-1] if boxed else None
    if cand is not None:
        nums = _NUM.findall(cand.replace("\\!", ""))
        if nums:
            return _to_num(nums[-1])
    nums = _NUM.findall(text)
    return _to_num(nums[-1]) if nums else None


def score_gsm8k(item: dict, text: str) -> bool:
    pred, gold = extract_number(text), _to_num(item["gold"])
    return pred is not None and gold is not None and abs(pred - gold) < 1e-6


# -- HumanEval ---------------------------------------------------------------------------------
# Prompt variants for the lab-gap study (the lab's HumanEval prompt is not stated in the card or paper).
HE_PROMPTS = {
    "ours": humaneval_messages,
    "raw": lambda prompt: [{"role": "user", "content": prompt}],  # bare stub, no instruction
    # EvalPlus chat instruction (codegen.py instruction_prefix); its assistant response_prefix is not used
    "evalplus": lambda prompt: [{"role": "user", "content": "Please provide a self-contained Python script that solves "
                                "the following problem in a markdown code block:\n```\n" + prompt.strip() + "\n```\n"}],
}


def load_humaneval(n: int = 41, stride: int = 4, style: str = "ours") -> list[dict]:
    """Fixed subset: every `stride`-th problem (HumanEval/0, /4, ...), first `n` of those."""
    from datasets import load_dataset

    ds = load_dataset("openai/openai_humaneval", split="test")
    idx = list(range(0, len(ds), stride))[:n]
    msgs = HE_PROMPTS[style]
    return [{"id": ds[i]["task_id"], "messages": msgs(ds[i]["prompt"]), "prompt": ds[i]["prompt"],
             "test": ds[i]["test"], "entry_point": ds[i]["entry_point"]} for i in idx]


_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
_STRAY_FENCE = re.compile(r"^```\w*[ \t]*$\n?", re.M)


def extract_code(text: str, prompt: str) -> str:
    blocks = _FENCE.findall(text)
    # no complete block: drop a lone opening or closing fence line instead of executing it
    code = max(blocks, key=len) if blocks else _STRAY_FENCE.sub("", text)
    if "def " not in code and not blocks:  # bare body: its first line lost its indent to the reply .strip()
        code = "    " + code.lstrip()
    if "def " not in code:  # body only: graft onto the prompt
        return prompt + code
    header = "\n".join(l for l in prompt.splitlines() if l.startswith(("import ", "from ")))
    return header + "\n\n" + code


def _limits():
    resource.setrlimit(resource.RLIMIT_AS, (EXEC_MEM_BYTES, EXEC_MEM_BYTES))
    resource.setrlimit(resource.RLIMIT_CPU, (EXEC_TIMEOUT_S, EXEC_TIMEOUT_S))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
    resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
    os.setsid()


def run_sandboxed(program: str, timeout: float = EXEC_TIMEOUT_S) -> tuple[bool, str]:
    """Run untrusted model code: isolated python (-I), empty env, temp cwd, rlimits, no network
    namespace when `unshare -rn` is available. Returns (passed, tail of output)."""
    with tempfile.TemporaryDirectory(prefix="he_") as d:
        path = Path(d) / "prog.py"
        path.write_text(program)
        cmd = [sys.executable, "-I", str(path)]
        if shutil.which("unshare"):
            cmd = ["unshare", "-rn", "--"] + cmd
        try:
            p = subprocess.run(cmd, cwd=d, env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True,
                               timeout=timeout, preexec_fn=_limits)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if p.returncode != 0 and "unshare" in cmd[0] and "unshare:" in p.stderr:
            p = subprocess.run(cmd[3:], cwd=d, env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True,
                               timeout=timeout, preexec_fn=_limits)
        return p.returncode == 0, (p.stdout + p.stderr)[-500:]


def score_humaneval(item: dict, text: str) -> bool:
    program = extract_code(text, item["prompt"]) + "\n\n" + item["test"] + f"\n\ncheck({item['entry_point']})\n"
    return run_sandboxed(program)[0]


TASKS = {"gsm8k": (load_gsm8k, score_gsm8k), "humaneval": (load_humaneval, score_humaneval)}
# Lab-published bf16 numbers (mean of 3 seeds), README of black-forest-labs/flung-8b.
BARS = {("gsm8k", 64): 87.9, ("humaneval", 64): 70.7, ("gsm8k", 32): 88.5, ("humaneval", 32): 70.3}


def self_test():
    assert extract_number("so the answer is \\boxed{18}.") == 18
    assert extract_number("She makes $1,234.50 a day") == 1234.5
    assert score_gsm8k({"gold": "18"}, "Total: 18 dollars")
    item = {"prompt": "def f(x):\n    \"\"\"double\"\"\"\n", "test": "def check(c):\n    assert c(2) == 4\n",
            "entry_point": "f"}
    assert score_humaneval(item, "```python\ndef f(x):\n    return 2 * x\n```")
    assert not score_humaneval(item, "```python\ndef f(x):\n    return x\n```")
    assert not score_humaneval(item, "```python\ndef f(x):\n    while True: pass\n```")
    assert score_humaneval(item, "def f(x):\n    return 2 * x\n```")  # closing fence never opened
    assert score_humaneval(item, "```python\ndef f(x):\n    return 2 * x")  # opening fence never closed
    assert score_humaneval(item, "return 2 * x")  # stripped bare body
    print("eval tasks self-test ok")


if __name__ == "__main__":
    self_test()
