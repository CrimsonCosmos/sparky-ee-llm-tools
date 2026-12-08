#!/usr/bin/env python
"""Speculative decoding (tpu.speculate) on BitNet b1.58 chat requests: copy-heavy (edit this code, use this text) and open-ended. Cycles per generated token are MODELLED with the cycle model that is
tested equal to the v22 RTL, two-stage output layer, host candidate reads charged at the core's bytes per cycle. The prompt pass is excluded (it is the same either way).
usage: python tools/tpu_speculate_bench.py dev [--out f.json]                    # plain greedy runs, then every (min match, guess length) replayed on them
       python tools/tpu_speculate_bench.py heldout --n-min A --g B [--out f.json]    # plain AND speculative runs; the tokens must be identical"""
from __future__ import annotations
import argparse
import ast
import functools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from tpu import bitnet, config, head, llm, perf, speculate  # noqa: E402
from tpu_ternary_bench import BITNET, block_gemms  # noqa: E402

MODEL = config.data_dir() / "bitnet"
HEAD_RESULTS = ROOT / "results" / "tpu" / "i_head_two_stage.json"
N_MAX, MAX_NEW, CORE_N = 3, 128, 16
OPEN = {"dev": ["Write a short poem about the sea.", "Explain how vaccines work.", "Give me advice for a job interview.", "Why is the sky blue?"],
        "heldout": ["Tell me a story about a fox who learns to share.", "What are the main causes of inflation?", "How do I make a simple tomato sauce?", "Describe the water cycle.",
                    "What should I see on a first trip to Japan?", "Explain recursion to a beginner.", "Why do leaves change colour in autumn?", "Suggest a weekly exercise plan."]}


def functions() -> list[str]:
    out = []
    for p in sorted((ROOT / "src" / "sparky").rglob("*.py")):
        src = p.read_text()
        try:
            tree = ast.parse(src)
        except SyntaxError:                       # a file that does not parse offers no functions
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                seg = ast.get_source_segment(src, node)
                if 10 <= seg.count("\n") <= 25:
                    out.append(seg)
    return out


def articles(split: str) -> list[str]:
    paras = [ln.strip() for ln in config.wikitext_text(split).split("\n")]
    return [p for p in paras if 600 <= len(p) <= 1200]


def requests(which: str) -> list[tuple[str, str]]:
    """[(kind, user message)]: development and held-out requests share no function, paragraph or open question."""
    fns, arts = functions(), articles("validation" if which == "dev" else "test")
    fns = fns[0::7][:2] if which == "dev" else fns[3::11][:8]
    arts = arts[0::9][:2] if which == "dev" else arts[4::9][:8]
    out = []
    for i, f in enumerate(fns):
        ask = ["Add a docstring to this function and return the whole function.", "Add type hints to this function and return the whole function."][i % 2]
        out.append(("copy", f"{ask}\n\n{f}"))
    for i, a in enumerate(arts):
        ask = ["Rewrite this paragraph with normal punctuation spacing, keeping every sentence.", "Answer by quoting the text: which names and dates does it mention?"][i % 2]
        out.append(("copy", f"{ask}\n\n{a}"))
    return out + [("open", q) for q in OPEN[which]]


@functools.lru_cache(maxsize=None)
def gemm(m: int, k: int, n: int) -> int:                  # the cycle model walks every tile: remember each shape
    return perf.gemm_cycles(perf.core_for("v22", n=CORE_N, mmax=64), m, k, n)


def step_cycles(m: int, ctx: int, d: int, host_bytes: int) -> int:
    layers, heads, kv = BITNET["layers"], BITNET["heads"], BITNET["kv_heads"]
    hd = BITNET["hidden"] // heads
    blocks = layers * sum(gemm(m, k, n) for _, k, n in block_gemms())
    attn = layers * kv * 4 * (gemm(heads // kv * m, hd, ctx) + gemm(heads // kv * m, ctx, hd))
    out = 4 * gemm(m, BITNET["hidden"], d) + gemm(m, d, BITNET["vocab"])
    return blocks + attn + out + m * -(-host_bytes // CORE_N)


def cycles(steps, d, host_bytes) -> int:
    return sum(step_cycles(m, cached + m, d, host_bytes) for m, cached in steps)


def load_model():
    hr = json.loads(HEAD_RESULTS.read_text())
    m = bitnet.BitNet(MODEL, int_attn=True)
    m.group_attn = True
    m.two_stage = head.TwoStageHead(m.w["model.embed_tokens.weight"], head.Params(**hr["params"]), bitnet.exact_igemm)
    return m, hr["params"]["d"], hr["bytes_per_token"]["candidates_int8"] + hr["bytes_per_token"]["candidates_float"]


def encode(tk, msg: str) -> list[int]:
    return [tk.token_to_id("<|begin_of_text|>")] + tk.encode(f"User: {msg}<|eot_id|>Assistant: ", add_special_tokens=False).ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["dev", "heldout"])
    ap.add_argument("--n-min", type=int)
    ap.add_argument("--g", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    model, d, host_bytes = load_model()
    tk = llm.tokenizer(MODEL)
    stop = set(json.loads((MODEL / "generation_config.json").read_text())["eos_token_id"])
    runs = []
    for i, (kind, msg) in enumerate(requests(a.mode)):
        t0 = time.time()
        prompt = encode(tk, msg)
        out, plain = speculate.generate(model, prompt, MAX_NEW, stop)
        r = {"kind": kind, "request": msg[:80], "prompt_tokens": len(prompt), "new_tokens": len(out), "plain_cycles": cycles(plain, d, host_bytes), "prompt": prompt, "tokens": out,
             "distinct_token_share": len(set(out)) / len(out)}
        if a.mode == "heldout":
            sout, steps = speculate.generate(model, prompt, MAX_NEW, stop, a.n_min, N_MAX, a.g)
            r.update(identical=sout == out, spec_cycles=cycles(steps, d, host_bytes), spec_steps=len(steps), plain_steps=len(plain))
        runs.append(r)
        if a.out:                                                    # kept after every request: a run takes a long time
            Path(a.out).write_text(json.dumps({"mode": a.mode, "partial": True, "runs": runs}))
        print(i, kind, len(prompt), len(out), r.get("identical", ""), f"{r['plain_cycles'] / r['spec_cycles']:.2f}x" if "spec_cycles" in r else "", f"{time.time() - t0:.0f}s", flush=True)
    res: dict = {"mode": a.mode, "max_new": MAX_NEW, "n_max": N_MAX, "runs": runs, "cycles": "modelled"}
    if a.mode == "dev":
        res["sweep"] = {}
        for n_min in (1, 2, 3):
            for g in (1, 2, 3, 5, 7):
                row = {}
                for kind in ("copy", "open"):
                    rs = [r for r in runs if r["kind"] == kind]
                    spec = sum(cycles(speculate.replay(r["prompt"], r["tokens"], n_min, N_MAX, g), d, host_bytes) for r in rs)
                    row[kind] = sum(r["plain_cycles"] for r in rs) / spec
                res["sweep"][f"n_min={n_min} g={g}"] = row
                print(f"n_min={n_min} g={g}: copy {row['copy']:.2f}x  open {row['open']:.2f}x")
    else:
        res.update(n_min=a.n_min, g=a.g, all_identical=all(r["identical"] for r in runs))
        for kind in ("copy", "open"):
            rs = [r for r in runs if r["kind"] == kind]
            per = [r["plain_cycles"] / r["spec_cycles"] for r in rs]
            res[kind] = {"requests": len(rs), "speedup": sum(r["plain_cycles"] for r in rs) / sum(r["spec_cycles"] for r in rs), "min": min(per), "median": float(np.median(per)), "max": max(per)}
            print(kind, res[kind])
        print("all identical:", res["all_identical"])
    if a.out:
        Path(a.out).write_text(json.dumps(res))


if __name__ == "__main__":
    main()
