#!/usr/bin/env python
"""Speculative and plain greedy decoding of one held-out request with every decode-step matrix product on the v22 RTL, each checked against exact integer arithmetic. The prompt pass runs in numpy
(it is the same for both and takes hours of RTL simulation). Per decode step: RTL cycles, and the cycle model's prediction for it.
usage: python tools/tpu_speculate_cosim.py [--request 0] [--new 24] [--out results.json]"""
from __future__ import annotations
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
import tpu_speculate_bench as bench  # noqa: E402
from tpu import bitnet, llm, rtl, speculate  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--request", type=int, default=0, help="index into the held-out requests (0: the first copy-heavy one)")
    ap.add_argument("--new", type=int, default=24)
    ap.add_argument("--out")
    a = ap.parse_args()
    chosen = json.loads((ROOT / "results" / "tpu" / "j_speculate_dev.json").read_text())["sweep"]
    n_min, g = max(((int(k.split()[0].split("=")[1]), int(k.split()[1].split("=")[1])) for k in chosen), key=lambda p: chosen[f"n_min={p[0]} g={p[1]}"]["copy"])
    model, d, host_bytes = bench.load_model()
    tk = llm.tokenizer(bench.MODEL)
    stop = set(json.loads((bench.MODEL / "generation_config.json").read_text())["eos_token_id"])
    prompt = bench.encode(tk, bench.requests("heldout")[a.request][1])
    stats = {"gemms": 0, "mismatching": 0}
    ktmax = -(-max(model.cfg.inter, model.cfg.hidden, len(prompt) + a.new + 8) // bench.CORE_N)
    with tempfile.TemporaryDirectory() as tmp:
        sim = rtl.Sim(rtl.build_harness(rtl.TERNARY, bench.CORE_N, 64, ktmax, Path(tmp)), 64, n=bench.CORE_N, digits=True)

        def on_rtl(xq, wq):
            c = sim.gemm(xq, np.ascontiguousarray(wq.T))
            stats["gemms"] += 1
            stats["mismatching"] += int(not np.array_equal(c, bitnet.exact_igemm(xq, wq)))
            return c

        forward = model.forward
        per_step: list[dict] = []

        def routed(tokens, cache=None, start=0):
            hook = bitnet.exact_igemm if start == 0 else on_rtl
            model.igemm = model.two_stage.igemm = hook
            c0 = sim.cycles
            out = forward(tokens, cache, start)
            if start:
                m = len(tokens)
                predicted = bench.step_cycles(m, start + m, d, host_bytes) - m * -(-host_bytes // bench.CORE_N)
                per_step.append({"tokens_fed": m, "cached_before": start, "rtl_cycles": sim.cycles - c0, "model_cycles": predicted})
                print(per_step[-1], flush=True)
            return out

        model.forward = routed
        res = {"core": rtl.TERNARY, "N": bench.CORE_N, "request": a.request, "prompt_tokens": len(prompt), "n_min": n_min, "g": g}
        try:
            for name, guesses in (("speculative", g), ("plain", 0)):
                per_step.clear()
                tokens, _ = speculate.generate(model, prompt, a.new, stop, n_min, bench.N_MAX, guesses)
                host = sum(s["tokens_fed"] * -(-host_bytes // bench.CORE_N) for s in per_step)
                res[name] = {"tokens": tokens, "steps": list(per_step), "rtl_cycles": sum(s["rtl_cycles"] for s in per_step), "host_candidate_cycles_charged": host}
        finally:
            sim.close()
    s, p = res["speculative"], res["plain"]
    res.update(stats, identical_tokens=s["tokens"] == p["tokens"], text=tk.decode(p["tokens"]),
               speedup_rtl_core=p["rtl_cycles"] / s["rtl_cycles"],
               speedup_with_host_reads=(p["rtl_cycles"] + p["host_candidate_cycles_charged"]) / (s["rtl_cycles"] + s["host_candidate_cycles_charged"]))
    steps = s["steps"] + p["steps"]
    res["model_vs_rtl_worst_relative_error"] = max(abs(x["model_cycles"] - x["rtl_cycles"]) / x["rtl_cycles"] for x in steps)
    print(json.dumps({k: v for k, v in res.items() if k not in ("speculative", "plain")}, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    if stats["mismatching"] or not res["identical_tokens"]:
        sys.exit("MISMATCH")


if __name__ == "__main__":
    main()
