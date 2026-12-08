#!/usr/bin/env python
"""BitNet b1.58 with EVERY matrix product (ternary blocks, int8 attention, int8 output layer) executed on the ternary core's RTL and checked against exact integer arithmetic: a prompt, then cached
single-token decode steps. Reports per-phase RTL cycles (activation-buffer fill reported separately, host float work not counted).
usage: python tools/tpu_bitnet_cosim.py [--prompt "The capital of France is"] [--steps 2] [--n 16] [--out results.json]"""
from __future__ import annotations
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tpu import bitnet, config, head, llm, rtl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--model", default=str(config.data_dir() / "bitnet"))
    ap.add_argument("--two-stage", metavar="RESULTS_JSON", help="use the two-stage output layer with the parameters recorded by tools/tpu_head_bench.py")
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = llm.Config.load(Path(a.model) / "config.json")
    tk = llm.tokenizer(a.model)
    ids = [tk.token_to_id("<|begin_of_text|>")] + tk.encode(a.prompt, add_special_tokens=False).ids
    ktmax = -(-max(cfg.inter, cfg.hidden) // a.n)
    mmax = 64                                                       # grouped attention: rows = query heads per KV head x tokens
    stats = {"gemms": 0, "mismatching": 0}
    with tempfile.TemporaryDirectory() as tmp:
        sim = rtl.Sim(rtl.build_harness(rtl.TERNARY, a.n, mmax, ktmax, Path(tmp)), mmax, n=a.n, digits=True)

        def igemm(xq, wq):
            c = sim.gemm(xq, np.ascontiguousarray(wq.T))
            stats["gemms"] += 1
            stats["mismatching"] += int(not np.array_equal(c, bitnet.exact_igemm(xq, wq)))
            return c

        two_stage = None
        if a.two_stage:
            params = head.Params(**json.loads(Path(a.two_stage).read_text())["params"])
            w = llm.LazyWeights(a.model)["model.embed_tokens.weight"]
            two_stage = head.TwoStageHead(w, params, bitnet.exact_igemm)

        def run(model):
            model.group_attn = True
            if two_stage is not None:
                two_stage.igemm = model.igemm
                model.two_stage = two_stage
            cache, toks, start, phases, logits_all = model.new_cache(), list(ids), 0, [], []
            for step in range(a.steps + 1):
                c0, f0, t0 = sim.cycles, sim.abuf_cycles, time.time()
                logits = model.forward(np.array(toks), cache, start)
                phases.append({"tokens_in": len(toks), "cached_before": start, "rtl_cycles": sim.cycles - c0, "abuf_fill_cycles": sim.abuf_cycles - f0, "seconds": round(time.time() - t0)})
                logits_all.append(logits[-1])
                start += len(toks)
                toks = [int(logits[-1].argmax())]
                ids_out.append(toks[0])
            return phases, np.stack(logits_all)

        try:
            ids_out: list[int] = []
            phases, got = run(bitnet.BitNet(a.model, igemm=igemm, int_attn=True, int_head=True))
            greedy = ids_out[:]
            ids_out.clear()
            _, ref = run(bitnet.BitNet(a.model, int_attn=True, int_head=True))
        finally:
            sim.close()
    res = {"model": "bitnet-b1.58-2B-4T", "core": rtl.TERNARY, "N": a.n, "weight_bytes_per_cycle": a.n, "prompt": a.prompt, "greedy_text": tk.decode(greedy), **stats,
           "output_layer": "two-stage" if a.two_stage else "int8",
           "logits_identical_to_integer_numpy": bool(np.array_equal(got, ref)), "phases": phases}
    if two_stage is not None:                                       # the host reads the candidate rows from the same memory; charged here at the core's bytes per cycle
        b = two_stage.bytes_per_token()
        res["host_candidate_bytes_per_token"] = b["candidates_int8"] + b["candidates_float"]
        res["host_candidate_cycles_per_token_at_core_bandwidth"] = -(-res["host_candidate_bytes_per_token"] // a.n)
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    if stats["mismatching"] or not res["logits_identical_to_integer_numpy"]:
        sys.exit("MISMATCH")


if __name__ == "__main__":
    main()
