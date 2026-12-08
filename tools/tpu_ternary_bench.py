#!/usr/bin/env python
"""Ternary core (v22) against the int8 core (v20) at the SAME memory bytes per cycle, on the matrix shapes of one single-user decode step of BitNet b1.58 2B4T (shapes from its config.json).
MEASURED: every block GEMM of one layer on RTL on both cores (random ternary weights, results checked against numpy int32; cycle counts do not depend on values).
MODELLED (cycle models that are tested equal to the RTL): the whole step = all layers + int8 attention (keys/values streamed as weights, four digit passes on v22) + the int8 output layer.
Activation-buffer fill and host time are excluded on both sides.  usage: python tools/tpu_ternary_bench.py [--n 16] [--out results.json]"""
from __future__ import annotations
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tpu import perf, rtl  # noqa: E402

BITNET = dict(layers=30, hidden=2560, heads=20, kv_heads=5, ffn=6912, vocab=128256)


def block_gemms(c=BITNET) -> list[tuple[str, int, int]]:
    h, kv = c["hidden"], c["kv_heads"] * c["hidden"] // c["heads"]
    return [("q", h, h), ("k", h, kv), ("v", h, kv), ("o", h, h), ("gate", h, c["ffn"]), ("up", h, c["ffn"]), ("down", c["ffn"], h)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--out")
    a = ap.parse_args()
    n, hd = a.n, BITNET["hidden"] // BITNET["heads"]
    ktmax = -(-max(max(k for _, k, _ in block_gemms()), a.ctx) // n)
    mmax = 8
    rng = np.random.default_rng(0)
    res: dict = {"N": n, "ctx": a.ctx, "model": "bitnet-b1.58-2B-4T shapes", "operands": "random (activations int8, block weights ternary)", "measured_layer": {}, "bytes_per_cycle": n}
    with tempfile.TemporaryDirectory() as tmp:
        sims = {v: rtl.Sim(rtl.build_harness(v, n, mmax, ktmax, Path(tmp) / v), mmax, n=n, digits=v == rtl.TERNARY) for v in ("v20", rtl.TERNARY)}
        bad = 0
        try:
            for name, k, nout in block_gemms():
                x = rng.integers(-128, 128, (1, k), dtype=np.int8)
                w = rng.integers(-1, 2, (k, nout), dtype=np.int8)
                ref = x.astype(np.int32) @ w.astype(np.int32)
                row = {"k": k, "n_out": nout}
                for v, sim in sims.items():
                    c0 = sim.cycles
                    bad += not np.array_equal(sim.gemm(x, w), ref)
                    row[v] = sim.cycles - c0
                    pred = perf.gemm_cycles(perf.core_for(v, n=n, mmax=mmax), 1, k, nout)
                    row[v + "_model_exact"] = pred == row[v]
                res["measured_layer"][name] = row
        finally:
            for sim in sims.values():
                sim.close()
    res["results_mismatching"] = bad
    layer = {v: sum(r[v] for r in res["measured_layer"].values()) for v in ("v20", rtl.TERNARY)}
    res["layer_blocks_cycles"] = layer
    res["layer_blocks_speedup_measured"] = layer["v20"] / layer[rtl.TERNARY]

    kvh, rep = BITNET["kv_heads"], BITNET["heads"] // BITNET["kv_heads"]
    step = {}
    for v in ("v20", rtl.TERNARY):
        c = perf.core_for(v, n=n, mmax=mmax)
        passes = 4 if v == rtl.TERNARY else 1                      # int8 operands on the digit core
        blocks = BITNET["layers"] * sum(perf.gemm_cycles(c, 1, k, nout) for _, k, nout in block_gemms())
        attn = BITNET["layers"] * kvh * passes * (perf.gemm_cycles(c, rep, hd, a.ctx) + perf.gemm_cycles(c, rep, a.ctx, hd))
        head = passes * perf.gemm_cycles(c, 1, BITNET["hidden"], BITNET["vocab"])
        step[v] = {"blocks": blocks, "attention": attn, "output_layer": head, "total": blocks + attn + head}
    res["decode_step_cycles_modelled"] = step
    res["decode_step_speedup_modelled"] = step["v20"]["total"] / step[rtl.TERNARY]["total"]
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    if bad:
        sys.exit("MISMATCH")


if __name__ == "__main__":
    main()
