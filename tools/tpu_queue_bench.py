#!/usr/bin/env python
"""C2: cycles of one SmolLM2-135M decode step on the one-command core (v20) and the queued core (v21), both RUN ON RTL through the same command-stream harness (activation fill included).
The GEMM SHAPES are the model's; operands are random int8 (cycle counts do not depend on data; results are still checked against numpy int32). Data dependencies are respected: the host issues
a stage only after every result of the previous one is back. Host compute between stages takes ZERO time, so the gain is an upper figure for a real system.
usage: python tools/tpu_queue_bench.py --n 16 --batch 8 --ctx 128 [--arrays 4] [--lat 100] [--out results.json]"""
from __future__ import annotations
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tpu import perf, rtl  # noqa: E402


def stages(model: dict, batch: int, ctx: int) -> list[list[tuple[int, int, int]]]:
    """One decode step as lists of mutually independent GEMMs (M, K, N), in order. Same GEMMs as perf.workload_gemms with grouped-query attention."""
    h, qd, kvd, ffn = model["hidden"], model["heads"] * model["head_dim"], model["kv_heads"] * model["head_dim"], model["ffn"]
    hd, rep = model["head_dim"], model["heads"] // model["kv_heads"]
    out = []
    for _ in range(model["layers"]):
        out.append([(batch, h, qd), (batch, h, kvd), (batch, h, kvd)])
        out.append([(rep, hd, ctx)] * (batch * model["kv_heads"]))       # scores; the host's softmax follows
        out.append([(rep, ctx, hd)] * (batch * model["kv_heads"]))       # probabilities x values
        out.append([(batch, qd, h)])
        out.append([(batch, h, ffn), (batch, h, ffn)])
        out.append([(batch, ffn, h)])
    out.append([(batch, h, model["vocab"])])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--ctx", type=int, default=19)
    ap.add_argument("--arrays", type=int, default=1, help="simulate ONE of K arrays that split the output column tiles (its share of every GEMM)")
    ap.add_argument("--lat", type=int, default=0)
    ap.add_argument("--mmax", type=int, default=64)
    ap.add_argument("--out")
    a = ap.parse_args()
    model = perf.MODELS["smollm2-135m"]
    check_all = [g for s in stages(model, a.batch, a.ctx) for g in s]
    assert sorted(check_all) == sorted(perf.workload_gemms(m=a.batch, ctx=a.ctx, **model)), "stage list and workload differ"
    ktmax = max(-(-k // a.n) for _, k, _ in check_all)

    rng = np.random.default_rng(0)
    cache: dict = {}

    def operands(m, k, n):
        if (m, k, n) not in cache:
            x = rng.integers(-128, 128, (m, k), dtype=np.int8)
            w = rng.integers(-128, 128, (k, n), dtype=np.int8)
            cache[(m, k, n)] = (x, w, x.astype(np.int32) @ w.astype(np.int32))
        return cache[(m, k, n)]

    res = {"model": "smollm2-135m shapes", "N": a.n, "batch": a.batch, "ctx": a.ctx, "arrays": a.arrays, "mem_latency": a.lat, "mmax": a.mmax, "ktmax": ktmax,
           "host_compute_cycles": 0, "operands": "random int8"}
    with tempfile.TemporaryDirectory() as tmp:
        sims = {v: rtl.QueueSim(rtl.build_queue_harness(v, a.n, a.mmax, ktmax, Path(tmp) / v), a.n, (1, 1), a.lat) for v in ("v20", "v21")}
        total = {v: 0 for v in sims}
        checked = bad = ncmd = 0
        model_cmds = []
        try:
            for stage in stages(model, a.batch, a.ctx):
                cmds, refs = [], []
                for m, k, n in stage:
                    if a.arrays > 1:
                        n = min(n, -(-(-(-n // a.n)) // a.arrays) * a.n)
                    x, w, ref = operands(m, k, n)
                    for m0 in range(0, m, a.mmax):
                        cmds.append((x[m0:m0 + a.mmax], w, 0, False))
                        refs.append(ref[m0:m0 + a.mmax])
                # a stage is one list: the harness returns only when all of it is done, which is the dependency barrier (cycle counts of the lists add up)
                shapes = [(x.shape[0], x.shape[1], w.shape[1], False) for x, w, _, _ in cmds]
                for v, sim in sims.items():
                    outs, cyc = sim.run(cmds)
                    total[v] += cyc
                    checked += len(outs)
                    bad += sum(not np.array_equal(o[0], r) for o, r in zip(outs, refs))
                    if v == "v21":
                        model_cmds.append((cyc, perf.queued_cycles(perf.core_for(v, n=a.n, mmax=a.mmax, lat=a.lat), shapes)))
                ncmd += len(cmds)
        finally:
            for sim in sims.values():
                sim.close()
    res.update(commands=ncmd, results_checked=checked, results_mismatching=bad, cycles_v20=total["v20"], cycles_v21=total["v21"], speedup=total["v20"] / total["v21"],
               queued_model_stages=len(model_cmds), queued_model_stages_not_exact=sum(r != m for r, m in model_cmds))
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    if bad:
        sys.exit("MISMATCH")


if __name__ == "__main__":
    main()
