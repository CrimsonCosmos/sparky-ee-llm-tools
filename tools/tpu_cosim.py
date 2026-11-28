"""Run SmolLM2-135M (W8A8 + SmoothQuant) with EVERY matrix product executed on the TPU RTL (Verilator) and checked bit-exactly against the
integer numpy reference. usage: python tools/tpu_cosim.py <version> [--n 16] [--prefill 32] [--decode 8] [--bw 1/1] [--lat 0] [--out results.json]"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tpu import config, llm, perf, quant, rtl

import os
D = str(config.model_dir())     # any Llama-architecture model directory (config.json + safetensors + tokenizer.json)
ap = argparse.ArgumentParser()
ap.add_argument("version"); ap.add_argument("--n", type=int, default=16); ap.add_argument("--mmax", type=int, default=64); ap.add_argument("--ktmax", type=int, default=96)
ap.add_argument("--prefill", type=int, default=32); ap.add_argument("--decode", type=int, default=8)
ap.add_argument("--kv-int8", action="store_true", help="int8 KV cache with one scale per cached token (quant.QuantLlama.kv_int8)")
ap.add_argument("--rows-per-beat", type=int, default=1, help="v15+: weight rows per memory beat; --bw then counts beats of rows_per_beat*N bytes")
ap.add_argument("--batch", type=int, default=1, help="decode B sequences together (M=B on every weight GEMM)"); ap.add_argument("--cores", type=int, default=1, help="K parallel arrays (v8 tpu_multi), each with its own weight port"); ap.add_argument("--group-cols", type=int, default=0, help="K-group quantisation: columns per group (multiple of N; v9 core)"); ap.add_argument("--gqa", action="store_true", help="GQA-grouped attention GEMMs"); ap.add_argument("--bw", default="1/1"); ap.add_argument("--lat", type=int, default=0); ap.add_argument("--out"); ap.add_argument("--alpha", type=float, default=None)
a = ap.parse_args()
bwn, bwd = (int(v) for v in a.bw.split("/"))

tk = llm.tokenizer(D)
text = config.wikitext_text("test")[:20000]
ids = np.array(tk.encode(text).ids)[:a.prefill]
wsm = quant.load_smooth(D, a.alpha if a.alpha is not None else quant.default_alpha(a.group_cols))

wd = config.build_dir(f"{a.version}_n{a.n}")
exe = rtl.build_harness(a.version, a.n, a.mmax, a.ktmax, Path(f"{wd}_r{a.rows_per_beat}") if a.rows_per_beat > 1 else wd, rows_per_beat=a.rows_per_beat) if a.cores == 1 else rtl.build_multi(a.version, a.n, a.mmax, a.ktmax, a.cores, Path(f"{wd}_k{a.cores}"))
sim = rtl.Sim(exe, a.mmax, (bwn, bwd), a.lat, n=a.n)
checked = {"gemms": 0, "mismatch": 0}


def tpu_igemm_groups(xq, wq, group_cols):
    c = sim.gemm(xq, np.ascontiguousarray(wq.T), group_tiles=group_cols // a.n)
    ref = quant.igemm_groups_reference(xq, wq, group_cols)
    checked["gemms"] += 1
    if not np.array_equal(c, ref):
        checked["mismatch"] += 1
    return c


def tpu_igemm(xq, wq):                            # xq [M,K] int8, wq [N,K] int8
    c = sim.gemm(xq, np.ascontiguousarray(wq.T))
    ref = quant.igemm_reference(xq, wq)
    checked["gemms"] += 1
    if not np.array_equal(c, ref):
        checked["mismatch"] += 1
    return c


def run(model, tokens, ndecode):
    cache = model.new_cache()
    logits = model.forward(tokens, cache, 0)
    out = [int(np.argmax(logits[-1]))]
    for i in range(ndecode - 1):
        logits = model.forward(np.array([out[-1]]), cache, len(tokens) + i)
        out.append(int(np.argmax(logits[-1])))
    return out


qm = quant.QuantLlama(D, igemm=tpu_igemm, igemm_groups=tpu_igemm_groups); qm.w = wsm; qm.group_attn = a.gqa; qm.group_cols = a.group_cols; qm.kv_int8 = a.kv_int8
t0 = time.time()
B = a.batch
alltok = np.array(tk.encode(text).ids)
seqs = [alltok[i * 97: i * 97 + a.prefill] for i in range(B)]
caches = [qm.new_cache() for _ in range(B)]
nxt = []
for b in range(B):
    lg = qm.forward(seqs[b], caches[b], 0)
    nxt.append(int(np.argmax(lg[-1])))
pre_calls = len(sim.calls); pre_cycles = sim.cycles; pre_macs = sim.macs; pre_abuf = sim.abuf_cycles
gens = [[t] for t in nxt]
for i in range(a.decode - 1):
    if B == 1:
        lg = qm.forward(np.array([gens[0][-1]]), caches[0], len(seqs[0]) + i)
    else:
        lg = qm.forward_batch(np.array([g[-1] for g in gens]), caches, [len(seqs[0]) + i] * B)
    for b in range(B):
        gens[b].append(int(np.argmax(lg[b])))
gen = gens[0]
sim.close()
wall = time.time() - t0
dec_cycles = sim.cycles - pre_cycles; dec_macs = sim.macs - pre_macs; dec_abuf = sim.abuf_cycles - pre_abuf
ref_model = quant.QuantLlama(D); ref_model.w = wsm; ref_model.group_attn = a.gqa; ref_model.group_cols = a.group_cols; ref_model.kv_int8 = a.kv_int8
fp = llm.Llama(D)
gens_ref = [run(ref_model, seqs[b], a.decode) for b in range(B)]
gens_fp = [run(fp, seqs[b], a.decode) for b in range(B)]
macs_per_cycle = a.n * a.n * a.cores


def roofline(calls):
    """Ideal cycles for these GEMM calls: per call max(compute-bound, memory-bound) with UNPADDED operands (weights streamed once per call at N bytes x bw per cycle)."""
    return sum(max(-(-m * k * n // macs_per_cycle), -(-k * n // int(a.n * a.rows_per_beat * a.cores * bwn / bwd))) for m, k, n, _ in calls)


pre_roof = roofline(sim.calls[:pre_calls]); dec_roof = roofline(sim.calls[pre_calls:])
# the closed-form cycle model against the RTL, call by call (it covers single-array v6+ cores; the model's bubble is 0 there)
model_check = None
if a.cores == 1 and int(a.version[1:]) >= 6:
    core = perf.core_for(a.version, n=a.n, mmax=a.mmax, bn=bwn, bd=bwd, lat=a.lat, rows_per_beat=a.rows_per_beat)
    diffs = [cyc - perf.gemm_cycles(core, m, k, n) for m, k, n, cyc in sim.calls]
    model_check = {"calls": len(diffs), "calls_not_cycle_exact": sum(d != 0 for d in diffs), "total_rtl_minus_model_cycles": sum(diffs)}
res = {
    "model": Path(D).name, "alpha": a.alpha if a.alpha is not None else quant.default_alpha(a.group_cols), "ktmax": a.ktmax, "cycle_model_vs_rtl": model_check,
    "version": a.version, "cores": a.cores, "group_cols": a.group_cols, "gqa_grouped_attention": a.gqa, "kv_int8": a.kv_int8, "N": a.n, "mmax": a.mmax, "bw_beats_per_cycle": bwn / bwd, "rows_per_beat": a.rows_per_beat, "weight_port_bytes_per_cycle": a.n * a.rows_per_beat * a.cores * bwn / bwd, "mem_latency": a.lat, "prefill_tokens": len(ids), "decode_tokens": a.decode,
    "gemms_checked": checked["gemms"], "gemms_mismatching": checked["mismatch"], "batch": B, "tpu_tokens_equal_numpy_int_reference": gens == gens_ref,
    "greedy_agreement_with_float32": float(np.mean([x == y for g, f in zip(gens, gens_fp) for x, y in zip(g, f)])),
    "prefill": {"cycles": pre_cycles, "macs": pre_macs, "utilization": pre_macs / (pre_cycles * macs_per_cycle), "roofline_cycles": pre_roof, "roofline_fraction": pre_roof / pre_cycles},
    "decode": {"cycles": dec_cycles, "macs": dec_macs, "utilization": dec_macs / (dec_cycles * macs_per_cycle), "cycles_per_token": dec_cycles / max(1, (a.decode - 1) * B), "roofline_cycles": dec_roof, "roofline_fraction": dec_roof / dec_cycles,
               "abuf_fill_cycles_not_overlapped": dec_abuf, "roofline_fraction_incl_abuf_fill": dec_roof / (dec_cycles + dec_abuf)},
    "wall_s": wall,
}
print(json.dumps(res, indent=1))
if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(res, indent=1))
