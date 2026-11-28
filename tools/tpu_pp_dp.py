"""Pipeline-parallel and data-parallel decode on RTL chips, against one chip with the whole batch. See src/tpu/pipeline.py for what is measured and what is composed.
Check: every GEMM on every chip bit-exact against numpy, and every configuration's logits EQUAL the single-chip batched logits bit for bit (activations are scaled per row, so splitting a batch
changes no number).
usage: [TPU_MODEL_DIR=...] python tools/tpu_pp_dp.py [--batch 16 --decode 6 --pp 2:2,2:4,3:3,4:4 --dp 2,4 --link 16 --out file.json]"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tpu import cluster, config, llm, pipeline, quant, rtl

ap = argparse.ArgumentParser()
ap.add_argument("--batch", type=int, default=16); ap.add_argument("--prefill", type=int, default=16); ap.add_argument("--decode", type=int, default=6, help="decode steps")
ap.add_argument("--pp", default="2:1,2:2,2:4,3:3,4:4", help="comma list of stages:microbatches"); ap.add_argument("--dp", default="2,4", help="comma list of replica counts")
ap.add_argument("--link", type=int, default=16, help="ASSUMED inter-chip link, bytes per core cycle"); ap.add_argument("--n", type=int, default=16); ap.add_argument("--version", default="v10")
ap.add_argument("--group-cols", type=int, default=quant.DEFAULT_GROUP_COLS); ap.add_argument("--alpha", type=float, default=None); ap.add_argument("--out")
a = ap.parse_args()
D = str(config.model_dir())
tk = llm.tokenizer(D)
alltok = np.array(tk.encode(config.wikitext_text("test")[:60000]).ids)
seqs = [alltok[i * 97: i * 97 + a.prefill] for i in range(a.batch)]
alpha = a.alpha if a.alpha is not None else quant.default_alpha(a.group_cols)
weights = quant.load_smooth(D, alpha)
cfg = llm.Config.load(Path(D) / "config.json")
ktmax = max(96, -(-max(cfg.hidden, cfg.inter) // a.n) + 8)
exe = rtl.build_harness(a.version, a.n, 64, ktmax, config.build_dir(f"{a.version}_n{a.n}_k{ktmax}"))
forced = None            # reference token ids [step][sequence], produced by the single-chip run and fed to every other configuration


def run(pp: int, microbatches: int, seq_ids: list[int]):
    """Prefill each sequence, then `decode` batched steps in micro-batches. Returns (logits [step, seq, vocab], cycles [step, microbatch, stage], backends)."""
    bes = [cluster.RtlBackend(rtl.Sim(exe, 64, n=a.n)) for _ in range(pp)]
    m = pipeline.StagedLlama(D, bes); m.w = weights; m.group_cols = a.group_cols
    caches = {i: m.new_cache() for i in seq_ids}
    last = {i: m.forward(seqs[i], caches[i], 0)[-1] for i in seq_ids}
    groups = [list(g) for g in np.array_split(np.array(seq_ids), microbatches)]
    cyc = np.zeros((a.decode, microbatches, pp), np.int64)
    logits = [{} for _ in range(a.decode)]
    for t in range(a.decode):
        for b, g in enumerate(groups):
            toks = np.array([forced[t][i] if forced is not None else int(np.argmax(last[i])) for i in g])
            c0 = np.array(m.cycles())
            lg = m.forward_batch(toks, [caches[i] for i in g], [a.prefill + t] * len(g))
            cyc[t, b] = np.array(m.cycles()) - c0
            for j, i in enumerate(g):
                last[i] = lg[j]; logits[t][i] = (int(toks[j]), lg[j])
    for be in bes:
        be.sim.close()
    return logits, cyc, bes


t0 = time.time()
ref_logits, ref_cyc, ref_be = run(1, 1, list(range(a.batch)))
forced = [{i: ref_logits[t][i][0] for i in range(a.batch)} for t in range(a.decode)]
base_cycles = int(ref_cyc.sum())
res = {"model": Path(D).name, "version": a.version, "N": a.n, "batch": a.batch, "decode_steps": a.decode, "context_at_first_step": a.prefill, "group_cols": a.group_cols, "alpha": alpha,
       "assumed_link_bytes_per_cycle": a.link,
       "single_chip": {"decode_cycles": base_cycles, "tokens_per_Mcycle": a.batch * a.decode / base_cycles * 1e6, "gemms": ref_be[0].calls, "mismatches": ref_be[0].mismatches},
       "pipeline": [], "data_parallel": []}


def equal(logits, ids):
    return all(np.array_equal(logits[t][i][1], ref_logits[t][i][1]) for t in range(a.decode) for i in ids)


def save():
    res["wall_s"] = time.time() - t0
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


for spec in a.pp.split(","):
    pp, mb = (int(v) for v in spec.split(":"))
    lg, cyc, bes = run(pp, mb, list(range(a.batch)))
    rows = -(-a.batch // mb)
    hop = -(-rows * cfg.hidden * 4 // a.link)
    span = pipeline.pipeline_makespan(cyc, hop)
    busy = cyc.sum(axis=(0, 1))
    r = {"stages": pp, "microbatches": mb, "gemms": sum(b.calls for b in bes), "mismatches": sum(b.mismatches for b in bes), "logits_equal_single_chip_exactly": equal(lg, range(a.batch)),
         "hop_cycles_assumed": hop, "stage_busy_cycles": [int(v) for v in busy], "stage_imbalance_max_over_mean": float(busy.max() / busy.mean()), "makespan_cycles_composed": span,
         "speedup_composed": base_cycles / span, "efficiency_composed": base_cycles / span / pp, "speedup_bound_of_busiest_stage": base_cycles / int(busy.max()),
         "total_chip_cycles_vs_single": int(busy.sum()) / base_cycles}
    res["pipeline"].append(r); save()
    print(json.dumps(r), flush=True)
for dp in (int(v) for v in a.dp.split(",")):
    parts = [list(int(x) for x in p) for p in np.array_split(np.arange(a.batch), dp)]
    runs = [run(1, 1, p) for p in parts]
    per = [int(c.sum()) for _, c, _ in runs]
    r = {"replicas": dp, "batch_per_replica": [len(p) for p in parts], "gemms": sum(b[0].calls for _, _, b in runs), "mismatches": sum(b[0].mismatches for _, _, b in runs),
         "logits_equal_single_chip_exactly": all(equal(lg, p) for (lg, _, _), p in zip(runs, parts)), "replica_decode_cycles": per, "speedup": base_cycles / max(per), "efficiency": base_cycles / max(per) / dp}
    res["data_parallel"].append(r); save()
    print(json.dumps(r), flush=True)
