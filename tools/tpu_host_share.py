"""How much work stays on the HOST when the matrix products go to the accelerator: wall time of everything outside the integer GEMM calls (norms, rope, softmax, SiLU, quantise/dequantise, KV
bookkeeping) in this repository's numpy implementation, for the same requests as a serving benchmark. This is an unoptimised Python host: an UPPER bound on what a good host would need, not a
property of the architecture. usage: [TPU_MODEL_DIR=...] python tools/tpu_host_share.py <serving_bench.json> [--repeats 3] [--out f.json]"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tpu import config, exact, llm, quant, serving

ap = argparse.ArgumentParser(); ap.add_argument("bench"); ap.add_argument("--repeats", type=int, default=3); ap.add_argument("--out")
a = ap.parse_args()
b = json.loads(Path(a.bench).read_text())
D = str(config.model_dir()); cfg = llm.Config.load(Path(D) / "config.json"); tk = llm.tokenizer(D)
rng = np.random.default_rng(b["seed"])
text = np.array(tk.encode(config.wikitext_text("test")[:200000]).ids)
lo, hi = (int(v) for v in b["prompt_tokens_range"].split(":")); nlo, nhi = (int(v) for v in b["new_tokens_range"].split(":"))
spec = []
for _ in range(b["requests"]):                       # the same draw as tools/tpu_serving.py
    plen, new = int(rng.integers(lo, hi + 1)), int(rng.integers(nlo, nhi + 1))
    s = int(rng.integers(0, len(text) - plen))
    spec.append((text[s:s + plen], new))
weights = quant.load_smooth(D, b["alpha"])
runs = []
for _ in range(a.repeats):
    inside = [0.0]

    def timed(f):
        def g(*x):
            t = time.perf_counter(); r = f(*x); inside[0] += time.perf_counter() - t
            return r
        return g
    m = serving.ServingLlama(D, igemm=timed(exact.igemm), igemm_groups=timed(exact.igemm_groups)); m.w = weights; m.group_cols = b["group_cols"]
    for _pass in range(2):                           # first pass fills the weight caches and is not timed
        eng = serving.Engine(m, serving.PagedKV(cfg, b["kv"]["pages"], b["kv"]["page_tokens"]), b["max_batch"])
        reqs = [eng.submit(serving.Request(p, n)) for p, n in spec]
        inside[0] = 0.0
        t0 = time.perf_counter(); eng.run_until_idle(); total = time.perf_counter() - t0
    runs.append({"total_s": total, "inside_gemm_s": inside[0], "host_outside_gemm_s": total - inside[0], "generated_tokens": sum(len(r.tokens) for r in reqs)})
host = float(np.median([r["host_outside_gemm_s"] for r in runs])); gen = runs[0]["generated_tokens"]
acc = b["policies"]["continuous"]["ESTIMATE_accelerator_s"]
res = {"bench": Path(a.bench).name, "runs_MEASURED": runs, "host_outside_gemm_s_median": host, "generated_tokens": gen, "ESTIMATE_accelerator_s_at_the_bench_clock": acc,
       "ESTIMATE_tokens_per_s_accelerator_only": gen / acc, "ESTIMATE_tokens_per_s_if_host_work_is_serialised_with_the_accelerator": gen / (acc + host),
       "ESTIMATE_clock_multiple_at_which_host_time_equals_accelerator_time": acc / host,
       "caveat": "numpy/Python host, unoptimised; timing on a shared laptop (a physical-design run may have been using one core)"}
print(json.dumps({k: v for k, v in res.items() if k != "runs_MEASURED"}, indent=1))
if a.out:
    Path(a.out).write_text(json.dumps(res, indent=1))
