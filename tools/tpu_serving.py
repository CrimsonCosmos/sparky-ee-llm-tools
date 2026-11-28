"""Serving engine on the simulated TPU: benchmark (continuous vs static batching, against a CPU reference) or an OpenAI-style server on localhost.
Accelerator time is SIMULATED cycles at an ASSUMED clock; energy is that time times an ASSUMED power. Both are required inputs with their source printed; host work is not in either.
usage: [TPU_MODEL_DIR=...] python tools/tpu_serving.py bench --backend rtl --clock-mhz C --power-w P --power-source "..." [--requests 24 --max-batch 8 --out f.json]
       [TPU_MODEL_DIR=...] python tools/tpu_serving.py serve --backend rtl|exact [--port 8000]"""
import argparse, json, platform, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tpu import cluster, config, exact, llm, quant, rtl, serving

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["bench", "serve"]); ap.add_argument("--backend", choices=["rtl", "exact"], default="rtl")
ap.add_argument("--version", default="v10"); ap.add_argument("--n", type=int, default=16); ap.add_argument("--cores", type=int, default=1)
ap.add_argument("--max-batch", type=int, default=8); ap.add_argument("--pages", type=int, default=64); ap.add_argument("--page-tokens", type=int, default=16)
ap.add_argument("--requests", type=int, default=24); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--prompt-tokens", default="4:48", help="uniform range of prompt lengths"); ap.add_argument("--new-tokens", default="2:32", help="uniform range of generated tokens")
ap.add_argument("--group-cols", type=int, default=quant.DEFAULT_GROUP_COLS); ap.add_argument("--alpha", type=float, default=None)
ap.add_argument("--clock-mhz", type=float); ap.add_argument("--power-w", type=float); ap.add_argument("--power-source", help="where the power number comes from")
ap.add_argument("--port", type=int, default=8000); ap.add_argument("--out")
a = ap.parse_args()
if a.mode == "bench" and (a.clock_mhz is None or a.power_w is None or not a.power_source):
    ap.error("bench needs --clock-mhz, --power-w and --power-source: there are no default clock or power figures")
D = str(config.model_dir())
cfg = llm.Config.load(Path(D) / "config.json")
tk = llm.tokenizer(D)
alpha = a.alpha if a.alpha is not None else quant.default_alpha(a.group_cols)
weights = quant.load_smooth(D, alpha)
ktmax = max(96, -(-max(cfg.hidden, cfg.inter) // a.n) + 8)


def make_engine(static=False):
    if a.backend == "rtl":
        exe = (rtl.build_harness(a.version, a.n, 64, ktmax, config.build_dir(f"{a.version}_n{a.n}_k{ktmax}")) if a.cores == 1
               else rtl.build_multi(a.version, a.n, 64, ktmax, a.cores, config.build_dir(f"{a.version}_n{a.n}_k{ktmax}_c{a.cores}")))
        be = cluster.RtlBackend(rtl.Sim(exe, 64, n=a.n))
        m = serving.ServingLlama(D, igemm=be.igemm, igemm_groups=be.igemm_groups)
        cycles = lambda: be.cycles
    else:
        be = None
        m = serving.ServingLlama(D, igemm=exact.igemm, igemm_groups=exact.igemm_groups)
        cycles = lambda: 0
    m.w = weights; m.group_cols = a.group_cols
    return serving.Engine(m, serving.PagedKV(cfg, a.pages, a.page_tokens), a.max_batch, cycles, static_batching=static), be


if a.mode == "serve":
    eng, be = make_engine()
    info = {"matrix_unit": f"RTL simulation {a.version} N={a.n} x{a.cores}" if be else "software (tpu.exact)", "note": "greedy only; host float work on the CPU"}
    server, stop = serving.make_server(eng, tk, Path(D).name, a.port, info)
    print(f"serving {Path(D).name} on http://127.0.0.1:{server.server_address[1]}/v1/completions  ({info['matrix_unit']})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        stop.set()
    sys.exit(0)

rng = np.random.default_rng(a.seed)
text = np.array(tk.encode(config.wikitext_text("test")[:200000]).ids)
lo, hi = (int(v) for v in a.prompt_tokens.split(":")); nlo, nhi = (int(v) for v in a.new_tokens.split(":"))
spec = []
for i in range(a.requests):
    plen, new = int(rng.integers(lo, hi + 1)), int(rng.integers(nlo, nhi + 1))
    s = int(rng.integers(0, len(text) - plen))
    spec.append((text[s:s + plen], new))
hz = a.clock_mhz * 1e6
res = {"model": Path(D).name, "backend": a.backend, "version": a.version, "N": a.n, "cores": a.cores, "requests": a.requests, "max_batch": a.max_batch,
       "kv": {"pages": a.pages, "page_tokens": a.page_tokens}, "prompt_tokens_range": a.prompt_tokens, "new_tokens_range": a.new_tokens, "seed": a.seed, "group_cols": a.group_cols, "alpha": alpha,
       "ASSUMED_clock_mhz": a.clock_mhz, "ASSUMED_power_w": a.power_w, "power_source": a.power_source, "policies": {}}
outputs = {}
for name, static in (("continuous", False), ("static", True)):
    eng, be = make_engine(static)
    reqs = [eng.submit(serving.Request(p, n)) for p, n in spec]
    t0 = time.time(); eng.run_until_idle(); wall = time.time() - t0
    assert all(r.finish_reason for r in reqs), [r.error for r in reqs if r.error]
    st = eng.stats
    cyc = st["prefill_cycles"] + st["decode_cycles"]
    generated = sum(len(r.tokens) for r in reqs)
    outputs[name] = [r.tokens for r in reqs]
    res["kv"]["bytes_per_page"] = eng.pool.bytes_per_page
    res["policies"][name] = {"decode_steps": st["decode_steps"], "mean_decode_batch": float(np.mean(st["batch_sizes"])), "max_pages_in_use": st["max_pages_in_use"], "generated_tokens": generated,
                             "prompt_tokens": st["prefill_tokens"], "prefill_cycles": st["prefill_cycles"], "decode_cycles": st["decode_cycles"], "simulation_wall_s": wall,
                             **({"gemms": be.calls, "gemms_mismatching": be.mismatches, "ESTIMATE_accelerator_s": cyc / hz, "ESTIMATE_generated_tokens_per_s": generated / (cyc / hz),
                                 "ESTIMATE_energy_j": a.power_w * cyc / hz, "ESTIMATE_j_per_generated_token": a.power_w * cyc / hz / generated} if be else {})}
    print(name, json.dumps(res["policies"][name]), flush=True)
    if be:
        be.sim.close()
res["both_policies_same_tokens"] = outputs["continuous"] == outputs["static"]


class _FloatSeq:
    """Unpaged float32 cache with the interface the engine needs (CPU reference)."""

    def __init__(self):
        self.k = [np.zeros((0, cfg.kv_heads, cfg.head_dim), np.float32) for _ in range(cfg.layers)]; self.v = [x.copy() for x in self.k]
        self.length = [0] * cfg.layers

    def release(self):
        pass


class _FloatLlama(llm.Llama):
    def kv_extend(self, seq, layer, k, v):
        seq.k[layer] = np.concatenate([seq.k[layer], k]); seq.v[layer] = np.concatenate([seq.v[layer], v]); seq.length[layer] += len(k)
        return seq.k[layer], seq.v[layer]


class _FloatPool:
    total, free, bytes_per_page = 1 << 30, [], 0

    def pages_for(self, t):
        return 0

    def reserve(self, t):
        return _FloatSeq()


fm = _FloatLlama(D)
fm.w = llm.load_safetensors(Path(D) / "model.safetensors")                 # eager float32 weights: no per-call conversion in the CPU timing
ce = serving.Engine(fm, _FloatPool(), a.max_batch)
reqs = [ce.submit(serving.Request(p, n)) for p, n in spec]
t0 = time.time(); ce.run_until_idle(); wall = time.time() - t0
gen = sum(len(r.tokens) for r in reqs)
res["cpu_reference_float32_numpy"] = {"machine": f"{platform.machine()} {platform.system()}", "wall_s_MEASURED": wall, "generated_tokens": gen, "generated_tokens_per_s_MEASURED": gen / wall,
                                      "same_tokens_as_int8_engine_fraction": float(np.mean([x == y for r, o in zip(reqs, outputs["continuous"]) for x, y in zip(r.tokens, o)])),
                                      "note": "numpy with the platform BLAS, attention looped per sequence in Python; not an optimised CPU server. llama.cpp: NOT RUN"}
res["comparison_caveat"] = "accelerator figures are simulated cycles at an assumed clock and EXCLUDE all host work (norms, rope, softmax, scales); the CPU figure is measured wall time of everything. Not a like-for-like speed comparison."
print("cpu", json.dumps(res["cpu_reference_float32_numpy"]))
if a.out:
    Path(a.out).write_text(json.dumps(res, indent=1))
