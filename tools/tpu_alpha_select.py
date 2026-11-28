"""Choose the SmoothQuant alpha (and K-group size) on HELD-OUT validation text (disjoint from the calibration tokens), then report test-set perplexity for every setting.
The integer path uses tpu.exact (float32 BLAS, exact by construction); the RTL is checked bit-exactly against numpy integers in co-simulation. Selection uses ONLY the held-out column.
usage: [TPU_MODEL_DIR=...] python tools/tpu_alpha_select.py <n_tokens> <alphas...> [--group G ...] [--out results.json]"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tpu import config, exact, llm, quant

HELD_OUT_OFFSET_CHARS = 200000          # start of the held-out text inside the validation split; the calibration text is the first quant.CALIB_CHARS characters

ap = argparse.ArgumentParser()
ap.add_argument("n", type=int); ap.add_argument("alphas", type=float, nargs="+"); ap.add_argument("--group", type=int, nargs="*", default=[0], help="K-group columns (0 = none), several allowed")
ap.add_argument("--kv-int8", action="store_true", help="int8 KV cache with one scale per cached token")
ap.add_argument("--out")
a = ap.parse_args()
D = str(config.model_dir())
n = a.n
tk = llm.tokenizer(D)
val_text = config.wikitext_text("validation")
assert HELD_OUT_OFFSET_CHARS >= quant.CALIB_CHARS
held = np.array(tk.encode(val_text[HELD_OUT_OFFSET_CHARS:HELD_OUT_OFFSET_CHARS + max(60000, n * 30)]).ids)[:n]
test = np.array(tk.encode(config.wikitext_text("test")[:max(60000, n * 30)]).ids)[:n]
base = llm.Llama(D)
stats = quant.load_calibration_stats(D)
t0 = time.time()
pf_h, pf_t = llm.perplexity(base, held, 256), llm.perplexity(base, test, 256)
print(f"float32: held-out val {pf_h:.3f}, test {pf_t:.3f} ({len(held)}/{len(test)} tokens) [{time.time() - t0:.0f} s]", flush=True)
res = {"model": Path(D).name, "tokens_held_out": len(held), "tokens_test": len(test), "window": 256, "calibration_tokens": quant.CALIB_TOKENS, "integer_path": "tpu.exact (exact int32 via float32 BLAS)", "kv_int8": a.kv_int8,
       "ppl_float32": {"held_out": pf_h, "test": pf_t}, "settings": []}


def save():
    if a.out:
        best = min(res["settings"], key=lambda s: s["ppl_held_out"])
        res["selected_on_held_out"] = best
        Path(a.out).write_text(json.dumps(res, indent=1))


for g in a.group:
    for al in a.alphas:
        t0 = time.time()
        q = quant.QuantLlama(D, igemm=exact.igemm, igemm_groups=exact.igemm_groups); q.w = quant.SmoothWeights(base.w, base.cfg, stats, al); q.group_cols = g; q.kv_int8 = a.kv_int8
        ph, pt = llm.perplexity(q, held, 256), llm.perplexity(q, test, 256)
        res["settings"].append({"group_cols": g, "alpha": al, "ppl_held_out": ph, "ppl_test": pt, "held_out_pct": 100 * (ph / pf_h - 1), "test_pct": 100 * (pt / pf_t - 1)})
        print(f"group {g} alpha {al}: held-out val {ph:.3f} ({100 * (ph / pf_h - 1):+.2f} %)   test {pt:.3f} ({100 * (pt / pf_t - 1):+.2f} %) [{time.time() - t0:.0f} s]", flush=True)
        save()
if a.out:
    b = res["selected_on_held_out"]
    print(f"selected on held-out: group {b['group_cols']} alpha {b['alpha']} -> test {b['test_pct']:+.2f} %")
