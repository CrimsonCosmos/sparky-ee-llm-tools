#!/usr/bin/env python
"""Perplexity of BitNet b1.58 with int8 attention and/or int8 output layer against float32 attention and output (the Transformers behaviour), on the same WikiText-2 test tokens. The block layers are
ternary in every variant. usage: python tools/tpu_bitnet_quality.py [--tokens 4096] [--window 256] [--out results.json]"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tpu import bitnet, config, llm  # noqa: E402


def window_nll(model, ids: np.ndarray, window: int) -> np.ndarray:
    out = []
    for s in range(0, len(ids) - 1, window):
        chunk = ids[s:s + window + 1]
        lp = llm.log_softmax(model.forward(chunk[:-1]))
        out.append(-float(lp[np.arange(len(chunk) - 1), chunk[1:]].sum()))
    return np.array(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--model", default=str(config.data_dir() / "bitnet"))
    ap.add_argument("--out")
    a = ap.parse_args()
    ids = np.array(llm.tokenizer(a.model).encode(config.wikitext_text("test")[:a.tokens * 30]).ids)[:a.tokens + 1]
    n = len(ids) - 1
    res = {"model": "bitnet-b1.58-2B-4T", "text": "wikitext-2 test", "tokens": n, "window": a.window, "variants": {}}
    base = None
    for name, kw in [("float_attn_float_head", {}), ("int8_attn", {"int_attn": True}), ("int8_head", {"int_head": True}), ("int8_attn_int8_head", {"int_attn": True, "int_head": True})]:
        t0 = time.time()
        m = bitnet.BitNet(a.model, **kw)
        m.group_attn = True
        nll = window_nll(m, ids, a.window)
        base = nll if base is None else base
        d = (nll - base) / a.window                                 # paired per-window difference in nats per token
        res["variants"][name] = {"ppl": float(np.exp(nll.sum() / n)), "change_pct": float(100 * (np.exp((nll - base).sum() / n) - 1)),
                                 "change_pct_standard_error": float(100 * d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None, "seconds": round(time.time() - t0)}
        print(name, res["variants"][name], flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
