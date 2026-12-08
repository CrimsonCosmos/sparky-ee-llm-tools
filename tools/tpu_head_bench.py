#!/usr/bin/env python
"""Two-stage output layer of BitNet b1.58 (tpu.head) against the float output layer on the same final hidden states: top-token agreement, probability missed by the candidate set, total-variation
distance and weight bytes. Text sets: val (WikiText-2 validation, for choosing parameters), test (WikiText-2 test), code (this repository's Python sources).
usage: python tools/tpu_head_bench.py sweep                      # parameter sweep on val
       python tools/tpu_head_bench.py eval --d D --k K --beta B [--out results.json]      # the chosen parameters on test and code"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tpu import bitnet, config, head, llm  # noqa: E402

SIZES = {"val": 2048, "test": 4096, "code": 2048}
MODEL = config.data_dir() / "bitnet"


def text_of(name: str) -> str:
    if name == "code":
        return "".join(p.read_text() for p in sorted((ROOT / "src" / "sparky").rglob("*.py"))[:60])
    return config.wikitext_text({"val": "validation", "test": "test"}[name])[:SIZES[name] * 30]


def hidden_states(name: str) -> np.ndarray:
    """Final-norm output [positions, D] of the model with int8 attention (cached on disk)."""
    f = config.build_dir("head_states", f"{name}_{SIZES[name]}.npy")
    if f.is_file():
        return np.load(f)

    class Capture(bitnet.BitNet):
        def linear(self, x, nm):
            if nm in self.ternary:
                return super().linear(x, nm)
            self.h = x.astype(np.float32)
            return x[:, :1]

    m = Capture(MODEL, int_attn=True)
    m.group_attn = True
    ids = np.array(llm.tokenizer(MODEL).encode(text_of(name), add_special_tokens=False).ids)[:SIZES[name]]
    assert len(ids) == SIZES[name]
    out = []
    for s in range(0, len(ids), 256):
        m.forward(ids[s:s + 256])
        out.append(m.h)
    h = np.concatenate(out)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, h)
    return h


def metrics(ref: np.ndarray, cand: np.ndarray, logits: np.ndarray) -> dict[str, np.ndarray]:
    """Per position: ref [M, V] float logits; cand/logits [M, k]."""
    r = np.arange(len(ref))
    p = np.exp(llm.log_softmax(ref))
    pc = np.take_along_axis(p, cand, 1)
    q = np.exp(llm.log_softmax(logits))
    miss = 1 - pc.sum(1)
    return {"top1": (cand[r, logits.argmax(1)] == ref.argmax(1)).astype(float), "miss": miss, "tv": 0.5 * (np.abs(q - pc).sum(1) + miss)}


def summary(rows: list[dict]) -> dict:
    a = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    pct = {"top1_pct": a["top1"].mean(), "mean_miss_pct": a["miss"].mean(), "p99_miss_pct": np.percentile(a["miss"], 99), "mean_tv_pct": a["tv"].mean()}
    return {"positions": len(a["top1"]), **{k: 100 * float(v) for k, v in pct.items()}}


def evaluate(heads: dict, name: str, w: np.ndarray, limit: int | None = None) -> dict:
    h = hidden_states(name)[:limit]
    rows: dict = {k: [] for k in heads}
    for s in range(0, len(h), 256):
        x = h[s:s + 256]
        ref = x @ w.T
        for k, hd in heads.items():
            rows[k].append(metrics(ref, *hd(x)))
    return {k: summary(v) for k, v in rows.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sweep", "eval"])
    ap.add_argument("--d", type=int)
    ap.add_argument("--k", type=int)
    ap.add_argument("--beta", type=float)
    ap.add_argument("--n-float", type=int, default=64)
    ap.add_argument("--out")
    a = ap.parse_args()
    w = llm.LazyWeights(MODEL)["model.embed_tokens.weight"].astype(np.float32)
    basis = head.principal_basis(w - w.mean(0))
    int8 = w.size                                                      # bytes of the int8 output layer
    if a.mode == "sweep":
        for d in (1024, 1280, 1536):
            base = head.TwoStageHead(w, head.Params(d, 8192, 0.5, a.n_float), bitnet.exact_igemm, basis)
            heads = {}
            for k in (4096, 8192):
                for beta in (0.5, 1.0):
                    h = head.TwoStageHead.__new__(head.TwoStageHead)
                    h.__dict__.update(base.__dict__)
                    h.p = head.Params(d, k, beta, a.n_float)
                    heads[(k, beta)] = h
            for (k, beta), m in evaluate(heads, "val", w, limit=512).items():
                print(f"d={d} k={k} beta={beta} bytes {int8 / heads[(k, beta)].bytes_per_token()['total']:.2f}x  top1 {m['top1_pct']:.2f}  miss {m['mean_miss_pct']:.3f}  tv {m['mean_tv_pct']:.3f}", flush=True)
        return
    hd = head.TwoStageHead(w, head.Params(a.d, a.k, a.beta, a.n_float), bitnet.exact_igemm, basis)
    b = hd.bytes_per_token()
    res = {"params": hd.p.__dict__, "bytes_per_token": b, "bytes_int8_layer": int8, "bytes_ratio": int8 / b["total"], "sets": {}}
    for name in ("val", "test", "code"):
        res["sets"][name] = evaluate({"two_stage": hd}, name, w)["two_stage"]
        print(name, res["sets"][name], flush=True)
    print("bytes", b, f"{res['bytes_ratio']:.2f}x")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
