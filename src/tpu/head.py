"""Two-stage output layer: a cheap first pass over the whole vocabulary on the ternary core, exact scoring of the best candidates on the host (docs/NEXT_I_OUTPUT_LAYER.md).

Preparation (once, from the output matrix W [V, D]): subtract the mean row (it shifts every logit of a token position equally, so softmax and ranking do not change); take the leading `d` principal
directions and rotate them randomly so every coordinate carries a similar share of the energy (the idea of RaBitQ / rotated product quantisation); store each row as 2-bit signed digits q (-2..1) with
levels 2q+1 and one float scale.
Per token position: (1) core, int8: x -> d rotated coordinates; (2) core, ONE 2-bit pass over all V rows; (3) host: rank by score + beta * |x| / sqrt(D) * (row's approximation error), keep k;
(4) host: int8 scores of the k rows, then float scores of the best `n_float`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tpu import quant


def two_bit_rows(m: np.ndarray, ratios=(0.9, 1.2, 1.5)) -> tuple[np.ndarray, np.ndarray]:
    """Rows -> (digits int8 in -2..1, scale) with m ~ scale * (2*digits + 1); the step (a multiple of the row rms) with the best direction match is kept per row."""
    rms = np.sqrt((m * m).mean(1)) + 1e-12
    best = np.full(len(m), -np.inf)
    digits = np.zeros(m.shape, np.int8)
    scale = np.zeros(len(m), np.float32)
    for r in ratios:
        q = np.clip(np.floor(m / (rms * r)[:, None]), -2, 1)
        lv = 2 * q + 1
        dot, nn = (lv * m).sum(1), (lv * lv).sum(1)
        cos = dot / np.sqrt(nn)
        better = cos > best
        best[better] = cos[better]
        digits[better] = q[better].astype(np.int8)
        scale[better] = (dot / nn)[better]
    return digits, scale


@dataclass(frozen=True)
class Params:
    d: int                  # rotated coordinates read by the first pass
    k: int                  # candidates scored exactly
    beta: float             # weight of the row-error term in the ranking
    n_float: int            # best int8 candidates re-scored in float
    seed: int = 0


class TwoStageHead:
    def __init__(self, w: np.ndarray, p: Params, igemm, basis: np.ndarray | None = None):
        """w [V, D] float32; igemm(xq [M,K] int8, wq [N,K] int8) -> int32 [M,N]; basis: principal directions of the centred w as columns (computed here if not given)."""
        self.p, self.igemm = p, igemm
        w = np.asarray(w, np.float32)
        self.V, self.D = w.shape
        self.mean = w.mean(0)
        self.wc = w - self.mean
        self.w8, self.s8 = quant.quant_rows(self.wc)
        if basis is None:
            basis = principal_basis(self.wc)
        r = np.linalg.qr(np.random.default_rng(p.seed).standard_normal((p.d, p.d)))[0].astype(np.float32)
        t = basis[:, :p.d] @ r                                           # [D, d]: orthonormal columns
        self.t8, self.st = quant.quant_rows(t.T)                         # [d, D], one scale per coordinate
        rows = self.wc @ t
        self.digits, self.scale = two_bit_rows(rows)
        lost = np.maximum((self.wc ** 2).sum(1) - (rows ** 2).sum(1), 0)
        self.err = np.sqrt(lost + ((self.scale[:, None] * (2 * self.digits + 1) - rows) ** 2).sum(1)).astype(np.float32)

    def coarse_scores(self, x: np.ndarray) -> np.ndarray:
        """Ranking scores [M, V] for x [M, D]."""
        xq, sx = quant.quant_rows(x)
        xr = self.igemm(xq, self.t8).astype(np.float32) * sx[:, None] * self.st[None, :]
        rq, sr = quant.quant_rows(xr)
        acc = self.igemm(rq, self.digits)
        lv = 2 * acc + rq.astype(np.int32).sum(1, keepdims=True)          # product with the levels 2q+1
        s = lv.astype(np.float32) * sr[:, None] * self.scale[None, :]
        return s + self.p.beta / np.sqrt(self.D) * np.linalg.norm(x, axis=1)[:, None] * self.err[None, :]

    def __call__(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Candidate token ids [M, k] and their logits (up to one constant per row)."""
        s = self.coarse_scores(x)
        cand = np.argpartition(-s, self.p.k - 1, axis=1)[:, :self.p.k]
        xq, sx = quant.quant_rows(x)
        out = np.empty(cand.shape, np.float32)
        for i, c in enumerate(cand):                                    # host: candidate rows only
            acc = self.w8[c].astype(np.float32) @ xq[i].astype(np.float32)       # host float32 (rounds above 2^24: parts in 10^7)
            l = acc * sx[i] * self.s8[c]
            top = np.argpartition(-l, self.p.n_float - 1)[:self.p.n_float]
            l[top] = self.wc[c[top]] @ x[i]
            out[i] = l
        return cand, out

    def bytes_per_token(self) -> dict[str, int]:
        """Weight bytes read per token position: rotation (int8), first pass (2 bit), candidate rows (int8 on the host) and float rows (2 bytes per element, the checkpoint's bf16)."""
        p = self.p
        parts = {"rotation": p.d * self.D, "first_pass": self.V * p.d // 4, "candidates_int8": p.k * self.D, "candidates_float": 2 * p.n_float * self.D}
        parts["total"] = sum(parts.values())
        return parts


def principal_basis(wc: np.ndarray) -> np.ndarray:
    _, e = np.linalg.eigh((wc.T @ wc).astype(np.float64))
    return e[:, ::-1].astype(np.float32)
