"""W8A8 quantisation of the Llama forward pass. Weights: symmetric int8, one scale per output channel. Activations: symmetric int8, one dynamic scale per row (token). Every matrix product becomes
`igemm(Xq [M,K] int8, Wq [N,K] int8) -> int32 [M,N]` followed by a float rescale on the host; `igemm` is the single point the TPU replaces. Attention products use the same scheme: keys/values are quantised
per cache row/column, scores and probabilities per row."""
from __future__ import annotations

from collections.abc import MutableMapping
from pathlib import Path

import numpy as np

from .llm import Llama

QMAX = 127


def quant_rows(x: np.ndarray, clip_q: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric int8: returns (int8 [M,K], float32 scale [M]). `clip_q` (optional): the scale covers that quantile of |x| instead of the maximum (values beyond it saturate)."""
    s = (np.abs(x).max(axis=-1) if clip_q is None else np.quantile(np.abs(x), clip_q, axis=-1)) / QMAX
    s = np.where(s == 0, 1.0, s).astype(np.float32)
    q = np.clip(np.rint(x / s[..., None]), -QMAX, QMAX).astype(np.int8)
    return q, s


def quant_rows_mse(w: np.ndarray, ratios=(1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7)) -> tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric int8 with the clipping ratio (of absmax) that minimises the row's squared quantisation error."""
    amax = np.abs(w).max(axis=-1)
    best_err = np.full(w.shape[0], np.inf); best_s = None
    for r in ratios:
        s = np.where(amax == 0, 1.0, amax * r / QMAX).astype(np.float32)
        err = ((np.clip(np.rint(w / s[:, None]), -QMAX, QMAX) * s[:, None] - w) ** 2).sum(axis=-1)
        if best_s is None:
            best_s = s.copy()
        m = err < best_err
        best_err = np.where(m, err, best_err); best_s = np.where(m, s, best_s)
    q = np.clip(np.rint(w / best_s[:, None]), -QMAX, QMAX).astype(np.int8)
    return q, best_s.astype(np.float32)


def quant_rows_grouped(x: np.ndarray, g: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-row, per-K-group symmetric int8: returns (int8 [M,K], float32 scales [M, groups])."""
    K = x.shape[-1]
    q = np.empty(x.shape, np.int8); ss = []
    for k0 in range(0, K, g):
        qq, s = quant_rows(x[..., k0:k0 + g]); q[..., k0:k0 + g] = qq; ss.append(s)
    return q, np.stack(ss, axis=-1)


def igemm_groups_reference(xq: np.ndarray, wq: np.ndarray, group_cols: int) -> np.ndarray:
    """One exact int32 partial sum per group of `group_cols` K columns: [groups, M, N] (the contract of the v9 core)."""
    K = xq.shape[1]
    return np.stack([xq[:, k0:k0 + group_cols].astype(np.int32) @ wq[:, k0:k0 + group_cols].astype(np.int32).T for k0 in range(0, K, group_cols)])


def igemm_reference(xq: np.ndarray, wq: np.ndarray) -> np.ndarray:
    """int8 x int8 -> int32 with exact integer arithmetic (the specification every backend must match bit for bit)."""
    return (xq.astype(np.int32) @ wq.astype(np.int32).T)


class QuantLlama(Llama):
    def __init__(self, model_dir, igemm=igemm_reference, igemm_groups=igemm_groups_reference):
        super().__init__(model_dir)
        self.igemm = igemm
        self.igemm_groups = igemm_groups                          # (xq, wq, group_cols) -> int32 [groups, M, N]
        self.kv_int8 = False                                      # values stored as int8 with ONE scale per cached token (appendable); see attn_pv
        self.group_cols = 0                                       # 0: one scale pair per GEMM; >0: K-group quantisation of the big linears (activations and weights)
        self._wq: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.act_clip: float | None = None                      # activation scale quantile (None = absmax)
        self.w_mse = False                                      # per-output-channel weight scale chosen to minimise squared error instead of absmax
        self._nrows: dict[str, int] = {}
        self.log: list[tuple[str, int, int, int]] = []          # (name, M, K, N) of every GEMM issued

    def _quant_weight(self, w):
        return quant_rows_mse(w) if self.w_mse else quant_rows(w)          # per output channel = per row of [out, in]

    def qweight(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        if name not in self._wq:
            self._wq[name] = self._quant_weight(self.w[name])
        return self._wq[name]

    def _gemm_scaled(self, x, name, wq, sw, grouped: bool) -> np.ndarray:
        """Quantise the activations, run the integer GEMM (the unit the TPU replaces) and apply both scales."""
        self.log.append((name, x.shape[0], x.shape[1], wq.shape[0]))
        if grouped:
            xq, sx = quant_rows_grouped(x, self.group_cols)
            parts = self.igemm_groups(xq, wq, self.group_cols).astype(np.float32)      # [groups, M, N]
            return np.einsum("gmn,mg,ng->mn", parts, sx, sw, optimize=True).astype(np.float32)
        xq, sx = quant_rows(x, self.act_clip)
        return (self.igemm(xq, wq).astype(np.float32) * sx[:, None]) * sw[None, :]

    def linear(self, x, name):
        if self.group_cols and x.shape[1] > self.group_cols:
            key = (name, self.group_cols)
            if key not in self._wq:
                self._wq[key] = quant_rows_grouped(self.w[name], self.group_cols)     # wq [N,K] int8, sw [N, groups]
            return self._gemm_scaled(x, name, *self._wq[key], True)
        return self._gemm_scaled(x, name, *self.qweight(name), False)

    fuse = True                                                 # fuse projections sharing an input into one GEMM (bit-identical: scales are per output channel)

    def linear_multi(self, x, names):
        """Fused projections: one GEMM over the concatenated output channels. The int8 weight is assembled from the per-matrix quantisations (scales are per output channel, so this is bit-identical
        to quantising the concatenated float matrix, which is never materialised)."""
        if not self.fuse or len(names) == 1:
            return [self.linear(x, n) for n in names]
        grouped = bool(self.group_cols) and x.shape[1] > self.group_cols
        key = ("fused:" + "|".join(names), self.group_cols if grouped else 0)
        if key not in self._wq:
            parts = [quant_rows_grouped(self.w[n], self.group_cols) if grouped else self._quant_weight(self.w[n]) for n in names]
            self._wq[key] = (np.concatenate([p[0] for p in parts], axis=0), np.concatenate([p[1] for p in parts], axis=0))
        wq, sw = self._wq[key]
        y = self._gemm_scaled(x, key[0], wq, sw, grouped)
        cuts = np.cumsum([self._rows(n) for n in names])[:-1]
        return np.split(y, cuts, axis=1)

    def _rows(self, name: str) -> int:
        if name not in self._nrows:
            self._nrows[name] = int(self.w[name].shape[0])
        return self._nrows[name]

    def attn_qk(self, q, k):                                   # [T,hd] x [S,hd]^T: K rows are the "weights" (N = S)
        qq, sq = quant_rows(q)
        kq, sk = quant_rows(k)
        self.log.append(("qk", q.shape[0], q.shape[1], k.shape[0]))
        return (self.igemm(qq, kq).astype(np.float32) * sq[:, None]) * sk[None, :]

    def attn_pv(self, p, v):                                   # [T,S] x [S,hd]: contraction over S, so V^T [hd,S] is the weight; scale per hd column
        if self.kv_int8:
            # int8 KV cache: a value row is quantised once, when its token is cached, with its own scale (a per-COLUMN scale would change whenever a token is appended). The token scale is a
            # factor of position s only, so it moves onto the probabilities: sum_s p[t,s] sv[s] vq[s,d] = sum_s (p[t,s] sv[s]) vq[s,d]. Same GEMM on the matrix unit. Keys are already per token.
            vq, sv = quant_rows(v)
            pq, sp = quant_rows(p * sv[None, :])
            self.log.append(("pv", p.shape[0], p.shape[1], v.shape[1]))
            return self.igemm(pq, np.ascontiguousarray(vq.T)).astype(np.float32) * sp[:, None]
        pq, sp = quant_rows(p)
        sv = np.abs(v).max(axis=0) / QMAX
        sv = np.where(sv == 0, 1.0, sv).astype(np.float32)
        vq = np.clip(np.rint(v / sv[None, :]), -QMAX, QMAX).astype(np.int8)
        self.log.append(("pv", p.shape[0], p.shape[1], v.shape[1]))
        return (self.igemm(pq, np.ascontiguousarray(vq.T)).astype(np.float32) * sp[:, None]) * sv[None, :]


def calibration_stats(model: Llama, calib_ids: np.ndarray, window: int = 256) -> dict[str, np.ndarray]:
    """max |input| per input channel of every linear layer, from float32 runs over `calib_ids` (independent of alpha)."""
    stats: dict[str, np.ndarray] = {}
    rec = Llama.__new__(Llama)
    rec.__dict__.update(model.__dict__)
    orig = Llama.linear.__get__(rec)

    def hook(x, name):
        stats[name] = np.maximum(stats.get(name, 0.0), np.abs(x).max(axis=0))
        return orig(x, name)
    rec.linear = hook
    for s in range(0, len(calib_ids) - 1, window):
        rec.forward(calib_ids[s:s + window])
    return stats


class SmoothWeights(MutableMapping):
    """SmoothQuant (Xiao et al.) as a VIEW over the original weights: per-input-channel factors s_j = max|x_j|^alpha / max|W_:j|^(1-alpha) are folded into existing parameters, so the network
    function is unchanged in exact arithmetic and the hardware needs nothing new: the factor of q/k/v is folded into input_layernorm, of gate/up into post_attention_layernorm, of down_proj
    into up_proj's output rows. Not applied to o_proj (its input channels are tied across grouped heads, so no exact fold) or to the lm_head. Only the factor vectors are stored; a folded
    tensor is computed when asked for. `stats` come from `calibration_stats` on text DISJOINT from the evaluation text."""

    def __init__(self, base, cfg, stats: dict[str, np.ndarray], alpha: float):
        self.base, self.cfg, self.stats, self.alpha = base, cfg, stats, alpha
        self._f: dict[tuple[str, int], np.ndarray] = {}
        self._over: dict[str, np.ndarray] = {}
        self._kept: dict[str, np.ndarray] = {}

    def factor(self, kind: str, layer: int) -> np.ndarray:
        """kind: 'qkv' | 'gu' | 'down'."""
        if (kind, layer) not in self._f:
            p = f"model.layers.{layer}."
            names = {"qkv": [p + f"self_attn.{n}_proj.weight" for n in ("q", "k", "v")], "gu": [p + f"mlp.{n}_proj.weight" for n in ("gate", "up")], "down": [p + "mlp.down_proj.weight"]}[kind]
            act = self.stats[names[0]]
            wmax = np.maximum.reduce([np.abs(self.base[n]).max(axis=0) for n in names])
            s = (np.maximum(act, 1e-5) ** self.alpha) / (np.maximum(wmax, 1e-5) ** (1 - self.alpha))
            self._f[(kind, layer)] = np.maximum(s, 1e-5).astype(np.float32)
        return self._f[(kind, layer)]

    def __getitem__(self, name: str) -> np.ndarray:
        if name in self._over:
            return self._over[name]
        if name in self._kept:
            return self._kept[name]
        w = self.base[name]
        parts = name.split(".")
        if name.startswith("model.layers."):
            L, rest = int(parts[2]), ".".join(parts[3:])
            if rest == "input_layernorm.weight":
                w = w / self.factor("qkv", L)
            elif rest in ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"):
                w = w * self.factor("qkv", L)[None, :]
            elif rest == "post_attention_layernorm.weight":
                w = w / self.factor("gu", L)
            elif rest == "mlp.gate_proj.weight":
                w = w * self.factor("gu", L)[None, :]
            elif rest == "mlp.up_proj.weight":
                w = (w * self.factor("gu", L)[None, :]) / self.factor("down", L)[:, None]      # u' = u / s  (rows of up_proj)
            elif rest == "mlp.down_proj.weight":
                w = w * self.factor("down", L)[None, :]
        if w.ndim == 1:
            self._kept[name] = w
        return w

    def __setitem__(self, name, value):
        self._over[name] = value

    def __delitem__(self, name):
        del self._over[name]

    def __contains__(self, name):
        return name in self._over or name in self.base

    def __iter__(self):
        return iter({**dict.fromkeys(self.base), **dict.fromkeys(self._over)})

    def __len__(self):
        return len(set(self.base) | set(self._over))


def smooth_weights(model: Llama, calib_ids: np.ndarray, alpha: float = 0.5, window: int = 256) -> dict[str, np.ndarray]:
    """Eager version: a materialised dict of the SmoothQuant-folded weights (small models only; large models use SmoothWeights)."""
    view = SmoothWeights(model.w, model.cfg, calibration_stats(model, calib_ids, window), alpha)
    return {k: np.array(view[k]) for k in view}


DEFAULT_ALPHA = 0.6        # chosen on HELD-OUT validation text (tools/tpu_alpha_select.py: 0.4 +4.51 %, 0.5 +2.00 %, 0.6 +1.17 %, 0.7 +2.63 %); test-set result reported separately


DEFAULT_GROUP_COLS = 160      # recommended K-group size (10 tiles at N=16): 135M +0.82 %/+0.91 % (alpha 0.6/0.7), 360M +1.16 % (alpha 0.7) test perplexity; costs no array cycles, only more partial-sum vectors
DEFAULT_ALPHA_GROUPED = 0.7   # with K-group quantisation (288 columns) the held-out optimum moves: 0.5 +1.77 %, 0.6 +1.11 %, 0.7 +0.75 %, 0.8 +0.83 %, 0.9 +1.83 % (results/tpu/alpha_select_group288_*.txt)


def default_alpha(group_cols: int = 0) -> float:
    return DEFAULT_ALPHA_GROUPED if group_cols else DEFAULT_ALPHA


CALIB_CHARS, CALIB_TOKENS = 60000, 1537          # calibration text: the first CALIB_TOKENS tokens of the first CALIB_CHARS characters of the validation split


def load_calibration_stats(model_dir, calib_text_file=None) -> dict[str, np.ndarray]:
    """Calibration statistics, computed once per model and cached next to it (calib_stats.npz)."""
    from . import config, llm
    f = Path(model_dir) / "calib_stats.npz"
    if f.exists():
        return dict(np.load(f))
    tk = llm.tokenizer(model_dir)
    calib = np.array(tk.encode(open(calib_text_file or config.wikitext("validation"), encoding="utf-8").read()[:CALIB_CHARS]).ids)[:CALIB_TOKENS]
    stats = calibration_stats(llm.Llama(model_dir), calib)
    np.savez(f, **stats)
    return stats


def load_smooth(model_dir, alpha: float = DEFAULT_ALPHA, calib_text_file=None) -> SmoothWeights:
    """SmoothQuant-folded weights for `alpha` as a lazy view (see SmoothWeights)."""
    from . import llm
    base = llm.Llama(model_dir)
    return SmoothWeights(base.w, base.cfg, load_calibration_stats(model_dir, calib_text_file), alpha)
