"""BitNet b1.58 (microsoft/bitnet-b1.58-2B-4T, "autobitlinear" offline checkpoint) in numpy on top of the Llama forward pass.

A block linear layer is: x -> int8 per row (s = 127 / max|x|), integer product with the ternary matrix, / s, * weight_scale (Transformers' AutoBitLinear; its BitLinear class, not used by this checkpoint, divides instead). That integer product is exactly what the ternary core (v22) computes, so it
goes through the overridable `igemm(xq, wq)` hook (project convention: int8 [M, K] and [N, K] -> int32 [M, N] = xq @ wq.T). Attention and the tied output layer are float32 by default, as in Hugging Face
Transformers; `int_attn` / `int_head` make them int8 products through the same hook (attention scheme of tpu.quant), which is what the matrix unit runs. tests/test_tpu_bitnet.py compares this file with
Transformers' own modules. Packed format (transformers/integrations/bitnet.py): a matrix [out, in] is stored as uint8 [out/4, in]; bits 2i..2i+1 of packed row r hold row r + i * out/4, value + 1."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from tpu import llm, quant

BLOCK = (".q_proj.weight", ".k_proj.weight", ".v_proj.weight", ".o_proj.weight", ".gate_proj.weight", ".up_proj.weight", ".down_proj.weight")


def unpack_ternary(packed: np.ndarray) -> np.ndarray:
    """uint8 [out/4, in] -> int8 [out, in] with values -1, 0, 1."""
    out = np.concatenate([((packed >> (2 * i)) & 3).astype(np.int8) - 1 for i in range(4)], axis=0)
    if out.max(initial=0) > 1:
        raise ValueError("packed value 3 found: not a ternary checkpoint")
    return out


def quantize_rows(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row int8 quantisation: returns (xq, s) with x ~ xq / s."""
    s = np.float32(127.0) / np.maximum(np.abs(x).max(-1, keepdims=True), np.float32(1e-5))
    return np.clip(np.rint(x * s), -128, 127).astype(np.int8), s


def exact_igemm(xq: np.ndarray, wq: np.ndarray) -> np.ndarray:
    """quant.igemm_reference through BLAS: float32 when every partial sum is below 2^24, else float64; exact either way."""
    bound = int(np.abs(xq.astype(np.int16)).max(initial=0)) * int(np.abs(wq.astype(np.int16)).max(initial=0)) * xq.shape[1]
    t = np.float32 if bound < 1 << 24 else np.float64
    return (xq.astype(t) @ wq.astype(t).T).astype(np.int32)


class BitNet(llm.Llama):
    kv_int8 = True                                               # one scale per cached token, so the cache can be appended to

    def __init__(self, model_dir: str | Path, igemm=exact_igemm, int_attn: bool = False, int_head: bool = False):
        super().__init__(model_dir)
        self.igemm, self.int_attn, self.int_head = igemm, int_attn, int_head
        self.log: list = []                                      # filled by the tpu.quant attention products
        self._head = None
        self.two_stage = None                                    # a tpu.head.TwoStageHead replaces the output layer; tokens outside its candidates get probability 0
        d = Path(model_dir)
        buf = np.memmap(d / "model.safetensors", dtype=np.uint8, mode="r")
        n = int.from_bytes(bytes(buf[:8]), "little")
        import json
        header = json.loads(bytes(buf[8:8 + n]))
        self.ternary: dict[str, np.ndarray] = {}                     # name -> int8 [out, in]
        for name, meta in header.items():
            if name.endswith(BLOCK):
                if meta["dtype"] != "U8":
                    raise ValueError(f"{name}: expected packed uint8, got {meta['dtype']}")
                s, e = meta["data_offsets"]
                self.ternary[name] = unpack_ternary(np.array(buf[8 + n + s:8 + n + e]).reshape(meta["shape"]))

    def linear(self, x: np.ndarray, name: str) -> np.ndarray:
        if name not in self.ternary:                                 # the output layer (tied embedding)
            if self.two_stage is not None:
                cand, logits = self.two_stage(x.astype(np.float32))
                out = np.full((len(x), self.cfg.vocab), -1e30, np.float32)
                np.put_along_axis(out, cand, logits, 1)
                return out
            if not self.int_head:
                return x @ self.w[name].T
            if self._head is None:
                self._head = quant.quant_rows(self.w[name])
            wq, sw = self._head
            xq, sx = quant.quant_rows(x.astype(np.float32))
            return self.igemm(xq, wq).astype(np.float32) * sx[:, None] * sw[None, :]
        xq, s = quantize_rows(x.astype(np.float32))
        return self.igemm(xq, self.ternary[name]).astype(np.float32) / s * self.w[name + "_scale"][0]

    def attn_qk(self, q, k):
        return quant.QuantLlama.attn_qk(self, q, k) if self.int_attn else super().attn_qk(q, k)

    def attn_pv(self, p, v):
        return quant.QuantLlama.attn_pv(self, p, v) if self.int_attn else super().attn_pv(p, v)

    def attn_out(self, x: np.ndarray, prefix: str) -> np.ndarray:
        return llm.rmsnorm(x, self.w[prefix + "self_attn.attn_sub_norm.weight"], self.cfg.eps)

    def mlp_hidden(self, g: np.ndarray, u: np.ndarray, prefix: str) -> np.ndarray:
        h = np.maximum(g, 0) ** 2 * u
        return llm.rmsnorm(h, self.w[prefix + "mlp.ffn_sub_norm.weight"], self.cfg.eps)
