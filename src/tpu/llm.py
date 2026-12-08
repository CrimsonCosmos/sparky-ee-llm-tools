"""Float32 numpy Llama-family forward pass (SmolLM2-135M shapes come from config.json) with every matrix product routed through overridable hooks, so the same model can run its GEMMs on the TPU.

Layout: weights are stored [out_features, in_features] as in the checkpoint; `linear(x, name)` computes x @ W.T. Attention products go through `attn_qk` / `attn_pv`. Everything else (RMSNorm, RoPE, softmax, SiLU,
residual adds) is host float32 arithmetic."""
from __future__ import annotations

import json
from collections.abc import MutableMapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def bf16_to_f32(raw: np.ndarray) -> np.ndarray:
    """bfloat16 stored as uint16 -> float32 (bf16 is the top half of a float32)."""
    return (raw.astype(np.uint32) << 16).view(np.float32)


def tensor_to_f32(raw: np.ndarray, dtype: str, shape) -> np.ndarray:
    if dtype == "BF16":
        arr = bf16_to_f32(np.frombuffer(raw, dtype=np.uint16))
    elif dtype == "F32":
        arr = np.frombuffer(raw, dtype=np.float32)
    elif dtype == "F16":
        arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    else:
        raise ValueError(f"unsupported dtype {dtype}")
    return np.array(arr).reshape(shape)


def load_safetensors(path: Path) -> dict[str, np.ndarray]:
    """Minimal safetensors reader (header JSON + raw buffers); handles BF16/F32/F16 without torch. Loads everything; the model class uses LazyWeights."""
    buf = np.memmap(path, dtype=np.uint8, mode="r")
    n = int.from_bytes(bytes(buf[:8]), "little")
    header = json.loads(bytes(buf[8:8 + n]))
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        s, e = meta["data_offsets"]
        out[name] = tensor_to_f32(buf[8 + n + s:8 + n + e], meta["dtype"], meta["shape"])
    return out


class LazyWeights(MutableMapping):
    """Read-only memory-mapped safetensors (one file, or shards listed in model.safetensors.index.json). A tensor is converted to float32 each time it is asked for and NOT kept, so a
    multi-GB model costs the resident memory of the tensors in use. Kept: 1-D tensors (norms) and the token embedding (indexed on every forward). Assigned entries override the file."""

    KEEP = ("embed_tokens.weight",)

    def __init__(self, model_dir: str | Path):
        d = Path(model_dir)
        index = d / "model.safetensors.index.json"
        files = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.is_file() else ["model.safetensors"]
        self._meta: dict[str, tuple] = {}
        for f in files:
            buf = np.memmap(d / f, dtype=np.uint8, mode="r")
            n = int.from_bytes(bytes(buf[:8]), "little")
            for name, meta in json.loads(bytes(buf[8:8 + n])).items():
                if name != "__metadata__":
                    s, e = meta["data_offsets"]
                    self._meta[name] = (buf[8 + n + s:8 + n + e], meta["dtype"], meta["shape"])
        self._over: dict[str, np.ndarray] = {}
        self._kept: dict[str, np.ndarray] = {}

    def __getitem__(self, name: str) -> np.ndarray:
        if name in self._over:
            return self._over[name]
        if name in self._kept:
            return self._kept[name]
        raw, dtype, shape = self._meta[name]
        a = tensor_to_f32(raw, dtype, shape)
        if len(shape) == 1 or name.endswith(self.KEEP):
            self._kept[name] = a
        return a

    def __setitem__(self, name, value):
        self._over[name] = value

    def __delitem__(self, name):
        del self._over[name]

    def __contains__(self, name):
        return name in self._over or name in self._meta

    def __iter__(self):
        return iter({**self._meta, **self._over})

    def __len__(self):
        return len({**self._meta, **self._over})


@dataclass
class Config:
    hidden: int
    inter: int
    layers: int
    heads: int
    kv_heads: int
    vocab: int
    rope_theta: float
    eps: float
    tie: bool

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads

    @staticmethod
    def load(path: Path) -> "Config":
        c = json.loads(Path(path).read_text())
        return Config(c["hidden_size"], c["intermediate_size"], c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"], c["vocab_size"], float(c["rope_theta"]),
                      float(c["rms_norm_eps"]), bool(c.get("tie_word_embeddings", False)))


def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    return (x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)) * w


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


class Llama:
    group_attn = False        # set True to map the query heads of a GQA group onto one attention GEMM
    def __init__(self, model_dir: str | Path):
        d = Path(model_dir)
        self.cfg = Config.load(d / "config.json")
        self.w = LazyWeights(d)
        c = self.cfg
        inv = 1.0 / (c.rope_theta ** (np.arange(0, c.head_dim, 2, dtype=np.float64) / c.head_dim))
        self.inv_freq = inv.astype(np.float32)

    # --- hooks the TPU backend overrides -------------------------------------------------------------------------------------------------------------
    def weight(self, name: str) -> np.ndarray:
        return self.w[name]

    def linear(self, x: np.ndarray, name: str) -> np.ndarray:
        return x @ self.weight(name).T

    def linear_multi(self, x: np.ndarray, names: list[str]) -> list[np.ndarray]:
        """Several projections of the same input (q/k/v, gate/up). The default applies them one by one; backends may fuse them into one wider GEMM."""
        return [self.linear(x, n) for n in names]

    def attn_qk(self, q: np.ndarray, k: np.ndarray) -> np.ndarray:        # q [T, hd], k [S, hd] -> [T, S]
        return q @ k.T

    def attn_pv(self, p: np.ndarray, v: np.ndarray) -> np.ndarray:        # p [T, S], v [S, hd] -> [T, hd]
        return p @ v

    def attn_out(self, x: np.ndarray, prefix: str) -> np.ndarray:         # concatenated head outputs [T, hidden], before o_proj
        return x

    def mlp_hidden(self, g: np.ndarray, u: np.ndarray, prefix: str) -> np.ndarray:        # gate and up projections -> input of down_proj
        return silu(g) * u

    # --- model ---------------------------------------------------------------------------------------------------------------------------------------
    def rope(self, x: np.ndarray, pos: np.ndarray) -> np.ndarray:         # x [T, H, hd]; non-interleaved (rotate_half) as in HF Llama
        ang = pos[:, None].astype(np.float32) * self.inv_freq[None, :]
        cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
        h = x.shape[-1] // 2
        x1, x2 = x[..., :h], x[..., h:]
        return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)

    def new_cache(self):
        return [{"k": np.zeros((0, self.cfg.kv_heads, self.cfg.head_dim), np.float32), "v": np.zeros((0, self.cfg.kv_heads, self.cfg.head_dim), np.float32)} for _ in range(self.cfg.layers)]

    def kv_extend(self, cache, layer: int, k: np.ndarray, v: np.ndarray):
        """Append the new positions k, v [T, kv_heads, hd] to this sequence's cache of `layer`; returns all cached (K, V). The hook a different KV store overrides."""
        cache[layer]["k"] = np.concatenate([cache[layer]["k"], k]); cache[layer]["v"] = np.concatenate([cache[layer]["v"], v])
        return cache[layer]["k"], cache[layer]["v"]

    def block(self, x: np.ndarray, L: int, pos: np.ndarray, cache=None) -> np.ndarray:
        """Decoder layer L applied to x [T, hidden] at positions pos [T]."""
        c = self.cfg
        T = len(pos)
        rep = c.heads // c.kv_heads
        p = f"model.layers.{L}."
        h = rmsnorm(x, self.w[p + "input_layernorm.weight"], c.eps)
        q, k, v = self.linear_multi(h, [p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"])
        q, k, v = q.reshape(T, c.heads, c.head_dim), k.reshape(T, c.kv_heads, c.head_dim), v.reshape(T, c.kv_heads, c.head_dim)
        q, k = self.rope(q, pos), self.rope(k, pos)
        if cache is not None:
            K, V = self.kv_extend(cache, L, k, v)
        else:
            K, V = k, v
        S = K.shape[0]
        mask = (np.arange(S)[None, :] > (pos[:, None]))                # key index > query position -> masked
        out = np.zeros((T, c.heads, c.head_dim), np.float32)
        if self.group_attn:                                           # GQA: the `rep` query heads sharing one KV head become extra ROWS of a single GEMM (K / V stream once, not rep times)
            for g in range(c.kv_heads):
                hs = list(range(g * rep, (g + 1) * rep))
                qg = np.concatenate([q[:, h] for h in hs], axis=0)          # [rep*T, hd]
                sc = self.attn_qk(qg, K[:, g]) / np.sqrt(c.head_dim)
                sc = np.where(np.tile(mask, (rep, 1)), -1e30, sc)
                o = self.attn_pv(softmax(sc).astype(np.float32), V[:, g])   # [rep*T, hd]
                for i, h in enumerate(hs):
                    out[:, h] = o[i * T:(i + 1) * T]
        else:
            for hh in range(c.heads):
                g = hh // rep
                sc = self.attn_qk(q[:, hh], K[:, g]) / np.sqrt(c.head_dim)
                sc = np.where(mask, -1e30, sc)
                out[:, hh] = self.attn_pv(softmax(sc).astype(np.float32), V[:, g])
        x = x + self.linear(self.attn_out(out.reshape(T, c.hidden), p), p + "self_attn.o_proj.weight")
        h = rmsnorm(x, self.w[p + "post_attention_layernorm.weight"], c.eps)
        g, u = self.linear_multi(h, [p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"])
        x = x + self.linear(self.mlp_hidden(g, u, p), p + "mlp.down_proj.weight")
        return x

    def forward(self, tokens: np.ndarray, cache=None, start: int = 0) -> np.ndarray:
        """Logits for `tokens` [T] appended after `start` cached positions. Returns [T, vocab]."""
        c = self.cfg
        T = len(tokens)
        pos = np.arange(start, start + T)
        x = self.w["model.embed_tokens.weight"][tokens].astype(np.float32)
        for L in range(c.layers):
            x = self.block(x, L, pos, cache)
        x = rmsnorm(x, self.w["model.norm.weight"], c.eps)
        return self.linear(x, "lm_head.weight" if "lm_head.weight" in self.w else "model.embed_tokens.weight")

    def forward_batch(self, tokens: np.ndarray, caches: list, starts: list[int]) -> np.ndarray:
        """One decode step for B independent sequences at once: every weight matrix is applied to the B rows together (M = B on the matrix unit), attention stays per sequence
        against its own KV cache. tokens [B] (one new token per sequence), caches[b] from new_cache(), starts[b] = cached length. Returns logits [B, vocab]."""
        c = self.cfg
        B = len(tokens)
        pos = np.asarray(starts)
        x = self.w["model.embed_tokens.weight"][tokens].astype(np.float32)
        rep = c.heads // c.kv_heads
        for L in range(c.layers):
            p = f"model.layers.{L}."
            h = rmsnorm(x, self.w[p + "input_layernorm.weight"], c.eps)
            q, k, v = self.linear_multi(h, [p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"])
            q, k, v = q.reshape(B, c.heads, c.head_dim), k.reshape(B, c.kv_heads, c.head_dim), v.reshape(B, c.kv_heads, c.head_dim)
            out = np.zeros((B, c.heads, c.head_dim), np.float32)
            for b in range(B):
                qb = self.rope(q[b:b + 1], pos[b:b + 1]); kb = self.rope(k[b:b + 1], pos[b:b + 1])
                K, V = self.kv_extend(caches[b], L, kb, v[b:b + 1])
                for hh in range(c.heads):
                    g = hh // rep
                    sc = self.attn_qk(qb[:, hh], K[:, g]) / np.sqrt(c.head_dim)
                    out[b, hh] = self.attn_pv(softmax(sc).astype(np.float32), V[:, g])[0]
            x = x + self.linear(self.attn_out(out.reshape(B, c.hidden), p), p + "self_attn.o_proj.weight")
            h = rmsnorm(x, self.w[p + "post_attention_layernorm.weight"], c.eps)
            g, u = self.linear_multi(h, [p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"])
            x = x + self.linear(self.mlp_hidden(g, u, p), p + "mlp.down_proj.weight")
        x = rmsnorm(x, self.w["model.norm.weight"], c.eps)
        return self.linear(x, "lm_head.weight" if "lm_head.weight" in self.w else "model.embed_tokens.weight")


def tokenizer(model_dir: str | Path):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def perplexity(model: Llama, ids: np.ndarray, window: int = 256) -> float:
    """exp(mean negative log-likelihood) of next-token prediction over `ids`, in non-overlapping windows."""
    nll, n = 0.0, 0
    for s in range(0, len(ids) - 1, window):
        chunk = ids[s:s + window + 1]
        if len(chunk) < 2:
            break
        lp = log_softmax(model.forward(chunk[:-1]))
        nll -= lp[np.arange(len(chunk) - 1), chunk[1:]].sum()
        n += len(chunk) - 1
    return float(np.exp(nll / n))
