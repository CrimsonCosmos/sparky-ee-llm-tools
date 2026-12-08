"""tpu.bitnet (numpy) against Hugging Face Transformers' own BitNet modules (the independent reference), in float32 with one Transformers layer in memory at a time:
  unpacking; every ternary linear layer on Transformers' own inputs; the whole 30-layer model with activation rounding switched off on BOTH sides (checks all the glue); and the quantised model.
The quantised model cannot agree to float precision: a value near x.5 rounds differently after a 1e-7 float difference. test_full_forward_quantised measures that sensitivity as a control. NOT RUN without the model files (TPU_BITNET_DIR) or torch + transformers."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tpu import bitnet, config, llm

D = Path(os.environ.get("TPU_BITNET_DIR") or config.model_dir().parent / "bitnet")
if not (D / "model.safetensors").is_file():
    pytest.skip("NOT RUN: BitNet model files not present", allow_module_level=True)
torch = pytest.importorskip("torch", reason="NOT RUN: torch unavailable")
pytest.importorskip("transformers", reason="NOT RUN: transformers unavailable")


def hf_tensors(prefix: str):
    """The checkpoint tensors under `prefix`, ternary matrices unpacked by TRANSFORMERS' unpack_weights, floats in float32."""
    from safetensors import safe_open
    from transformers.integrations.bitnet import unpack_weights
    out = {}
    with safe_open(D / "model.safetensors", framework="pt") as f:
        for name in f.keys():
            if name.startswith(prefix):
                t = f.get_tensor(name)
                fn = getattr(unpack_weights, "_torchdynamo_orig_callable", unpack_weights)
                out[name[len(prefix):]] = fn(t, torch.float32) if t.dtype == torch.uint8 else t.float()
    return out


def hf_config():
    from transformers.models.bitnet.configuration_bitnet import BitNetConfig
    from transformers.utils.quantization_config import BitNetQuantConfig
    raw = json.loads((D / "config.json").read_text())
    cfg = BitNetConfig(**{k: v for k, v in raw.items() if k not in ("quantization_config", "auto_map", "torch_dtype")})
    cfg._attn_implementation = "eager"
    assert cfg.rope_parameters["rope_theta"] == raw["rope_theta"] and cfg.hidden_act == "relu2"
    return cfg, BitNetQuantConfig(linear_class="autobitlinear", quantization_mode="offline")


def hf_layer(cfg, quant, L: int):
    """Transformers' decoder layer L with its checkpoint weights."""
    from transformers.integrations.bitnet import replace_with_bitnet_linear
    from transformers.models.bitnet import modeling_bitnet as mb
    layer = mb.BitNetDecoderLayer(cfg, L)
    replace_with_bitnet_linear(layer, modules_to_not_convert=[], quantization_config=quant)
    layer.load_state_dict(hf_tensors(f"model.layers.{L}."), strict=True, assign=True)
    return layer.eval()


def test_unpack_matches_transformers():
    from safetensors import safe_open
    with safe_open(D / "model.safetensors", framework="pt") as f:
        packed = f.get_tensor("model.layers.7.self_attn.k_proj.weight").numpy()
    ref = hf_tensors("model.layers.7.self_attn.k_proj.")["weight"].numpy()
    got = bitnet.unpack_ternary(packed)
    assert np.array_equal(got, ref.astype(np.int8)) and set(np.unique(got)) == {-1, 0, 1}


def hf_forward(ids, nudge: float = 0.0, check_linear=None):
    """Transformers' logits [T, vocab]. nudge: relative random perturbation of the embeddings. check_linear(name, input, module) is called for every ternary linear layer."""
    import torch
    from transformers.integrations.bitnet import AutoBitLinear
    from transformers.models.bitnet import modeling_bitnet as mb
    torch._dynamo.config.disable = True
    cfg, quant = hf_config()
    T = len(ids)
    emb = hf_tensors("model.embed_tokens.")["weight"]
    h = emb[ids][None]
    h = h * (1 + nudge * torch.randn(h.shape, generator=torch.Generator().manual_seed(0)))
    pos = torch.arange(T)[None]
    rope = mb.BitNetRotaryEmbedding(cfg)(h, pos)
    mask = torch.triu(torch.full((T, T), -1e30), 1)[None, None]
    with torch.no_grad():
        for L in range(cfg.num_hidden_layers):
            layer = hf_layer(cfg, quant, L)
            if check_linear:
                for n, m in layer.named_modules():
                    if isinstance(m, AutoBitLinear):
                        def hook(mod, a, o, name=f"model.layers.{L}.{n}.weight", busy=[False]):
                            if not busy[0]:
                                busy[0] = True
                                check_linear(name, a[0][0], mod)
                                busy[0] = False
                        m.register_forward_hook(hook)
            h = layer(h, position_embeddings=rope, attention_mask=mask, position_ids=pos)
            h = h[0] if isinstance(h, tuple) else h
        norm = mb.BitNetRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        norm.load_state_dict(hf_tensors("model.norm."), strict=True, assign=True)
        return (norm(h)[0] @ emb.T).numpy()


@pytest.fixture(scope="module")
def ids():
    return np.array([128000] + llm.tokenizer(D).encode("The capital of France is", add_special_tokens=False).ids)


@pytest.fixture(scope="module")
def ours():
    return bitnet.BitNet(D)


def compare(a, ref):
    err = float(np.abs(a - ref).max() / np.abs(ref).max())
    lp_a, lp_r = llm.log_softmax(a), llm.log_softmax(ref)
    return err, float((np.exp(lp_r) * (lp_r - lp_a)).sum(-1).max())


def test_every_linear_layer_matches_transformers(ours, ids):
    """Reference: Transformers' own module on its own input, with the matrix product in float64 (its int8 rounding stays float32). In float32 its sum over up to 6912 terms is itself off by up to 4e-5."""
    errs = {}

    def check(name, x, mod):
        mod.double()
        ref = mod(x.double()).numpy()
        mod.float()
        errs[name] = float(np.abs(ours.linear(x.numpy(), name) - ref).max() / np.abs(ref).max())

    hf_forward(ids, check_linear=check)
    print(f"{len(errs)} linear layers, worst relative error {max(errs.values()):.2e}")
    assert len(errs) == 7 * ours.cfg.layers
    assert max(errs.values()) < 1e-6, max(errs, key=errs.get)


def test_full_forward_unrounded_matches_transformers(ours, ids, monkeypatch):
    from transformers.integrations import bitnet as hfb

    def unrounded(self, x, name):
        return x @ self.ternary[name].T.astype(np.float32) * self.w[name + "_scale"][0] if name in self.ternary else x @ self.w[name].T

    monkeypatch.setattr(bitnet.BitNet, "linear", unrounded)
    monkeypatch.setattr(hfb.ActQuant, "apply", staticmethod(lambda x: x))
    err, kl = compare(ours.forward(ids), hf_forward(ids))
    print(f"unrounded: max relative logit error {err:.2e}, max KL {kl:.2e}")
    assert err < 1e-4, (err, kl)


def test_full_forward_quantised(ours, ids):
    ref = hf_forward(ids)
    got = ours.forward(ids)
    err, kl = compare(got, ref)
    cerr, ckl = compare(hf_forward(ids, nudge=1e-6), ref)
    print(f"quantised: ours vs Transformers {err:.2e} (KL {kl:.2e}); Transformers vs itself nudged by 1e-6: {cerr:.2e} (KL {ckl:.2e})")
    assert np.array_equal(got.argmax(-1), ref.argmax(-1))
