"""Multi-chip sharding for the layouts large models need: untied lm_head, more chips than KV heads (KV replication), FFN shards that are uneven and not multiples of the 16-wide tile.
A tiny random Llama-shaped model (written as a safetensors file) keeps this fast. The independent reference for the SLICING is the unsharded int8 model with the same K-groups: where the shard
bounds are group aligned the two differ only by float summation order."""
import json

import numpy as np
import pytest

from silicon import toolchain
from tpu import cluster, llm, quant, rtl

save_file = pytest.importorskip("safetensors.numpy").save_file

HIDDEN, HEADS, KV, HD, LAYERS, VOCAB = 128, 8, 2, 16, 2, 211


def make_model(d, inter, tied=False, seed=0):
    rng = np.random.default_rng(seed)

    def w(*shape, scale=None):
        return (rng.standard_normal(shape) * (scale or shape[-1] ** -0.5)).astype(np.float32)
    t = {"model.embed_tokens.weight": w(VOCAB, HIDDEN, scale=0.5), "model.norm.weight": np.ones(HIDDEN, np.float32)}
    if not tied:
        t["lm_head.weight"] = w(VOCAB, HIDDEN)
    for L in range(LAYERS):
        p = f"model.layers.{L}."
        t[p + "input_layernorm.weight"] = np.ones(HIDDEN, np.float32)
        t[p + "post_attention_layernorm.weight"] = np.ones(HIDDEN, np.float32)
        t[p + "self_attn.q_proj.weight"] = w(HEADS * HD, HIDDEN)
        t[p + "self_attn.k_proj.weight"] = w(KV * HD, HIDDEN)
        t[p + "self_attn.v_proj.weight"] = w(KV * HD, HIDDEN)
        t[p + "self_attn.o_proj.weight"] = w(HIDDEN, HEADS * HD)
        t[p + "mlp.gate_proj.weight"] = w(inter, HIDDEN)
        t[p + "mlp.up_proj.weight"] = w(inter, HIDDEN)
        t[p + "mlp.down_proj.weight"] = w(HIDDEN, inter)
    d.mkdir(parents=True, exist_ok=True)
    save_file(t, str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps({"hidden_size": HIDDEN, "intermediate_size": inter, "num_hidden_layers": LAYERS, "num_attention_heads": HEADS, "num_key_value_heads": KV,
                                               "vocab_size": VOCAB, "rope_theta": 10000.0, "rms_norm_eps": 1e-5, "tie_word_embeddings": tied}))
    return d


PROMPT = np.array([3, 17, 99, 5, 42, 7, 200, 11, 9])


def run(model_dir, tp, backends, group_tp=None, **kw):
    m = cluster.ClusterModel(model_dir, tp, backends, llm.Llama(model_dir).w, group_tp=group_tp, group_target=32, **kw)
    return m.generate(PROMPT, 4, forced=[1, 2, 3])[1]


@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize("tied", [False, True])
def test_sharded_equals_unsharded_up_to_float_order(tmp_path, tp, tied):
    d = make_model(tmp_path, inter=256, tied=tied)          # 256/8 = 32 = one group per shard: group aligned for every tp here
    ref = run(d, 1, [cluster.RefBackend()], group_tp=tp)
    got = run(d, tp, [cluster.RefBackend() for _ in range(tp)])
    np.testing.assert_allclose(got, ref, rtol=0, atol=2e-3 * np.abs(ref).max())


def test_untied_head_is_used(tmp_path):
    """The check can fail: with the lm_head replaced by the embedding the logits are clearly different."""
    d = make_model(tmp_path, inter=256)
    a = run(d, 2, [cluster.RefBackend(), cluster.RefBackend()])
    w = llm.Llama(d).w
    w["lm_head.weight"] = np.array(w["model.embed_tokens.weight"])
    m = cluster.ClusterModel(d, 2, [cluster.RefBackend(), cluster.RefBackend()], w, group_target=32)
    b = m.generate(PROMPT, 4, forced=[1, 2, 3])[1]
    assert np.abs(a - b).max() > 0.2 * np.abs(a).max()


def test_unsharded_cluster_close_to_float32(tmp_path):
    """Anchor outside the cluster code: int8 cluster logits track the independent float32 forward."""
    d = make_model(tmp_path, inter=202)
    fp = llm.Llama(d).forward(PROMPT)[-1]
    got = run(d, 4, [cluster.RefBackend() for _ in range(4)])[0]
    assert np.corrcoef(fp, got)[0, 1] > 0.98


def test_pick_group():
    assert cluster.pick_group(256, 160) == 128          # divides
    assert cluster.pick_group(704, 160) == 128 or 704 % cluster.pick_group(704, 160) == 0
    assert cluster.pick_group(50, 160) == 48            # not a multiple of the tile: largest tile multiple, remainder group
    assert cluster.pick_group(9, 160) == 16


@pytest.mark.skipif(not toolchain.which("verilator"), reason="NOT RUN: verilator unavailable")
def test_rtl_cluster_exact_with_kv_replication_and_odd_shards(tmp_path):
    """TP=4 over 2 KV heads, FFN 202 (shards 50/51/50/51, none a multiple of 16), untied head: every GEMM on the RTL is bit-exact and the RTL-sharded logits equal numpy-sharded EXACTLY."""
    d = make_model(tmp_path / "m", inter=202)
    exe = rtl.build_harness("v10", 16, 16, 12, tmp_path / "build")
    bs = [cluster.RtlBackend(rtl.Sim(exe, 16, n=16)) for _ in range(4)]
    try:
        got = run(d, 4, bs, reduce="allreduce")
    finally:
        for b in bs:
            b.sim.close()
    ref = run(d, 4, [cluster.RefBackend() for _ in range(4)], reduce="allreduce")
    assert sum(b.mismatches for b in bs) == 0 and sum(b.calls for b in bs) > 100
    assert np.array_equal(got, ref)


@pytest.mark.skipif(not toolchain.which("verilator"), reason="NOT RUN: verilator unavailable")
@pytest.mark.parametrize("n", [8, 16])
def test_rtl_backend_groups_follow_the_array_width(n, tmp_path):
    """The RTL backend's K-groups must be given in tiles of the SIMULATED array's width (it once assumed 16)."""
    be = cluster.RtlBackend(rtl.Sim(rtl.build_harness("v10", n, 16, 16, tmp_path), 16, n=n))
    rng = np.random.default_rng(n)
    x = rng.integers(-128, 128, (5, 100), dtype=np.int8); w = rng.integers(-128, 128, (21, 100), dtype=np.int8)
    try:
        out = be.igemm_groups(x, w, 32)
    finally:
        be.sim.close()
    assert out.shape == (4, 5, 21) and be.mismatches == 0
