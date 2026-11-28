"""The fast float32-BLAS integer reference (tpu.exact) against numpy's integer matmul, and the lazy weight path against the eager one."""
import numpy as np
import pytest

from tpu import config, exact, llm, quant


@pytest.mark.parametrize("m,k,n", [(1, 1, 1), (3, 160, 7), (5, 1023, 4), (4, 1024, 9), (7, 5632, 33), (64, 2048, 100)])
def test_exact_equals_numpy_int32_random_full_int8_range(m, k, n):
    rng = np.random.default_rng(m + k + n)
    x = rng.integers(-128, 128, (m, k), dtype=np.int8); w = rng.integers(-128, 128, (n, k), dtype=np.int8)
    assert np.array_equal(exact.igemm(x, w), x.astype(np.int32) @ w.astype(np.int32).T)


@pytest.mark.parametrize("k", [1023, 1024, 2047, 5632])
def test_exact_worst_case_magnitude(k):
    """All -128: the largest possible partial sums. Also an odd-valued variant (127 * 127), whose sums need every low mantissa bit."""
    x = np.full((2, k), -128, np.int8); w = np.full((3, k), -128, np.int8)
    assert (exact.igemm(x, w) == k * 16384).all()
    x[:] = 127; w[:] = 127
    assert (exact.igemm(x, w) == k * 16129).all()


def test_unchunked_float32_would_be_wrong():
    """The comparison can fail and the chunking matters: one long float32 accumulation of odd products is NOT exact."""
    k = 40000
    x = np.full((1, k), 127, np.int8); w = np.full((1, k), 127, np.int8)
    acc = np.float32(0)
    for v in np.full(k, 16129, np.float32):
        acc = np.float32(acc + v)
    assert int(acc) != k * 16129
    assert exact.igemm(x, w)[0, 0] == k * 16129


@pytest.mark.parametrize("g", [16, 160, 320])
def test_exact_groups(g):
    rng = np.random.default_rng(g)
    x = rng.integers(-127, 128, (6, 700), dtype=np.int8); w = rng.integers(-127, 128, (11, 700), dtype=np.int8)
    assert np.array_equal(exact.igemm_groups(x, w, g), quant.igemm_groups_reference(x, w, g))


D = config.model_dir()
needs_model = pytest.mark.skipif(not (D / "model.safetensors").exists(), reason="NOT RUN: model weights not downloaded (tools/tpu_fetch_model.py)")


@needs_model
def test_lazy_weights_equal_eager_loader():
    eager, lazy = llm.load_safetensors(D / "model.safetensors"), llm.LazyWeights(D)
    assert set(eager) == set(lazy)
    for name, a in eager.items():
        assert np.array_equal(lazy[name], a), name


@needs_model
def test_smooth_view_matches_independent_folding_and_preserves_the_function():
    """SmoothWeights against (1) the definition applied by hand to one layer and (2) the property that folding must not change the float32 network (beyond rounding)."""
    base = llm.Llama(D)
    ids = np.arange(100, 164)
    stats = quant.calibration_stats(base, ids)
    view = quant.SmoothWeights(base.w, base.cfg, stats, 0.7)
    p = "model.layers.3."
    qkv = [base.w[p + f"self_attn.{n}_proj.weight"] for n in "qkv"]
    s = np.maximum(stats[p + "self_attn.q_proj.weight"], 1e-5) ** 0.7 / np.maximum(np.maximum.reduce([np.abs(m).max(0) for m in qkv]), 1e-5) ** 0.3
    np.testing.assert_allclose(view[p + "self_attn.k_proj.weight"], qkv[1] * np.maximum(s, 1e-5)[None, :], rtol=1e-6)
    np.testing.assert_allclose(view[p + "input_layernorm.weight"] * np.maximum(s, 1e-5), base.w[p + "input_layernorm.weight"], rtol=1e-6)
    ref = base.forward(ids)
    folded = llm.Llama(D); folded.w = view
    assert np.abs(folded.forward(ids) - ref).max() < 1e-2 * np.abs(ref).max()
    broken = quant.SmoothWeights(base.w, base.cfg, stats, 0.7)
    broken[p + "input_layernorm.weight"] = base.w[p + "input_layernorm.weight"]          # forget one half of a fold: the check above must notice
    folded.w = broken
    assert np.abs(folded.forward(ids) - ref).max() > 1e-2 * np.abs(ref).max()


def test_int8_kv_value_path_matches_float_attention_and_is_appendable():
    """attn_pv with an int8 value cache against the float32 product p @ v (independent reference); and appending tokens never changes the stored int8 of earlier tokens."""
    rng = np.random.default_rng(3)
    v = (rng.standard_normal((40, 64)) * rng.uniform(0.1, 3.0, (40, 1))).astype(np.float32)
    p = llm.softmax(rng.standard_normal((5, 40)).astype(np.float32) * 3).astype(np.float32)
    m = quant.QuantLlama.__new__(quant.QuantLlama)
    m.log, m.igemm, m.kv_int8 = [], quant.igemm_reference, True
    out = m.attn_pv(p, v)
    ref = p @ v
    assert np.abs(out - ref).max() < 0.03 * np.abs(ref).max()
    wrong = m.attn_pv(p, v[::-1].copy())
    assert np.abs(wrong - ref).max() > 0.1 * np.abs(ref).max()               # the bound above is tight enough to notice a wrong cache
    a, sa = quant.quant_rows(v[:17]); b, sb = quant.quant_rows(v)
    assert np.array_equal(a, b[:17]) and np.array_equal(sa, sb[:17])
