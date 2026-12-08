"""tpu.head (two-stage output layer) on synthetic matrices, against plain float arithmetic. The real-model numbers are in tools/tpu_head_bench.py."""
import numpy as np
import pytest
from tpu import bitnet, head

V, D = 3000, 128


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    decay = (1 + np.arange(D)) ** -0.6                                   # unequal energy per direction, as in trained embeddings
    basis = np.linalg.qr(rng.standard_normal((D, D)))[0]
    w = ((rng.standard_normal((V, D)) * decay) @ basis.T + 0.3 * rng.standard_normal(D)).astype(np.float32)
    x = w[rng.integers(0, V, 200)] * 3 + 0.3 * rng.standard_normal((200, D)).astype(np.float32)
    return w, x.astype(np.float32)


def make(w, **kw):
    p = dict(d=D, k=300, beta=0.0, n_float=32)
    p.update(kw)
    return head.TwoStageHead(w, head.Params(**p), bitnet.exact_igemm)


def test_two_bit_rows(data):
    w, _ = data
    q, s = head.two_bit_rows(w)
    lv = s[:, None] * (2 * q.astype(np.float32) + 1)
    assert q.min() >= -2 and q.max() <= 1
    cos = (lv * w).sum(1) / np.linalg.norm(lv, axis=1) / np.linalg.norm(w, axis=1)
    assert np.median(cos) > 0.9


def test_first_pass_matches_float_arithmetic(data):
    """The integer path (rotation GEMM, 2-bit GEMM, level offset, scales) against the same two products in float."""
    w, x = data
    h = make(w, d=96)
    t = h.t8.astype(np.float32) * h.st[:, None]
    rows = h.scale[:, None] * (2 * h.digits.astype(np.float32) + 1)
    ref = (x @ t.T) @ rows.T
    got = h.coarse_scores(x)
    assert np.abs(got - ref).max() < 0.05 * np.abs(ref).max()


def test_every_candidate_gives_the_float_logits(data):
    w, x = data
    cand, logits = make(w, k=V, n_float=V)(x[:8])
    ref = x[:8] @ w.T
    ref = ref - (x[:8] @ w.mean(0))[:, None]                              # logits are defined up to one constant per row
    assert all(len(set(c)) == V for c in cand)
    np.testing.assert_allclose(logits, np.take_along_axis(ref, cand, 1), rtol=0, atol=1e-3 * np.abs(ref).max())


def test_candidates_keep_the_top_token(data):
    w, x = data
    cand, logits = make(w, d=96)(x)
    top = (x @ w.T).argmax(1)
    assert np.mean((cand == top[:, None]).any(1)) >= 0.99
    assert np.mean(cand[np.arange(len(x)), logits.argmax(1)] == top) >= 0.99


def test_bytes():
    h = head.TwoStageHead.__new__(head.TwoStageHead)
    h.p, h.V, h.D = head.Params(d=8, k=10, beta=0.0, n_float=3), 100, 16
    assert h.bytes_per_token() == {"rotation": 128, "first_pass": 200, "candidates_int8": 160, "candidates_float": 96, "total": 584}
