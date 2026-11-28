"""v16 flow-controlled ring all-reduce. Reference: the independent numpy emulation of the ring's fixed summation order (rtl.ring_allreduce_reference)."""
import numpy as np
import pytest
from silicon import toolchain
from tpu import perf, rtl

pytestmark = pytest.mark.skipif(not toolchain.which("verilator"), reason="NOT RUN: verilator unavailable")
W, FL2 = 16, 5


def vectors(rng, chips, nbc):
    n = chips * nbc * (W // 4)
    return [(rng.standard_normal(n) * rng.choice([1.0, 1e3, 1e-3], n)).astype(np.float32) for _ in range(chips)]


def correct(res, vecs):
    ref = rtl.ring_allreduce_reference(vecs)
    return all(np.array_equal(r.view(np.uint32), ref.view(np.uint32)) for r in res)


@pytest.mark.parametrize("chips", [2, 3, 4, 8])
def test_symmetric_links_bit_exact(chips, tmp_path):
    exe = rtl.build_ring_fc(chips, W, 64, FL2, tmp_path)
    rng = np.random.default_rng(chips)
    for bn, bd, lat, credit in [(1, 1, 0, 32), (1, 1, 7, 32), (1, 4, 3, 32), (3, 4, 11, 8), (1, 1, 20, 4), (1, 2, 5, 1), (1, 1, 0, 1)]:
        for nbc in (1, 2, 5, 17, 64):
            vecs = vectors(rng, chips, nbc)
            res, cyc, ovf, stuck = rtl.ring_allreduce_fc(exe, vecs, W, [(bn, bd, lat)] * chips, credit)
            assert not ovf and not stuck and correct(res, vecs), (chips, bn, bd, lat, credit, nbc, ovf, stuck)


@pytest.mark.parametrize("chips", [3, 5])
def test_random_asymmetric_links_bit_exact(chips, tmp_path):
    """Every link gets its own rate and latency: steps must never mix."""
    exe = rtl.build_ring_fc(chips, W, 64, FL2, tmp_path)
    rng = np.random.default_rng(100 + chips)
    for _ in range(40):
        links = [(1, int(rng.integers(1, 7)), int(rng.integers(0, 25))) for _ in range(chips)]
        credit, nbc = int(rng.integers(1, 33)), int(rng.integers(1, 65))
        vecs = vectors(rng, chips, nbc)
        res, _, ovf, stuck = rtl.ring_allreduce_fc(exe, vecs, W, links, credit)
        assert not ovf and not stuck and correct(res, vecs), (links, credit, nbc, ovf, stuck)


def test_without_flow_control_it_breaks(tmp_path):
    """Credits far above the FIFO depth (2 beats here) with one slow link: the FIFO must overflow and the result must be wrong, so the checks above can fail."""
    exe = rtl.build_ring_fc(3, W, 64, 1, tmp_path)
    vecs = vectors(np.random.default_rng(1), 3, 48)
    links = [(1, 1, 0), (1, 6, 0), (1, 1, 0)]
    ok_res, _, ok_ovf, ok_stuck = rtl.ring_allreduce_fc(exe, vecs, W, links, 2)
    assert not ok_ovf and not ok_stuck and correct(ok_res, vecs)
    res, _, ovf, stuck = rtl.ring_allreduce_fc(exe, vecs, W, links, 60000)
    assert ovf and (stuck or not correct(res, vecs))


@pytest.mark.parametrize("chips", [2, 4, 7])
def test_cycle_law_exact_for_symmetric_links(chips, tmp_path):
    exe = rtl.build_ring_fc(chips, W, 64, FL2, tmp_path)
    rng = np.random.default_rng(7 + chips)
    cases = [(1, 1, 0, 32), (1, 1, 7, 32), (1, 4, 3, 32), (3, 4, 11, 8), (1, 1, 20, 4), (1, 2, 5, 1), (1, 1, 0, 1), (5, 7, 2, 3), (1, 1, 30, 32)]
    cases += [(int(rng.integers(1, 6)), int(rng.integers(6, 12)), int(rng.integers(0, 40)), int(rng.integers(1, 33))) for _ in range(20)]
    for bn, bd, lat, credit in cases:
        for nbc in (1, 3, 16, 64):
            _, cyc, _, _ = rtl.ring_allreduce_fc(exe, vectors(rng, chips, nbc), W, [(bn, bd, lat)] * chips, credit)
            assert cyc == perf.ring_allreduce_fc_cycles(chips, nbc, bn, bd, lat, credit), (chips, bn, bd, lat, credit, nbc, cyc, perf.ring_allreduce_fc_cycles(chips, nbc, bn, bd, lat, credit))


def test_full_rate_buffer_rule():
    """The stated buffer (bandwidth-delay product) is exactly enough: more does not help, one beat less costs cycles (law only; the law is tied to the RTL above)."""
    for lat in (0, 3, 9, 25):
        need = perf.ring_fc_full_rate_credit(lat)
        big = perf.ring_allreduce_fc_cycles(4, 500, 1, 1, lat, 10000)
        assert perf.ring_allreduce_fc_cycles(4, 500, 1, 1, lat, need) == big
        assert perf.ring_allreduce_fc_cycles(4, 500, 1, 1, lat, need - 1) > big


@pytest.mark.parametrize("chips", [2, 3, 5, 8])
def test_reduce_scatter_only_owned_chunk_and_cycles(chips, tmp_path):
    """rs_only: node k ends with chunk (k+1) mod C fully reduced, bit-equal to the same chunk of the full all-reduce reference, in the cycles the law gives."""
    exe = rtl.build_ring_fc(chips, W, 64, FL2, tmp_path)
    rng = np.random.default_rng(900 + chips)
    for bn, bd, lat, credit in [(1, 1, 0, 32), (1, 3, 9, 6), (3, 4, 17, 32)]:
        for nbc in (1, 4, 33):
            vecs = vectors(rng, chips, nbc)
            res, cyc, ovf, stuck = rtl.ring_allreduce_fc(exe, vecs, W, [(bn, bd, lat)] * chips, credit, rs_only=True)
            ref = rtl.ring_allreduce_reference(vecs)
            n = len(vecs[0]) // chips
            for k in range(chips):
                j = (k + 1) % chips
                assert np.array_equal(res[k][j * n:(j + 1) * n].view(np.uint32), ref[j * n:(j + 1) * n].view(np.uint32)), (chips, k, nbc)
            assert not ovf and not stuck and cyc == perf.ring_allreduce_fc_cycles(chips, nbc, bn, bd, lat, credit, rs_only=True), (chips, bn, bd, lat, credit, nbc, cyc)
