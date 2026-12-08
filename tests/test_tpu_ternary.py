"""v22: 2-bit weight digits. Ternary GEMMs in one pass and int8 GEMMs as four digit planes, both against numpy int32 matmul."""
import numpy as np
import pytest
from silicon import toolchain
from tpu import perf, rtl

pytestmark = pytest.mark.skipif(not toolchain.which("verilator"), reason="NOT RUN: verilator unavailable")
MMAX, KTMAX = 32, 6


def random_run(sim, n, rng, trials, ternary, group=False):
    bad = 0
    for t in range(trials):
        m = int(rng.integers(1, 5)) if t % 2 else int(rng.integers(1, 70))        # half the cases have few rows: tiles hand over fastest there
        k, nn = int(rng.integers(1, n * KTMAX + 1)), int(rng.integers(1, 60))
        x = rng.integers(-128, 128, (m, k), dtype=np.int8)
        w = rng.integers(-1, 2, (k, nn), dtype=np.int8) if ternary else rng.integers(-128, 128, (k, nn), dtype=np.int8)
        if t % 7 == 0:
            x[:] = -128 if t % 14 else 127                                          # extremes: widest partial sums
            w[:] = 1 if ternary else -128 if t % 14 else 127
        gk = int(rng.integers(1, 4)) if group else 0
        out = sim.gemm(x, w, group_tiles=gk)
        if gk:
            ref = np.stack([x[:, k0:k0 + gk * n].astype(np.int32) @ w[k0:k0 + gk * n].astype(np.int32) for k0 in range(0, ((k + n - 1) // n) * n, gk * n)])
        else:
            ref = x.astype(np.int32) @ w.astype(np.int32)
        bad += not np.array_equal(out, ref)
    return bad


@pytest.mark.parametrize("n", [4, 8, 16])
@pytest.mark.parametrize("ternary", [True, False])
def test_bit_exact_throttled(n, ternary, tmp_path):
    exe = rtl.build_harness(rtl.TERNARY, n, MMAX, KTMAX, tmp_path)
    for i, (bw, lat) in enumerate([((1, 1), 0), ((1, 2), 3), ((3, 4), 7), ((1, 3), 20), ((1, 1), 11)]):
        sim = rtl.Sim(exe, MMAX, bw, lat, n=n, digits=True)
        try:
            assert random_run(sim, n, np.random.default_rng(10 * n + i), 40, ternary) == 0, (n, bw, lat)
            assert random_run(sim, n, np.random.default_rng(90 + i), 10, ternary, group=True) == 0, (n, bw, lat, "groups")
        finally:
            sim.close()


def test_without_the_write_rule_results_are_wrong(tmp_path):
    exe = rtl.build_harness(rtl.TERNARY, 8, MMAX, KTMAX, tmp_path, hazard_check=False)
    sim = rtl.Sim(exe, MMAX, (1, 1), 0, n=8, digits=True)
    try:
        assert random_run(sim, 8, np.random.default_rng(5), 60, True) > 0
    finally:
        sim.close()


@pytest.mark.parametrize("n", [4, 8, 16])
def test_cycle_model_equals_rtl(n, tmp_path):
    exe = rtl.build_harness(rtl.TERNARY, n, MMAX, KTMAX, tmp_path)
    rng = np.random.default_rng(1000 + n)
    for bw, lat in [((1, 1), 0), ((1, 2), 0), ((1, 1), 13), ((1, 4), 0), ((1, 3), 5), ((1, 8), 0), ((3, 4), 11)]:
        sim = rtl.Sim(exe, MMAX, bw, lat, n=n, digits=True)
        core = perf.core_for(rtl.TERNARY, n=n, mmax=MMAX, bn=bw[0], bd=bw[1], lat=lat)
        try:
            for t in range(24):
                m = int(rng.integers(1, 5)) if t % 2 else int(rng.integers(1, 70))
                k, nn = int(rng.integers(1, n * KTMAX + 1)), int(rng.integers(1, 60))
                c0 = sim.cycles
                sim.gemm(rng.integers(-128, 128, (m, k), dtype=np.int8), rng.integers(-1, 2, (k, nn), dtype=np.int8))
                got, pred = sim.cycles - c0, perf.gemm_cycles(core, m, k, nn)
                if bw[0] == 1:
                    assert got == pred, (n, bw, lat, m, k, nn, got, pred)
                else:
                    assert abs(got - pred) <= max(2, 0.01 * got), (n, bw, lat, m, k, nn, got, pred)
        finally:
            sim.close()


@pytest.mark.parametrize("n", [4, 16])
def test_signed_two_bit_matrix_takes_one_pass(n, tmp_path):
    """Weights using the whole signed digit range -2..1 (the output layer's first pass, tpu.head): exact, in the cycles of ONE pass."""
    sim = rtl.Sim(rtl.build_harness(rtl.TERNARY, n, MMAX, KTMAX, tmp_path), MMAX, n=n, digits=True)
    core = perf.core_for(rtl.TERNARY, n=n, mmax=MMAX)
    rng = np.random.default_rng(n)
    try:
        for t in range(40):
            m, k, nn = int(rng.integers(1, MMAX + 1)), int(rng.integers(1, n * KTMAX + 1)), int(rng.integers(1, 60))
            x = rng.integers(-128, 128, (m, k), dtype=np.int8)
            w = rng.integers(-2, 2, (k, nn), dtype=np.int8)
            if t % 5 == 0:
                x[:], w[:] = -128, -2
            c0 = sim.cycles
            assert np.array_equal(sim.gemm(x, w), x.astype(np.int32) @ w.astype(np.int32)), (m, k, nn)
            assert sim.cycles - c0 == perf.gemm_cycles(core, m, k, nn), (m, k, nn)
    finally:
        sim.close()
