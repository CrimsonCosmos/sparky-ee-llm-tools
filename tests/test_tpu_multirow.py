"""v15: several weight rows per beat with two shadow banks per PE. Reference: numpy int32 matmul."""
import numpy as np
import pytest
from silicon import toolchain
from tpu import perf, rtl

pytestmark = pytest.mark.skipif(not toolchain.which("verilator"), reason="NOT RUN: verilator unavailable")
N, MMAX, KTMAX = 8, 32, 6


def random_run(sim, rng, trials, group=False):
    bad = 0
    for t in range(trials):
        m = int(rng.integers(1, 5)) if t % 2 else int(rng.integers(1, 70))        # half the cases have few rows: that is where tiles hand over fastest
        k, n = int(rng.integers(1, N * KTMAX + 1)), int(rng.integers(1, 60))
        x = rng.integers(-128, 128, (m, k), dtype=np.int8); w = rng.integers(-128, 128, (k, n), dtype=np.int8)
        gk = int(rng.integers(1, 4)) if group else 0
        out = sim.gemm(x, w, group_tiles=gk)
        if gk:
            ref = np.stack([x[:, k0:k0 + gk * N].astype(np.int32) @ w[k0:k0 + gk * N].astype(np.int32) for k0 in range(0, ((k + N - 1) // N) * N, gk * N)])
        else:
            ref = x.astype(np.int32) @ w.astype(np.int32)
        bad += not np.array_equal(out, ref)
    return bad


@pytest.mark.parametrize("r", [1, 2, 4, 8])
def test_multirow_bit_exact_throttled(r, tmp_path):
    exe = rtl.build_harness("v15", N, MMAX, KTMAX, tmp_path, rows_per_beat=r)
    for i, (bw, lat) in enumerate([((1, 1), 0), ((1, 2), 3), ((3, 4), 7), ((1, 3), 20), ((1, 1), 11)]):
        sim = rtl.Sim(exe, MMAX, bw, lat, n=N)
        try:
            assert random_run(sim, np.random.default_rng(10 * r + i), 40) == 0, (r, bw, lat)
            assert random_run(sim, np.random.default_rng(90 + i), 10, group=True) == 0, (r, bw, lat, "groups")
        finally:
            sim.close()


@pytest.mark.parametrize("r", [2, 4])
def test_without_the_write_rule_results_are_wrong(r, tmp_path):
    """The hazard is real and these tests can see it: the same random cases fail when the per-beat rule is removed."""
    exe = rtl.build_harness("v15", N, MMAX, KTMAX, tmp_path, rows_per_beat=r, hazard_check=False)
    sim = rtl.Sim(exe, MMAX, (1, 1), 0, n=N)
    try:
        assert random_run(sim, np.random.default_rng(10 * r), 40) > 0
    finally:
        sim.close()


@pytest.mark.parametrize("r", [1, 2, 4, 8])
def test_two_bank_cycle_model_equals_rtl(r, tmp_path):
    exe = rtl.build_harness("v15", N, MMAX, KTMAX, tmp_path, rows_per_beat=r)
    rng = np.random.default_rng(1000 + r)
    for bw, lat in [((1, 1), 0), ((1, 2), 0), ((1, 1), 13), ((1, r), 0), ((1, 3), 5), ((1, 8), 0), ((3, 4), 11)]:
        sim = rtl.Sim(exe, MMAX, bw, lat, n=N)
        core = perf.core_for("v15", n=N, mmax=MMAX, bn=bw[0], bd=bw[1], lat=lat, rows_per_beat=r)
        try:
            for t in range(24):
                m = int(rng.integers(1, 5)) if t % 2 else int(rng.integers(1, 70))
                k, n = int(rng.integers(1, N * KTMAX + 1)), int(rng.integers(1, 60))
                c0 = sim.cycles
                sim.gemm(rng.integers(-128, 128, (m, k), dtype=np.int8), rng.integers(-128, 128, (k, n), dtype=np.int8))
                got, pred = sim.cycles - c0, perf.gemm_cycles(core, m, k, n)
                if (N // r * bw[1]) % bw[0] == 0 and bw[0] == 1:
                    assert got == pred, (r, bw, lat, m, k, n, got, pred)
                else:
                    assert abs(got - pred) <= max(2, 0.01 * got), (r, bw, lat, m, k, n, got, pred)
        finally:
            sim.close()
