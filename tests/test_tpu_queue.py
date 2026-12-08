"""C2 command queue (v21): streams of GEMM commands issued back to back must give the exact integer results (numpy int32 is the reference), on throttled and delayed memory, and v20 run through the
same harness is the baseline it must not be slower than."""
import numpy as np
import pytest
from silicon import toolchain
from tpu import perf, rtl

pytestmark = pytest.mark.skipif(not toolchain.which("verilator"), reason="NOT RUN: verilator unavailable")


def reference(x, w, n, gk):
    kt = -(-x.shape[1] // n)
    step = (gk or kt) * n
    return np.stack([x[:, i:i + step].astype(np.int32) @ w[i:i + step].astype(np.int32) for i in range(0, x.shape[1], step)])


def stream(rng, n, mmax, ktmax, count, barriers):
    cmds = []
    for _ in range(count):
        small = rng.random() < 0.5                                   # many tiny commands: single row, single tile
        m = int(rng.choice([1, 1, 2, 3])) if small else int(rng.integers(1, mmax + 1))
        k = int(rng.integers(1, n + 1)) if small and rng.random() < 0.5 else int(rng.integers(1, n * ktmax + 1))
        nn = int(rng.integers(1, n + 1)) if small and rng.random() < 0.5 else int(rng.integers(1, 5 * n))
        gk = int(rng.choice([0, 0, 1, 2, 3]))
        x = rng.integers(-128, 128, (m, k), dtype=np.int8)
        w = rng.integers(-128, 128, (k, nn), dtype=np.int8)
        cmds.append((x, w, gk, barriers and rng.random() < 0.3))
    return cmds


@pytest.mark.parametrize("n", [2, 8])
def test_queued_streams_bit_exact(n, tmp_path):
    exe = rtl.build_queue_harness("v21", n, 16, 4, tmp_path)
    rng = np.random.default_rng(11 + n)
    for bw, lat in [((1, 1), 0), ((1, 3), 0), ((1, 1), 40), ((3, 4), 7), ((1, 1), 1)]:
        sim = rtl.QueueSim(exe, n, bw, lat)
        try:
            for barriers in (False, True):                           # two lists on the same core: the slot order carries over
                cmds = stream(rng, n, 16, 4, 60, barriers)
                outs, _ = sim.run(cmds)
                for i, ((x, w, gk, _b), got) in enumerate(zip(cmds, outs)):
                    assert np.array_equal(got, reference(x, w, n, gk)), (n, bw, lat, barriers, i, x.shape, w.shape, gk)
        finally:
            sim.close()


def test_queue_is_faster_than_one_command_at_a_time(tmp_path):
    n = 8
    rng = np.random.default_rng(3)
    cmds = stream(rng, n, 16, 4, 80, False)
    cycles = {}
    for v in ("v20", "v21"):
        sim = rtl.QueueSim(rtl.build_queue_harness(v, n, 16, 4, tmp_path / v), n)
        try:
            outs, cycles[v] = sim.run(cmds)
        finally:
            sim.close()
        assert all(np.array_equal(o, reference(x, w, n, gk)) for (x, w, gk, _b), o in zip(cmds, outs)), v
    assert cycles["v21"] < cycles["v20"], cycles


@pytest.mark.parametrize("n", [2, 8])
def test_queued_cycle_model_equals_rtl(n, tmp_path):
    exe = rtl.build_queue_harness("v21", n, 16, 4, tmp_path)
    rng = np.random.default_rng(23)
    for bw, lat in [((1, 1), 0), ((1, 3), 0), ((1, 1), 40), ((1, 2), 7), ((1, 4), 13)]:
        sim = rtl.QueueSim(exe, n, bw, lat)
        core = perf.core_for("v21", n=n, bn=bw[0], bd=bw[1], lat=lat)
        try:
            for count, barriers in [(1, False), (2, False), (1, False), (3, True), (40, False), (40, True)]:
                cmds = stream(rng, n, 16, 4, count, barriers)
                _, got = sim.run(cmds)
                assert got == perf.queued_cycles(core, [(x.shape[0], x.shape[1], w.shape[1], b) for x, w, _g, b in cmds]), (n, bw, lat, count, barriers)
        finally:
            sim.close()
