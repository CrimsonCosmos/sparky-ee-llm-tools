"""The scale-out projection composed from validated components must reproduce the MEASURED multi-chip co-simulation (reference = the json written by tools/tpu_cluster.py, not the model)."""
import json
from pathlib import Path
import pytest
from tpu import perf, scaleout

RES = Path(__file__).resolve().parents[1] / "results" / "tpu"


@pytest.mark.parametrize("fname,model,tp", [("cluster_smollm2_135m_tp3.json", "smollm2-135m", 3), ("cluster_smollm2_360m_tp5.json", "smollm2-360m", 5), ("cluster_smollm2_135m_tp3_allreduce_rtlring.json", "smollm2-135m", 3)])
def test_projection_matches_measured_cluster(fname, model, tp):
    f = RES / fname
    if not f.exists():
        pytest.skip("NOT RUN: measured cluster result not present")
    r = json.loads(f.read_text())
    chip = scaleout.Chip(n=16, cores=r["cores_per_chip"])
    link = scaleout.Link(bytes_per_cycle=r["link_bytes_per_cycle"], reduce=r.get("reduce", "gather"))
    # decode: ctx grows from prefill+1 ... ; measured cycles/token averages the decode steps after the first token
    n_dec = r["decode_tokens"] - 1
    total = 0
    for i in range(n_dec):
        s = scaleout.decode_step(chip, link, scaleout.MODELS[model], tp, 1, 1, r["prefill"] + i + 1)
        total += s["step_cycles"]
    meas = r["cluster"]["decode_cycles_per_token"] * n_dec
    assert abs(total - meas) <= 0.01 * meas, (total, meas)


def test_sequence_parallel_projection_composes_the_two_ring_laws():
    """Hand check for an ideal 16-byte link: payload bytes of the variant are (4 + 1 + overhead)/8 of the all-reduce's, so for long vectors its cycle ratio tends to that."""
    link = scaleout.Link(bytes_per_cycle=16, latency=0, credit_beats=1 << 30)
    rows, hidden, g, tp = 64, 4096, 160, 4
    full = scaleout.collective_cycles(link, tp, rows, hidden)
    sp = scaleout.sequence_parallel_collective_cycles(link, tp, rows, hidden, g)
    all_reduce_bytes = 2 * (tp - 1) * rows * hidden * 4 / tp                     # per link: reduce-scatter + float all-gather
    variant_bytes = (tp - 1) * rows * hidden * 4 / tp + (tp - 1) * rows / tp * (hidden + 4 * 26)
    assert abs(sp / full - variant_bytes / all_reduce_bytes) < 0.01
    with pytest.raises(ValueError):
        scaleout.sequence_parallel_collective_cycles(link, tp, 3, hidden, g)
