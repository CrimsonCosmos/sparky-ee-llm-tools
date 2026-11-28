"""Task D4 projection: per-collective cycles of the ring all-reduce against the reduce-scatter-only (sequence-parallel, int8 all-gather) variant. Link figures are INPUTS.
usage: python tools/tpu_seqpar.py --link 64 --rows 64 --hidden 4096 --group-cols 160 [--tp 2 4 8] [--out f.json]"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tpu import perf, scaleout

ap = argparse.ArgumentParser()
ap.add_argument("--link", type=int, required=True, help="link bytes per core cycle (assumption)"); ap.add_argument("--rows", type=int, required=True); ap.add_argument("--hidden", type=int, required=True)
ap.add_argument("--group-cols", type=int, required=True); ap.add_argument("--tp", type=int, nargs="*", default=[2, 4, 8]); ap.add_argument("--out")
a = ap.parse_args()
res = {"kind": "PROJECTION from ring cycle laws that are exact against the RTL; ideal links (no latency); requires on-chip norm and requantisation, which do not exist",
       "assumed_link_bytes_per_cycle": a.link, "rows": a.rows, "hidden": a.hidden, "group_cols": a.group_cols, "tp": {}}
for tp in a.tp:
    link = scaleout.Link(bytes_per_cycle=a.link, latency=0, credit_beats=1 << 30)
    full = scaleout.collective_cycles(link, tp, a.rows, a.hidden)
    sp = scaleout.sequence_parallel_collective_cycles(link, tp, a.rows, a.hidden, a.group_cols)
    res["tp"][tp] = {"allreduce_cycles": full, "sequence_parallel_cycles": sp, "ratio": sp / full}
    print(f"TP={tp}: all-reduce {full} cycles, reduce-scatter + int8 all-gather {sp} cycles ({100 * sp / full:.1f} %)")
if a.out:
    Path(a.out).write_text(json.dumps(res, indent=1))
