"""Independent sign-off re-runs (KLayout sky130A_mr DRC deck, Magic DRC, Netgen LVS, OpenSTA) on the final views of an existing flow run, including a run whose flow verdict was a failure (its
layout exists). usage (where the tools are, e.g. in the LibreLane container): python tools/tpu_signoff_rerun.py <run_dir> --out file.json"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from silicon import flow, signoff

ap = argparse.ArgumentParser(); ap.add_argument("run_dir"); ap.add_argument("--out", required=True)
a = ap.parse_args()
r = flow.parse_run(Path(a.run_dir), 0, 0.0, None)
if not r.metrics or "gds" not in r.artifacts:
    sys.exit("NOT RUN: this run has no final metrics / layout")
rows = [{"check": v.check, "status": v.status, "source": v.source, "detail": v.detail[:300]} for v in signoff.signoff(r)]
for x in rows:
    print(f"{x['check']:28s} {x['status']:8s} {x['source']:10s} {x['detail'][:110]}")
Path(a.out).write_text(json.dumps({"run_dir_name": Path(a.run_dir).name, "note": "verdicts of source 'flow' repeat the flow's metrics; 'rerun' are independent tool invocations on the final views; 'comparison' states whether they agree", "verdicts": rows}, indent=1))
