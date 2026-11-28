"""Area / power / energy-per-MAC table from flow result files. Everything except the cell area is an ESTIMATE: power is the flow's vectorless figure at the tool's default activity, and energy
per MAC = that power / (MACs x the run's clock), i.e. every MAC busy every cycle. usage: python tools/tpu_ppa_table.py <macs>=<result.json> ... [--out file.json]"""
import json, sys
from pathlib import Path

args = sys.argv[1:]
out = None
if "--out" in args:
    i = args.index("--out"); out = args[i + 1]; del args[i:i + 2]
rows = []
for spec in args:
    macs, f = spec.split("=", 1)
    r = json.loads(Path(f).read_text()); m = r["metrics"]
    clk = r.get("clock_ns") or float(r["run"].split("clock ")[1].split(" ns")[0])
    power = m["power__total"]
    rows.append({"result": Path(f).name, "macs": int(macs), "clock_ns": clk, "stdcell_area_mm2": m["design__instance__area__stdcell"] / 1e6, "ESTIMATE_power_w_vectorless": power,
                 "ESTIMATE_pj_per_mac_at_full_utilisation": power * clk * 1e-9 / int(macs) * 1e12, "ESTIMATE_peak_gmac_per_s": int(macs) / clk,
                 "flow_ok": r["flow_ok"]})
    print(rows[-1])
if out:
    Path(out).write_text(json.dumps({"note": __doc__, "rows": rows}, indent=1))
