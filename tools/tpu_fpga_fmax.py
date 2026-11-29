"""FPGA timing ESTIMATE for the TPU array or core: Yosys synth_ecp5 + nextpnr-ecp5 (YoWASP wheels or native), placed and routed OUT OF CONTEXT (no I/O pins or pads). The result is the
tool's timing-model estimate for register-to-register paths; nothing ran on hardware. Device, package, speed grade and the target frequency are inputs.
usage: python tools/tpu_fpga_fmax.py <version> <N> <array|core> --device 85k --package CABGA381 --speed 6 --target-mhz 100 [--mmax 64 --ktmax 4] [--seeds 1 2 3] [--out f.json]"""
import argparse, json, math, re, shutil, subprocess, sys, tempfile
from pathlib import Path

HW = Path(__file__).resolve().parents[1] / "hardware" / "tpu"
ap = argparse.ArgumentParser()
ap.add_argument("version"); ap.add_argument("n", type=int); ap.add_argument("top", choices=["array", "core"])
ap.add_argument("--device", required=True); ap.add_argument("--package", required=True); ap.add_argument("--speed", required=True); ap.add_argument("--target-mhz", type=float, required=True)
ap.add_argument("--mmax", type=int, default=64); ap.add_argument("--ktmax", type=int, default=4); ap.add_argument("--seeds", type=int, nargs="*", default=[1, 2, 3]); ap.add_argument("--out")
a = ap.parse_args()


def find(*names):
    for n in names:
        p = shutil.which(n) or shutil.which(n, path=str(Path(sys.executable).parent))
        if p:
            return p
    sys.exit(f"NOT RUN: none of {names} found (pip install yowasp-yosys yowasp-nextpnr-ecp5)")


yosys, pnr = find("yosys", "yowasp-yosys"), find("nextpnr-ecp5", "yowasp-nextpnr-ecp5")
d = Path(tempfile.mkdtemp(prefix="tfpga_"))                       # the WASM builds can only see the working directory
files = sorted(f for f in (HW / a.version).glob("*.v") if f.name != "tpu_multi.v" and (a.top == "core" or f.name in ("tpu_pe.v", "tpu_array.v")))
for f in files:
    shutil.copy(f, d / f.name)
top = "tpu_array" if a.top == "array" else "tpu_core"
params = f"-set N {a.n}" + (f" -set MMAX {a.mmax} -set KTMAX {a.ktmax}" if a.top == "core" else "")
(d / "s.ys").write_text(f"read_verilog -sv {' '.join(f.name for f in files)}\nchparam {params} {top}\nsynth_ecp5 -top {top} -json net.json\n")
r = subprocess.run([yosys, "-q", "-l", "y.log", "s.ys"], cwd=d, capture_output=True, text=True, timeout=3600)
if r.returncode:
    sys.exit("synthesis failed:\n" + (r.stderr + r.stdout)[-2000:])
res = {"kind": "ESTIMATE (nextpnr-ecp5 timing model, out of context, never run on hardware)", "version": a.version, "N": a.n, "top": top, "device": f"LFE5U-{a.device}", "package": a.package, "speed_grade": a.speed,
       "target_mhz": a.target_mhz, "mmax": a.mmax if a.top == "core" else None, "ktmax": a.ktmax if a.top == "core" else None,
       "tool_versions": [subprocess.run([x, "--version" if x == pnr else "-V"], capture_output=True, text=True, cwd=d).stdout.strip() or subprocess.run([x, "--version"], capture_output=True, text=True, cwd=d).stderr.strip() for x in (yosys, pnr)], "seeds": []}
for seed in a.seeds:
    p = subprocess.run([pnr, f"--{a.device}", "--package", a.package, "--speed", a.speed, "--json", "net.json", "--freq", f"{a.target_mhz:g}", "--out-of-context", "--timing-allow-fail", "--seed", str(seed)],
                       cwd=d, capture_output=True, text=True, timeout=3600)
    text = p.stdout + p.stderr
    fm = re.findall(r"Max frequency for clock\s+'[^']*': ([\d.]+) MHz", text)
    row = {"seed": seed, "returncode": p.returncode, "fmax_mhz": float(fm[-1]) if fm and p.returncode == 0 else None}
    util = {m.group(1): [int(m.group(2)), int(m.group(3))] for m in re.finditer(r"Info:\s+(TRELLIS_COMB|TRELLIS_FF|TRELLIS_RAMW|MULT18X18D|DP16KD):\s+(\d+)/\s*(\d+)", text)}
    row["utilisation_used_of_available"] = util
    if p.returncode:
        row["error"] = (re.findall(r"ERROR: (.*)", text) or [text[-300:]])[0]
    res["seeds"].append(row)
    print(row, flush=True)
if a.out:
    Path(a.out).write_text(json.dumps(res, indent=1))
