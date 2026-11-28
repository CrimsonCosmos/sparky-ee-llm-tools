"""Pre-layout synthesised standard-cell area of the TPU array (Yosys + abc, sky130 hd, no place and route): for RELATIVE comparison of micro-architectures only.
usage (where yosys and the PDK are available, e.g. inside the LibreLane container): python tools/tpu_synth_area.py <N> <version[:R]> ... [--out file.json]"""
import json, re, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from silicon import toolchain

args = sys.argv[1:]
out = args[args.index("--out") + 1] if "--out" in args else None
if out:
    i = args.index("--out"); del args[i:i + 2]
n, specs = int(args[0]), args[1:]
corner = "tt_025C_1v80"
root = toolchain.pdk_root()
lib = next(iter(sorted(root.glob(f"**/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__{corner}.lib"))), None) if root else None
yosys = toolchain.which("yosys")
if not (lib and yosys):
    sys.exit("NOT RUN: yosys or the sky130A liberty file is not available")
res = {"N": n, "corner_library": corner, "kind": "pre-layout synthesis estimate (no clock tree, no buffering, no wires)", "designs": {}}
for spec in specs:
    version, _, r = spec.partition(":")
    hw = Path(__file__).resolve().parents[1] / "hardware" / "tpu" / version
    d = Path(tempfile.mkdtemp(prefix="tarea_"))
    par = f"-set R {r} " if r else ""
    (d / "s.ys").write_text(f"""read_verilog -sv {hw}/tpu_pe.v {hw}/tpu_array.v
chparam -set N {n} {par}tpu_array
synth -flatten -top tpu_array
dfflibmap -liberty {lib}
abc -liberty {lib}
opt_clean -purge
tee -o {d}/stat.txt stat -liberty {lib}
""")
    p = subprocess.run([yosys, "-q", str(d / "s.ys")], capture_output=True, text=True, env=toolchain.env())
    if p.returncode:
        sys.exit(p.stderr[-1500:])
    text = (d / "stat.txt").read_text()
    area = float(re.findall(r"Chip area for (?:top )?module.*?:\s*([\d.]+)", text)[-1])
    flops = sum(int(c) for c, name in re.findall(r"^\s+(\d+)\s+(?:[\d.E+]+\s+)?(sky130_fd_sc_hd__\S+)", text, re.M) if "__df" in name or "__edf" in name or "__sdf" in name)
    res["designs"][spec] = {"area_um2": area, "flip_flops": flops, "area_um2_per_pe": area / (n * n)}
    print(spec, res["designs"][spec], flush=True)
if out:
    Path(out).write_text(json.dumps(res, indent=1))
