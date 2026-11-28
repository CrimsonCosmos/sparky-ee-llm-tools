# Task B: physical design (criteria written BEFORE running the flows)

Tooling: LibreLane 3.0.17's own container image, native arm64, through `tools/tpu_flow_docker.sh` (same pinned tool versions as the earlier amd64 runs). Because the host differs, the first run
re-runs the signed-off 8x8 array recipe; its metrics are compared with `results/tpu/v7_array_n8_flow_17ns_signoff_clean.json` and any difference is reported.

A run is **signed off** only if: flow ok; Magic DRC 0 and KLayout DRC 0; Netgen LVS clean; antenna 0; setup and hold slack >= 0 in all 9 PVT corners; and the independent re-runs
(`silicon.signoff`: KLayout `sky130A_mr` deck, Magic, Netgen, OpenSTA) agree. A step that did not run is NOT RUN, never a pass. Max-slew / max-cap violations are reported per corner
next to every verdict. Power, area and energy/MAC are labelled estimates (vectorless activity).

| id | criterion |
|---|---|
| B0 | the container flow reproduces the signed-off v7 N=8 array verdict |
| B1 | N=16 array and v10 core (N=8; N=16 core if memory allows) through the flow with the 17 ns recipe; every run's all-corner metrics saved in `results/tpu/`, passing or not, with the reason |
| B2 | activation buffer and accumulators on SRAM macros (PDK `sky130_sram_macros`, OpenRAM-generated), RTL change tested bit-exact + cycle model + co-simulation first; stated plainly which checks do not run with these macros and that they ship ONE Liberty corner (macro timing at other corners is NOT characterised, so such a run cannot be called 9-corner signed off) |
| B3 | the core's ff-corner hold residue (-0.02 ns) removed with all 9 corners clean |
| B4 | independent re-runs on the core |
| B5 | v13 ring all-reduce node through the flow |
| B6 | table of area / power / energy per MAC in `docs/TPU.md`, labelled as estimates |

Host limits that may bind: the Docker VM has 8 GB of RAM; a run needs 4-6 GB of disk (checked before every run).
