# Task G: clock speed (criteria written BEFORE building)

Speed on a given model is cycles x clock period. Cycles are near the memory roofline in decode and near full array use in prefill (`docs/TPU.md`), so the largest remaining factor that does not
buy more memory bandwidth or multipliers is the clock period. The core was only ever pushed to a 17 ns target, with the resizer looking at the nominal corner.

Method: iterate with a fast check (LibreLane run stopped after post-CTS resizing, `TPU_FLOW_TO`; ESTIMATE only, routing is not included and has added about 1.4-2 ns before), then confirm the chosen
design with a full post-route 9-corner flow. Baseline and candidate always use the SAME recipe (target period, margins, resizer corners, utilisation, buffer depths).

| id | criterion |
|---|---|
| G1 | every RTL change: bit-exact against numpy int32 (random shapes, edge tiles, throttled memory), cycle model exact or extended, real-model co-simulation |
| G2 | a speed-up is claimed only as (old cycles x old period) / (new cycles x new period), with cycles measured on the same workload and both periods = target - worst register-to-register setup slack over all 9 corners from full post-route runs of the same recipe |
| G3 | input/output-port paths depend on an unspecified interface timing: they are reported separately, never mixed into the period, and a run with any violation is not called signed off |
| G4 | fast-check numbers are labelled estimates and never used for a speed-up claim |
| G5 | area and the vectorless power estimate are reported next to the speed-up |

## Status (2026-12-01, paused)

- v17 and v18 (shorter multiplier/control paths) are bit-exact, cycle-model exact and co-simulated on the 135M model (decode +0.004 % and +0.007 % cycles vs v10). G1 met.
- Pre-routing estimates only (core N=8, 10 ns, `SYNTH_STRATEGY DELAY 0`, reg-to-reg, max_ss): v10 about 11.3 ns, v18 about 9.8 ns. Per G4 these are NOT a speed claim.
- Post-route, same recipe (`results/tpu/v18_core_n8_flow_10ns_delay0.json`): v18 reg-to-reg setup worst -2.893 ns at max_ss, so about 12.9 ns. Not signed off: 33 input-port hold violations at the ss corners (worst -0.518), 27189 max-slew, 19 max-cap, 306 max-fanout violations. Reg-to-reg hold clean in 9 corners. DRC, LVS, XOR, antenna 0. Independent re-runs NOT RUN.
- v10, same recipe: stopped at global routing with congestion (GRT-0116), `results/tpu/v10_core_n8_flow_10ns_delay0_grt_congested.json`. A rerun with `GRT_ALLOW_CONGESTION` true was started and interrupted at the user's request; NO v10 post-route number exists, so NO speed-up is claimed (G2).
- Open: finish the v10 run; test `RUN_POST_GRT_DESIGN_REPAIR` / `RUN_POST_GRT_RESIZER_TIMING` (both false by default) on both versions; worst post-route paths are high-fanout control enables (`u.a_valid`, `u.run`, `u.s1_l`, `u.s1_f`) through long buffer chains, which suggests replicating those registers in RTL. Clock gains become wall-clock gains only if memory bytes per cycle scale with the clock.

## Result: v18 vs v10, post-route, same recipe (2026-12-01)

Core N=8 (MMAX=4, KTMAX=2), 10 ns target, util 35 %, `SYNTH_STRATEGY DELAY 0`, nom/max/min x ss/tt/ff corners. Period = 10 ns - worst reg-to-reg setup slack over 9 corners (max_ss):

| version | worst r2r setup | period | area (um2) | power est. (W, vectorless) | hold r2r | port hold violations | slew viol. |
|---|---|---|---|---|---|---|---|
| v10 | -5.071 | 15.07 ns | 951,646 | 0.214 | +0.067 clean | 152 (worst -0.754) | 17,786 |
| v18 | -2.893 | 12.89 ns | 959,305 | 0.115 | +0.230 clean | 33 (worst -0.518) | 27,189 |

- Clock speed-up, RTL only: 15.07 / 12.89 = **1.17x**. Cycles: decode 8,439,830 (v10) vs 8,440,432 (v18) per token, +0.007 %, measured at N=16 (the co-sim size; the physical core is N=8, so this is not the identical workload). Net speed-up about 1.17x.
- v10 needed `GRT_ALLOW_CONGESTION=true` (global routing congested without it, `v10_core_n8_flow_10ns_delay0_grt_congested.json`); v18 did not. This is the only recipe difference.
- Neither run is signed off (port hold at the ss corners, slew/cap/fanout violations); independent re-runs NOT RUN. Area +0.8 %.
- Projection, not measured: this is wall-clock speed only if memory bytes per cycle scale with the clock; decode is near the memory roofline.
- Older signed-recipe v10 at 17 ns (util 30 %, setup margin 2.4) was about 16.8 ns; that recipe differs, so it is not part of the speed-up.
- Power numbers are vectorless estimates from the flow and vary between runs; do not read the 2x gap as a measurement.

## v19: split the high-fan-out control paths (criteria written before the run, 2026-12-02)

Post-route v18 is limited by control flip-flops driving many loads: activation-buffer address (`a_valid`, `row_last`), the `run` flag, accumulator write-enable/clear (`s1_*`). v19 copies or pre-registers these per lane. Success: G1 with cycle counts IDENTICAL to v18; a speed claim only from a post-route run with the same recipe as the v18 run it is compared with (DELAY 0 + post-GRT repair + allow congestion, `..._grtrepair.json`, r2r -2.193). Cell exclusion (`EXTRA_EXCLUDED_CELLS`) is not part of the recipe: two single runs gave -1.96 and -2.72.

### v19 post-route (2026-12-03)

- First run (`..._grtrepair_merged.json`, r2r -2.155) was invalid: the Slang frontend flattens by default, so the `(* keep_hierarchy *)` copies were merged. `SLANG_ARGUMENTS ["--keep-hierarchy"]` keeps them (all 12 verified in the final netlist). `tools/tpu_flow.py` now refuses to run marked RTL without that flag.
- Valid run (`..._grtrepair_hier.json`): reg-to-reg setup worst -1.106 ns at max_ss (about 11.1 ns period). Worse than v18 `grtrepair` on input-port hold (worst -0.800 vs -0.378 ns, 104 vs 18 at max_ss). Whole-core setup worst -1.546 ns is an input-port path (rst_n). Not signed off.
- No v19-over-v18 speed claim yet: that v18 run lacked `--keep-hierarchy`. v18 and v10 are being rerun with the identical recipe.
- Worst reg-to-reg paths now: inside accumulator bank 3 (s1_f through a slow buffer chain and adder logic), `f_more` to `row`/lane pointers, fetch run flag to outputs.

## Result: v10, v18, v19 with the identical final recipe (2026-12-03)

Core N=8, MMAX=4, KTMAX=2, 10 ns target, DELAY 0 + post-GRT repair + allow congestion + `--keep-hierarchy`. Records: `results/tpu/*_grtrepair_hier.json`.

| RTL | r2r setup worst (max_ss) | period | stdcell area um2 | r2r hold | all-path hold worst | max-slew viol. |
|---|---|---|---|---|---|---|
| v10 | -2.889 | 12.89 ns | 971,771 | +0.121 clean | -0.727 | 7,953 |
| v18 | -2.043 | 12.04 ns | 961,756 | +0.080 clean | -0.526 | 10,817 |
| v19 | -1.106 | 11.11 ns | 967,957 | +0.370 clean | -0.800 | 10,980 |

- v19 over v18: **1.08x** clock, cycles identical. v19 over v10: **1.16x** clock, cycles +0.007 % (N=16 co-sim; the routed core is N=8). v18 over v10 is only 1.07x with this recipe (1.17x with the earlier recipe without repair), so ratios depend on the recipe.
- Confidence: one run per cell. Recipe perturbations on one RTL have moved the result by 0.15 to 0.7 ns, so the 0.94 ns v19-v18 gap is not far above that scatter.
- None signed off: input-port hold, slew, cap and fanout violations; DRC/LVS/XOR/antenna 0; independent re-runs NOT RUN. Memory bandwidth per cycle must scale with the clock for the gain to be wall-clock.

### v20 (2026-12-03): no measured gain

- v20 moved the accumulator clear into the RAM read register (`tpu_ram` port `rclr`), registered the end-of-tile compare and loads the request address every cycle. RTL tests (198 pass) and co-sim: bit-exact, cycles identical to v19 (`results/tpu/v20_cosim_135m_g160.json`).
- Same recipe post-route (`results/tpu/v20_core_n8_flow_10ns_delay0_grtrepair_hier.json`): reg-to-reg setup -1.118 ns against v19's -1.106, i.e. 11.12 vs 11.11 ns. **No speed-up.**
- Why: the next limiter is just as long: the accumulator's write-enable / write-address registers drive the write muxes of the flip-flop RAM. An SRAM macro has no such muxes, so further tuning of these paths would optimise an artifact of the flop buffers.
- SRAM macros in the installed PDK (`sky130_sram_macros`): the three OpenRAM-named macros ship a TT 1.8 V 25 C `.lib` only; `sram_1rw1r_32_256_8_sky130` also has FF and SS at 1.8 V 25 C. None covers ss 100 C 1.6 V, so a core with macros cannot be timed at the corner used here without new characterisation. The smallest of them is far deeper than the N=8 MMAX=4 buffers (about 0.17-0.28 mm2 each).
- `rclr` has no equivalent on these macros; a wrapper would have to register it and mask the output.
