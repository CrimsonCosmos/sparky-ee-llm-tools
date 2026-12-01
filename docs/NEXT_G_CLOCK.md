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
