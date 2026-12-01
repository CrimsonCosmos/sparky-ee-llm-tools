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
