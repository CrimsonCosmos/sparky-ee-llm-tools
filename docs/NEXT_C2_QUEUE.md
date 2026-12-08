# C2: command queue with a double-buffered activation buffer

Written before any RTL (2026-12-07).

## What it is
v21 = v20 plus two command slots, each with its own activation-buffer bank. The host fills the free bank and issues the next command while the previous one runs; weight requests, tiles and the pipeline drain of consecutive commands overlap. Port list unchanged: abuf writes go to the bank of the next command, and the host writes only while `cmd_ready`.

## What it can gain at most (ESTIMATE, before building)
From the RTL-validated v20 cycle model plus the activation-fill cycles, against a floor of "array or weight port always busy" (`tiles x max(M, N)`), SmolLM2-135M decode step, zero memory latency, every GEMM independent and the host infinitely fast, so real gains are lower:

| N, arrays | B=1 ctx=19 | B=8 ctx=128 | B=64 ctx=1024 |
|---|---|---|---|
| 8, 1 | 0.2 % | 1.3 % | 1.7 % |
| 16, 1 | 0.3 % | 1.8 % | 2.7 % |
| 16, 4 | 1.3 % | 7.0 % | 10.1 % |
| 128, 1 | 7.9 % | 24.7 % | 20.6 % |

The earlier "about 3 % at N=16" in `TPU_GAP.md` holds only for the largest batch; for the B=1 co-simulation workload the ceiling is 0.3 %.

## Success criteria
1. Bit-exact: the existing single-command tests pass on v21 unchanged, and new queued streams (random shapes including edge tiles, M=1, one-tile commands, K groups, throttled and delayed memory) match numpy int32 with 0 mismatches. A deliberately broken queue must fail them.
2. A cycle model of the queued schedule equals the RTL for integer cycles-per-beat; the single-command cost against v20 is reported.
3. Gain MEASURED in RTL simulation on the 135M decode GEMM shapes with the data dependencies respected (the host waits for all results of a stage before issuing the next), activation fill included on both sides. Host compute time is zero in this measurement and that is stated.
4. Co-simulation of the real model on v21: 0 mismatches.
5. No clock or area claim without a routed run. The second activation bank doubles activation-buffer memory.

## Result (2026-12-07)

v21 (`hardware/tpu/v21`), harness `hardware/tpu/tb/harness_queue.cpp`, model `perf.queued_cycles`, tool `tools/tpu_queue_bench.py`, records `results/tpu/c2_queue_*.json`.

**MEASURED in RTL simulation** (SmolLM2-135M decode-step shapes with random operands, N=16, dependencies respected, activation fill included, host compute time zero; every result checked against numpy int32, 0 mismatches):

| batch, ctx | arrays | memory latency | v20 cycles | v21 cycles | gain |
|---|---|---|---|---|---|
| 1, 19 | 1 | 0 | 8,455,048 | 8,442,088 | 1.002x |
| 8, 128 | 1 | 0 | 9,313,757 | 9,200,807 | 1.012x |
| 64, 1024 | 1 | 0 | 83,077,717 | 81,215,167 | 1.023x |
| 8, 128 | 1 | 100 | 9,477,206 | 9,218,726 | 1.028x |
| 1, 19 | 4* | 0 | 2,136,904 | 2,123,944 | 1.006x |
| 8, 128 | 4* | 0 | 2,457,053 | 2,344,103 | 1.048x |
| 8, 128 | 4* | 100 | 2,620,502 | 2,362,682 | 1.109x |

\* one array simulated with its share of the output columns; there is no queued `tpu_multi`.

**PROJECTED at N=128 (cycle models only, no RTL run at this size):** 1.04x (batch 1), 1.28x (batch 8), 1.25x (batch 64), 1.37x (batch 8, latency 100), 1.64x (batch 8, 4 arrays).

Criteria: 1 met (existing tests unchanged; queued streams at N=2 and N=8 with throttled and delayed memory; four deliberately broken variants fail). 2 met (model equal to RTL for integer cycles per beat, in the tests and in every stage of the benchmark; a single command costs the same cycles as v20). 3 met (table). 4 met (`results/tpu/v21_cosim_135m_g160.json`, 903 GEMMs, 0 mismatches). 5: **not routed**, so the effect on clock period and area is unknown.

Limits: the gains assume a host that adds no time between stages and a memory system that accepts the second weight request while the first is still being answered. The activation buffer is twice as large. At N=16 with one array the gain (0.2 to 2.8 %) is smaller than the difference a routed clock period could make in either direction.
