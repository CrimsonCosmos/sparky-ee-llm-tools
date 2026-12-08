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
