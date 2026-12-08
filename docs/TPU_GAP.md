# How far is this TPU from modern inference TPUs, and what closes the gap

All "ours" numbers come from RTL simulation or the sky130 flow in this repo (`docs/TPU.md`, `results/tpu/`). Published numbers are from Google's own documentation (links at the end) and were NOT re-measured; clock and process-related factors that are not in those pages are marked as assumptions.

## 1. Size of the gap
| | this TPU (N=16, sky130) | TPU v1 (2015) | TPU v5e | TPU v7 "Ironwood" |
|---|---|---|---|---|
| int8 / fp8 MACs | 256 | 65,536 | 4 MXUs per chip, 393 TOPS int8 peak | 4,614 TFLOPs fp8 peak |
| peak ops | ~0.036 TOPS at an assumed 70 MHz | 92 TOPS | 393 TOPS | ~4,600 TFLOPs |
| memory | weight port N bytes/cycle = ~1.1 GB/s at 70 MHz (model, not DRAM) | 28 MiB on-chip + DDR | 16 GB HBM, 819 GB/s | 192 GB HBM, ~7.4 TB/s |
| ratio (peak ops) | 1x | ~2,500x | ~10,900x | ~130,000x |
| ratio (memory bandwidth) | 1x | - | ~730x | ~6,700x |

Decomposition of the v5e peak ratio (about 10,900x): 256x from MAC count alone (65,536 vs 256); the remaining ~43x is clock frequency times any per-cell int8 rate advantage (Google's clock is not in the pages I read, so I do not split it further). Process node (130 nm vs a modern node) is the main driver of both area per MAC and clock; it is not an architecture lever and cannot be closed here.

What the gap is NOT: utilisation. On the workloads run here the design reaches 99.9 % array utilisation in prefill and 99.7 % of the memory roofline in decode (v6); published utilisation numbers for production TPUs are workload dependent and I did not find a comparable figure, so I make no claim either way. The remaining gap is scale (MACs, clock, bandwidth, memory hierarchy), which the architecture can be extended to but not simulated at full size on this machine.

## 2. Levers, measured or projected (one row each; "measured" = RTL co-simulation of SmolLM2-135M, every GEMM bit-exact against numpy int32)
| lever | status | effect |
|---|---|---|
| weight double-buffering with swap tag on the activation wavefront (v2) | measured | prefill 24 % -> 80 %, decode cycles/token 27.0 M -> 10.6 M |
| one streaming weight request per GEMM + backpressure (v3) | measured | decode 93.5 % of roofline |
| registered product, multiplier and accumulate in separate stages (v4) | measured by RTL tests + pre-layout STA | slow-corner reg-to-reg path at N=8: -10.2 ns -> -2.3 ns slack at a 12 ns target (about 8 ns of cycle time); array latency +1 cycle |
| in-array partial sums only 16+log2 N bits wide instead of 32 (v5) | measured (RTL tests, synthesis) | synthesised area -12 % (326k -> 288k um^2 at N=8), shorter adder |
| zero-bubble tile hand-over (v6): swap decided in the cycle of the last weight beat | measured | decode 93.5 % -> 99.3 % of roofline, 9.29 M -> 8.74 M cycles/token; with GQA grouping 99.7 %, 8.52 M |
| GQA-grouped attention (rep query heads become rows of one GEMM) | measured | GEMMs 2253 -> 1173, bit-exact, KV streamed once per group; -2.5 % decode cycles at 128-token context (grows with context) |
| batching sequences (M = B on every weight GEMM) | measured | decode compute utilisation 5.8 % (B=1) -> 81 % (B=16, v3) -> 85.8 % (B=16, v6 + GQA grouping; 23,958 GEMMs bit-exact, 615 k cycles/token, 91.5 % of roofline) |
| reset hygiene (v7): no reset on data-path flops, local registered reset | RTL-tested; post-layout effect pending (flow v7 running) | v5's worst post-route slow-corner path was `rst_n` fanning out to ~2600 flop resets, not the multiplier |
| scale-out: K arrays with their own weight ports splitting the output columns (v8 `tpu_multi`) | measured | SmolLM2-135M decode (GQA, v8, N=16): 8.44 M -> 4.23 M -> 2.13 M cycles/token for K = 1, 2, 4 (1.99x, 3.97x), bit-exact, 99.0-99.7 % of each configuration's memory roofline; also cycle-model checked |
| K-group quantisation (v9): core emits one int32 partial sum per group of K tiles, host applies per-group scales | measured on RTL | perplexity degradation +1.60 % -> +0.27 % (1025 tokens); no array-cycle cost; output vectors x(number of groups). Turns the thin W8A8 quality margin into a comfortable one |
| fused projections (q/k/v and gate/up as single wider GEMMs, host-side, bit-identical) | measured | GEMMs 1173 -> 903 per 128-token-context run (-23 %), decode 8,523,499 -> 8,520,169 cycles/token (-0.04 % at N=16; the saving is per-command overhead and activation-buffer fills, which grows with array size) |
| ternary weights (BitNet b1.58) on a 2-bit-digit array (v22) | real 2B model co-simulated (every matrix product bit-exact); speed-up over int8 measured on one layer's block GEMMs, modelled for the whole step; not routed | 4.00x fewer cycles on block GEMMs at equal bytes/cycle, 2.83x per decode step with the int8 output layer; array 2.3x smaller in synthesis; 53.2 M cycles per decode step on the real model; int8 attention and output layer -0.4 % perplexity (`docs/NEXT_H_TERNARY.md`) |
| two-stage output layer for BitNet: 2-bit rotated first pass on v22, exact candidates on the host | real model co-simulated; quality on 6144 held-out positions; missed-mass bar FAILED | 4.6x fewer output-layer bytes; decode step 1.50x faster in RTL (1.43x with the host's candidate reads charged); top token matches float 99.7-99.98 % (int8 layer 97-98 %) (`docs/NEXT_I_OUTPUT_LAYER.md`) |
| speculative decoding for BitNet on v22 (guesses copied from the context, no draft model) | greedy tokens identical on 24 held-out requests; RTL co-simulated (bit-exact, cycle model error 0); speed-up MODELLED; 1.5x bar FAILED | 1.46x fewer cycles per token on copy-heavy requests, 1.04x on open-ended; ceiling 3.45x (`docs/NEXT_J_SPECULATIVE.md`) |
| clock: fewer-gate control and multiplier paths, split high-fan-out control (v17-v19) | measured post-route at core N=8, one run per version, NOT signed off | worst reg-to-reg period v10 12.89 -> v18 12.04 -> v19 11.11 ns (1.16x v10 to v19) with one recipe; cycles +0.007 % (N=16 co-sim). Needs memory bytes/cycle to scale with the clock (`docs/NEXT_G_CLOCK.md`) |
| tolerance to memory latency | measured | 100-cycle latency costs 0.8 % of decode; 400 cycles ~3 %: command prefetch is not worth building at this scale |
| 4-bit weights (RTN, per-group scales) to halve weight bytes | **rejected on quality**: +27 % (group 32) to +45 % (group 128) perplexity on this model (1025 tokens, `tools/tpu_w4.py`); would need GPTQ/AWQ-class calibration, not available here |
| pipelined commands (hide ~2N+4 fill/drain per GEMM) | projection (cycle-model what-if, `tools/tpu_levers.py`) | ~0.05 % at N=16, 1.24-1.3x at N=128 x4 where thousands of tiny attention GEMMs dominate |
| multi-row weight write with two shadow banks per PE (v15) | measured | SmolLM2-135M, N=16, 16 sequences: decode **1.00x at equal memory bandwidth**, 1.06x with a 2x-wider weight port (2 rows/beat), 1.07x with 4x (4 rows/beat); prefill unchanged. Below the 1.12x projected earlier. Array area +11 % (second bank, R=1) / +12 % (R=2) / +15 % (R=4), N=8 pre-layout synthesis |

The cycle model (`src/tpu/perf.py`) reproduces the RTL cycle counts exactly for integer beats-per-tile and within max(2 cycles, 1 %) otherwise (`tests/test_tpu_perf.py`), and reproduces the measured full-network decode cycles of the co-simulation to the cycle. The projection rows reuse that model with the lever's assumed behaviour; they are NOT implemented in RTL.

## 3. Scaled projections (assumptions are inputs; `tools/tpu_gap.py`)
Llama-3-8B-class int8, batch 64, 1024-token context, validated-model schedule: the as-built design would need ~31 s per decode step (2 tokens/s); N=128 x4 arrays at an ASSUMED 1 GHz and 512 GB/s gives ~45 ms/step (~1,400 tokens/s); a v5e-class chip is bounded by HBM at <= ~100 steps/s for 8 GB of weights (published bandwidth), i.e. a few thousand tokens/s at batch 64 before KV traffic. At scale the schedule is limited by (i) tile weight load of N cycles vs batch rows and (ii) KV-cache streaming in attention, which is matrix-vector work that a weight-stationary array uses at 4/128 row occupancy.

## 4. Status of the levers and what is left, ranked
Done and measured (RTL, bit-exact): v2 shadow weights, v3 streaming fetch, v4 registered product, v5 narrow partial sums, v6 zero-bubble hand-over, v7 reset hygiene, v8 multi-array scale-out, v9 K-group partial sums (quality), v10 pipelined accumulator (whole-core timing), GQA grouping, fused projections; two open-weight models run (SmolLM2-135M and -360M). Rejected on evidence: 4-bit RTN weights, activation clipping, MSE weight scales, memory-latency hiding at this scale.
Scale-out beyond one chip is documented in `docs/TPU_SCALEOUT.md` (measured on 3 and 5 RTL chips, projected beyond).
Open, in order of expected value:
1. (done: multi-row weight write, section 5. At N=128 x4 the earlier 1.4-1.7x remains a PROJECTION that has not been re-derived with the v15 schedule.)
2. (done in RTL, v21, not routed: command queue with a double-buffered activation buffer, `docs/NEXT_C2_QUEUE.md`.) MEASURED 1.002x to 1.023x on decode shapes at N=16 with one array and no memory latency, up to 1.11x with 4 arrays and latency 100; host time between dependent stages is taken as zero. The earlier "about 3 %" was too high except for large batches. N=128 figures (1.04x to 1.64x) remain model projections.
3. On-chip requantisation/dequantisation and the vector work (SiLU, RMSNorm, softmax) (task C3): **not built, and now the most important gap for an end-to-end claim** (section 8).
4. SRAM macros in the flow (task B2): the RTL is ready (v14: both buffers behind a synchronous 1w1r RAM, cycle-identical to v10); the macro run itself was not done. The PDK's SRAM macros ship ONE Liberty corner and their read is a half-cycle path, so such a run could not be called 9-corner signed off.
5. Core sign-off (task B3): the ff hold residue is fixed and all register-to-register paths are clean in 9 corners; 43 input-port hold paths fail at max_ss pending an interface timing specification (`docs/TPU.md`).
6. Calibrated low-bit weights (task C6, GPTQ/AWQ-class from an existing implementation): not attempted. Long-context KV handling, sparsity, fp8: not attempted.
Since this list was first written: multi-row weight write (section 5), int8 KV (section 6), N=32/64 (section 7), a 1.1B model (`docs/TPU.md`), ring flow control, pipeline/data parallelism (`docs/TPU_SCALEOUT.md`) and a serving engine (`docs/TPU.md`) are done.

## 5. Multi-row weight write (v15, task C1; criteria and hazard analysis: `docs/NEXT_C1_MULTIROW.md`)
**What:** R weight rows per memory beat, two shadow banks per PE used alternately, and a per-beat rule that a row may be rewritten only after the previous swap has passed it. With one shadow register a wider port gains nothing (the period stays >= N); with two banks the shortest period is max(M, N/R beats, N/2 on average, 2).
**MEASURED (RTL simulation)** `results/tpu/v15_cosim_135m_b16_r*_bw*.json` (SmolLM2-135M, N=16, 16 sequences, 16-token prefill + 2 decode steps, K-group 160; 22338 GEMMs per run, 0 mismatches; cycle model exact on all 22338 calls of every run):
| rows/beat | weight port (bytes/cycle) | decode cycles/token | vs R=1 | decode array utilisation |
|---|---|---|---|---|
| 1 | 16 | 615 353 | 1.00x | 85.8 % |
| 2 | 16 (equal bandwidth) | 614 805 | 1.001x | 85.8 % |
| 2 | 32 | 580 732 | 1.060x | 90.9 % |
| 4 | 16 (equal bandwidth) | 614 805 | 1.001x | 85.8 % |
| 4 | 64 | 576 382 | 1.068x | 91.5 % |
**Reading:** the gain exists only where a tile has fewer than N rows (attention GEMMs here), and it is bought entirely with bandwidth. Doubling or quadrupling the weight port for 6-7 % of decode is a poor trade at N=16; whether it pays at N=128 was not measured.
**Cost** (`results/tpu/v15_synth_area_n8.json`, Yosys synthesis only, no layout): array area v10 283 766 um^2; v15 R=1 +11.3 %, R=2 +12.1 %, R=4 +15.3 %. Timing of v15 was NOT run through the flow.
**What went wrong on the way:** the first write rule was wrong (random tests failed for every R > 1), and with R = N (a tile in one beat) single-row commands exposed an accumulator read-modify-write hazard that the single-bank schedule had hidden. Both are kept as tests; `test_without_the_write_rule_results_are_wrong` shows the rule is necessary.

## 6. int8 KV cache (task C4)
**What:** each cached token's values are stored as int8 with ONE float32 scale per token and KV head (keys were already quantised per token). The per-token value scale multiplies the attention probabilities before they are quantised, so the matrix unit runs the same GEMM and appending a token never rewrites earlier entries. Per cached token and head (hd = 64) K+V take 2 x (64 + 4) = 136 bytes against 512 in float32 (3.8x smaller). The numpy model still holds float32 arrays and applies this quantisation at use, which is numerically the same; a paged int8 store is serving-stack work (task E).
**MEASURED** (integer path, 4097 tokens): SmolLM2-135M, group 160, test degradation over alpha 0.5..0.9: float KV +0.58/+0.39/+1.00/+0.49/+0.92 %, int8 KV +0.32/+0.73/+0.92/+0.70/+0.76 %; means 0.68 % and 0.69 %: **no measurable difference** (the spread between neighbouring alphas is larger than any KV effect). Selecting alpha on held-out text gives +0.39 % (float, alpha 0.6) and +0.70 % (int8, alpha 0.8). TinyLlama (alpha 0.5, group 160): int8 KV +0.21 % test / +0.05 % held-out, against +1.01 / +0.69 % with float KV; read it as "not worse". RTL: 903 GEMMs bit-exact with int8 KV (`results/tpu/c4_*`). KV traffic cycles do not change in the current cycle counts, because attention already streams K and V to the array as int8.

## 7. Larger arrays (task C5): N = 16, 32, 64 on SmolLM2-135M (MEASURED, v10, `results/tpu/c5_*.json`)
The weight port is N bytes per cycle, so **memory bandwidth grows with N** in this table. K-group 320 (divisible by all three N), 16-token prefill + 2 decode steps. Every run bit-exact; the closed-form cycle model is **exact on every simulator call at all three sizes** (no re-fit was needed).
| N (MACs, port) | decode cycles/token, 1 seq (roofline) | decode cycles/token, 16 seqs (utilisation, roofline) | prefill utilisation (roofline) |
|---|---|---|---|
| 16 (256, 16 B) | 8.440 M (99.7 %) | 615 k (85.8 %, 91.5 %) | 99.8 % (99.8 %) |
| 32 (1024, 32 B) | 4.235 M (99.4 %) | 336 k (39.3 %, 83.9 %) | 49.7 % (99.1 %) |
| 64 (4096, 64 B) | 2.153 M (97.7 %) | 239 k (13.8 %, 58.8 %) | 24.4 % (97.3 %) |
**Reading:** single-sequence decode is memory bound, so it follows the port (3.92x from N=16 to 64) while 16x the MACs sit idle. With 16 sequences, N=64 is only 2.6x faster than N=16 with 16x the multipliers, because tiles with fewer than N rows leave the array mostly empty and each tile still costs at least N cycles to load. The 50 % / 24 % prefill utilisation is the 16-row prefill used here (M < N), not a property of long prefills. Timing and area at N = 32/64 were not run through the flow.

## 8. Host work is outside every cycle count: how much is it? (measured for the numpy host)
`results/tpu/c3_host_share_135m.json` (`tools/tpu_host_share.py`, the serving benchmark's 12 requests, SmolLM2-135M): everything this implementation does **outside** the integer GEMMs (norms, rope, softmax, SiLU, quantise/dequantise, KV paging) takes a **MEASURED 1.99 s** (median of 3) for 113 generated tokens. For comparison, the same laptop runs the WHOLE model in float32 for these requests in 0.83 s. So with this host code an accelerated system could not beat the CPU alone at any accelerator clock. At the assumed 58.82 MHz the accelerator's estimated 15.0 s dominates (7.5 tokens/s accelerator-only, 6.6 if host time is added serially); host time would equal accelerator time at about 7.5x that clock. The numpy/Python host is unoptimised, so 1.99 s is far above what a tuned host needs; it is a statement about this implementation and an argument that requantisation and the vector operators belong next to the array (task C3), not a measurement of what C3 would save.

## Sources
- [TPU v5e specifications (Google Cloud)](https://docs.cloud.google.com/tpu/docs/v5e): 393 TOPS int8, 197 TFLOPs bf16, 16 GB HBM; bandwidth 819 GB/s on one Google page and 800 GB/s on another.
- [TPU7x (Ironwood) (Google Cloud)](https://docs.cloud.google.com/tpu/docs/tpu7x): 4,614 TFLOPs fp8, ~7,380 GB/s HBM, 192 GB.
- [In-Datacenter Performance Analysis of a Tensor Processing Unit](https://research.google/pubs/pub46078/): 65,536 8-bit MACs, 92 TOPS, 28 MiB on-chip memory.
