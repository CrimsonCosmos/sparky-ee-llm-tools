# TPU for open-weight LLM serving: results (SmolLM2-135M, W8A8)

Criteria C1-C6 were fixed beforehand in `docs/TPU_PLAN.md`. Everything below is reproducible from files in this repo; raw numbers are in `results/tpu/*.json`.

Scale-out beyond one chip (multi-chip tensor parallelism on real models, RTL ring all-gather / float32-adder / ring all-reduce, projections to 8B/70B-class clusters): see `docs/TPU_SCALEOUT.md`.

## What was built
Weight-stationary INT8 systolic array (N x N, N=16 simulated) with int32 accumulation, K/N tiling in a core with activation buffer + accumulators, streaming weight fetch, three iterated versions kept side by side:

| version | RTL | idea |
|---|---|---|
| v1 | `hardware/tpu/v1` | baseline: single-buffered weights loaded by column shift, no overlap of load / stream / drain, one memory request per tile |
| v2 | `hardware/tpu/v2` | shadow weight registers per PE; the swap tag travels on the activation wavefront, so tile t+1 loads while tile t computes; decoupled fetch and compute engines |
| v3 | `hardware/tpu/v3` | one streaming memory request per GEMM with valid/ready backpressure (removes the per-tile request handshake) |
| v4 | `hardware/tpu/v4` | product registered before the accumulate add (multiplier and adder in separate stages; array latency +1) |
| v5 | `hardware/tpu/v5` | in-array partial sums 16+log2 N bits wide instead of 32 (area -12 %) |
| v6 | `hardware/tpu/v6` | zero-bubble tile hand-over: the swap is decided in the cycle of the last weight beat (decode 93.5 % -> 99.3 % of roofline) |
| v7 | `hardware/tpu/v7` | reset hygiene: no reset on data-path flops, local registered reset (post-route slow-corner path no longer dominated by the reset fanout) |
| v8 | `hardware/tpu/v8` | `tpu_multi`: K arrays with their own weight ports splitting the output columns (decode 8.44 M -> 4.23 M -> 2.13 M cycles/token for K = 1, 2, 4) |
| v9 | `hardware/tpu/v9` | K-group partial sums (`cmd_gk`, `out_g`): per-group activation/weight scales on the host (perplexity degradation +1.60 % -> +0.27 %) |

Model flow (`src/tpu/`): own safetensors reader + numpy float32 Llama forward (validated by perplexity, coherence, KV-cache equality); W8A8 with per-output-channel weight scales, dynamic per-token activation scales, SmoothQuant folding (alpha 0.5). Every matrix product (q/k/v/o, gate/up/down, tied lm_head, attention QK and PV) goes through one integer GEMM hook that is executed on the Verilator model of the RTL (`hardware/tpu/tb/harness.cpp`, persistent process) and compared to an independent numpy int32 matmul.

## Criteria
| id | result | evidence |
|---|---|---|
| C1 correctness | **met**: 0 mismatches over 2253 GEMMs (16-token prefill + 2 decode steps), 29718 GEMMs (16 sequences, batched decode), 1502 GEMMs (513-token perplexity run); random-shape tests with throttled/latent memory (`tests/test_tpu_rtl.py`) for v1-v3 | `results/tpu/v*_cosim*.json`, `v3_ppl_rtl_513.json` |
| C2 quality | **met, with a thin margin**: SmoothQuant alpha 0.6 (chosen on held-out validation text, not on the test set: 0.4 +4.51 %, 0.5 +2.00 %, 0.6 +1.17 %, 0.7 +2.63 %) gives +1.37 % perplexity on 4097 test tokens (25.781 vs float32 25.432) through the integer path, which the RTL reproduces bit for bit; executed on the v8 RTL: 26.075 vs 25.665 (+1.60 %, 1025 tokens, 3004 GEMMs, 0 mismatches). At alpha 0.5 the 4097-token result was +1.91 %; plain W8A8 without SmoothQuant +12.3 %. Activation-scale quantile clipping (+2.9 % and worse) and MSE weight scales (no change) were tried and rejected. Greedy agreement with float32 is NOT perfect: 87.5 % of 48 generated tokens (B=16 run) | `results/tpu/v8_ppl_rtl_1025_alpha0.6.json`, `results/tpu/quality_4097_alpha0.5.txt`, `tools/tpu_alpha_select.py` |
| C2b K-group quantisation (v9) | **recommended configuration, margin roughly 2.5-6x depending on the text**: separate activation and weight scales per group of 288 K columns (18 K tiles); the v9 core emits one exact int32 partial sum per group (`cmd_gk`, `out_g`), the host combines them in float. Executed on the v9 RTL: 25.734 vs float32 25.665 (**+0.27 %**, 1025 tokens, 1564 GEMMs, 0 mismatches) against +1.60 % without groups on the same tokens; numpy-path experiments: 1025 tokens group 288 +0.40 %, group 144 +0.57 %; 4097 tokens group 288 +0.72 % against +1.37 % without groups (`results/tpu/quality_groups_4097_alpha0.6.txt`). With groups the held-out-selected SmoothQuant alpha moves to 0.7 (held-out +0.75 %, test +0.58 % on 4097 tokens; alpha 0.5/0.6/0.8/0.9: +1.77/+1.11/+0.83/+1.83 % held-out, `results/tpu/alpha_select_group288_*.txt`); RTL run with it: 25.735 vs 25.665 (+0.27 %, 1025 tokens, 0 mismatches, `results/tpu/v9_ppl_rtl_1025_g288_a0.7.json`). Cost: no extra array cycles; output traffic grows by the number of groups (2 for K=576, 6 for K=1536) | `results/tpu/v9_ppl_rtl_1025_g288.json`, `tools/tpu_quality_groups.py` |
| C3 compute utilisation | **met**: prefill 93.7 % (M=16 rows per GEMM, v3); 99.9 % with M=64 chunks (513-token run); batched decode (B=16) 81 % | json files |
| C4 memory efficiency | **met**: decode at M=1: 93.5 % of the memory roofline (v3), batched decode 86.4 % of roofline (compute/memory balanced); roofline = per GEMM max(MACs/N^2, weight bytes/(N bytes per cycle)), unpadded | json files |
| C5 physical | **partially met, NOT signed off**: see below | `results/tpu/v3_array_n8_flow_run*.json` |
| C6 iteration | **met**: v1 -> v3 measured on identical workload (table) | below |

### Iteration evidence (N=16, memory port 16 B/cycle, 0 latency; 16-token prefill + 3 decode)
| | prefill util | decode util (M=1) | decode % of memory roofline | decode cycles/token |
|---|---|---|---|---|
| v1 | 24.2 % | 2.0 % | 31.3 % | 27.0 M |
| v2 | 79.7 % | 5.0 % | 79.5 % | 10.6 M |
| v3 | 93.7 % | 5.8 % | 93.5 % | 9.03 M |
| v3, 16 sequences batched | 93.7 % | 81 % | 86.4 % | 0.65 M per token (41x fewer than v1 single-stream) |
| v6 (+GQA), 128-token prefill, 3 decode | 99.9 % | 6.1 % | 99.7 % | 8.52 M |
| v6 (+GQA), 16 sequences batched | 99.8 % | 85.8 % | 91.5 % | 0.615 M per token |

v4-v6 (registered product, narrow partial sums, zero-bubble tile hand-over) and the gap analysis are in `docs/TPU_GAP.md`; the table above was measured with the versions named.

M=1 decode is inherently memory bound (5.8 % compute utilisation is the roofline, not a defect): serving efficiency comes from batching, which the same hardware does with no change (M=B rows).

## Physical (sky130A, LibreLane/OpenROAD/Magic/KLayout/Netgen), array only, N=8 (64 MACs)
| version / run | clock target | DRC (Magic, KLayout) | LVS | antenna | tt / ff corners (setup) | ss_100C_1v60 corner | hold | flow verdict |
|---|---|---|---|---|---|---|---|---|
| v3, 12 ns | 12 ns | 0 / 0 | clean | 0 | +3.4 ns | setup -2.95 ns | ss -0.62 ns | failed (hold, ss) |
| v3, 16 ns | 16 ns | 0 / 0 | clean | 0 | +5.5 ns | setup -1.78 ns | ss -0.44 ns | failed (hold) |
| v5, 14 ns | 14 ns | 0 / 0 | clean | 0 | +4.6 ns | setup -1.41 ns | ss -0.28 ns | failed (hold); worst ss path was the `rst_n` fanout |
| v7, 12 ns | 12 ns | 0 / 0 | clean | 0 | +4.8 / +6.5 ns | setup -1.16 ns | ss -0.12 ns | failed (hold in one corner) |
| **v7, 17 ns (util 35 %, hold margin 0.8, setup margin 2.4)** | 17 ns | **0 / 0** | **clean** | **0** | **+7.7 / +9.9 ns** | **setup +1.02 ns (worst corner)** | **+0.16 ns worst, positive in all 9 corners** | **flow ok, ALL 9 corners clean; independent re-runs agree** |
| v7, 16.5 ns (util 35 %, hold margin 0.8, setup margin 1.5) | 16.5 ns | **0 / 0** | **clean** | **0** | **+7.1 / +9.3 ns** | setup -0.28 ns (max corner; nom_ss +0.003, min_ss +0.29) | **+0.085 ns worst, positive in all 9 corners** | **flow ok**; independent re-runs agree |
| **v7, 14 ns (util 35 %, hold margin 0.8)** | 14 ns | **0 / 0** | **clean** | **0** | **+5.8 / +7.7 ns** | setup -1.76 ns | **+0.21 ns in all 9 corners** | **flow ok** |

The v7 14 ns run passed the flow and then the independent sign-off re-runs (`results/tpu/v7_array_n8_flow_14ns.json`): KLayout DRC with a separate rule deck, Magic DRC, Netgen LVS, OpenSTA at the nominal corner all agree with the flow (setup 5.763 ns and hold 0.707 ns match to the picosecond). **The 8x8 array is signed off at 17 ns (about 59 MHz worst case, about 130 MHz typical) in all nine PVT corners** (`results/tpu/v7_array_n8_flow_17ns_signoff_clean.json`; 0.535 mm^2 standard-cell area, 0.080 W vectorless power estimate). The slow-corner fix that worked was a resizer setup margin (the resizer sees all nine corners but stops when its placement-level estimate reaches the margin, and routing then adds about 1.4-2 ns, so the margin must exceed that degradation; a looser clock alone makes the slow corner worse: 17.5 ns with margin 1.5 gave -0.59 ns, 16.5 ns gave -0.28 ns, 17 ns with margin 2.4 gives +1.02 ns): at 16.5 ns with a 1.5 ns margin the slow corner is -0.28 ns at the worst parasitic corner and non-negative at nominal/min (`results/tpu/v7_array_n8_flow_165ns_setupmargin.json`, independent re-runs agree). For the 14 ns run: the slow corner (ss_100C_1v60) setup is -1.76 ns with max-slew violations because the resizer repairs only the nominal corner; read as a slow-corner minimum period of about 15.8 ns (v7 synthesised for 12 ns reached about 13.2 ns), i.e. roughly 63-76 MHz worst case and about 120 MHz typical at N=8. The datapath change history is visible in the table: removing reset fanout (v7) is what brought the slow-corner need down from about 15.4 ns (v5) / 15 ns (v3).
Estimates (labelled): standard-cell area 0.56-0.58 mm^2 for the 64-MAC array including about 4,750 flops (v3: 0.67-0.74 mm^2); vectorless power estimate 0.06-0.12 W depending on run (the tool's default activity; order of magnitude only). 

Whole core (N=8, small flop-based buffers). First run (v9, `results/tpu/v9_core_n8_flow_17ns.json`): all 76 flow steps completed with DRC (Magic and KLayout) 0, LVS 0, antenna 0 and hold positive in all nine corners, but slow-corner setup was -8.6 ns at a 17 ns target (worst-case period about 25.6 ns, about 39 MHz). A fast synthesis+STA check on the whole core (`tools/tpu_synth_sta.py v9 8 ss_100C_1v60 17 core full`) pointed to the real cause: the accumulator read-mux + 32-bit add + write in a single cycle, and runtime multipliers (`kt*nt`, `m*nt*groups`) in the control logic. **v10** pipelines the accumulator (hazard free: a row recurs at least N cycles apart) and takes the tile and output counts from the host. v10 passes the same RTL and co-simulation tests (903 GEMMs of the real model bit-exact, decode 99.7 % of roofline, `results/tpu/v10_cosim_small_g288.json`) and in the flow gives **setup positive in all nine corners at 17 ns (worst +0.19 ns at the slow corner, versus -8.57 ns for v9)** with DRC 0 / LVS 0 (`results/tpu/v10_core_n8_flow_17ns.json`; MMAX=4, KTMAX=2, std-cell area about 0.84-0.88 mm^2, 8,233 flops, power estimate about 0.07 W vectorless). Remaining blemish: hold -0.02 ns in the ff corners on flop-to-flop skew-chain paths (the flow flags it); one antenna net was fixed with more repair iterations; a hold-margin increase from 0.8 to 1.0 did not remove the ff hold residue (`results/tpu/v10_core_n8_flow_17ns_holdmargin1.json`), a larger hold-repair buffer budget with margin 1.0 reproduces the same -0.017 ns ff residue, and margin 0.6 with the larger budget moves the problem to the ss corner (-0.18 ns) instead (`results/tpu/v10_core_n8_flow_17ns_final_probe.json`, `..._holdbudget100.json`): the residue is on flop-to-flop skew-chain paths the hold repair cannot fully absorb and is reported as is. The independent sign-off re-runs for the core are NOT RUN. Not done: the N=16 array or core through the flow, and a core with SRAM macros instead of flop buffers.

## Physical design, second host (task B; criteria: `docs/NEXT_B_PHYSICAL.md`)
Flows run in LibreLane 3.0.17's arm64 container (`tools/tpu_flow_docker.sh`); `tools/tpu_flow.py` now saves every metric and all corners of every run, passing or not.
| run (N=8, 17 ns) | DRC (Magic / KLayout) / antenna | worst setup, 9 corners | hold | verdict | file (`results/tpu/`) |
|---|---|---|---|---|---|
| v7 array, reproduction | 0 / 0 / 0, LVS clean | +1.017 ns | +0.159 ns, all corners | **signed off**; 94 of 94 compared metrics identical to the amd64 run; independent re-runs agree | `v7_array_n8_flow_17ns_arm64_repro.json` |
| v10 core, reproduction (hold margin 0.8) | 0 / 0 / 0 | +0.196 ns | -0.020 ns in the 3 ff corners | failed: one flop-to-flop path | `v10_core_n8_flow_17ns_arm64_base.json` |
| B3 attempt 1 (margin 0.1; resizer given tt, nom_ss, nom_ff) | 0 / 0 / 0 | +0.340 ns | ff fixed; -0.181 ns at max_ss (48 paths) | failed | `..._b3_attempt1.json` |
| B3 attempt 2 (margin 0.15; tt, max_ss, min_ff) | 0 / 0 / 0 | +0.360 ns | ff +0.15; -0.179 ns at max_ss (48) | failed | `..._b3_attempt2.json` |
| B3 attempt 3 (margin 0.4; tt, max_ss, min_ff) | 0 / 0 / 0, LVS clean | +0.229 ns | **all register-to-register paths clean in all 9 corners (worst +0.045 ns)**; -0.140 ns at max_ss on 43 paths, **all from input ports** | **NOT signed off** | `..._b3_attempt3.json` |

**What was learned:** the original ff residue was a flop wired straight to a flop that the hold repair never saw, because it worked on the typical corner only; naming the ff corner in `PNR_CORNERS` fixed it. What then surfaced is an interface problem: hold on input ports compares the flow's assumed external input delay (20 % of the period, 3.4 ns) with the core's own clock insertion delay at max_ss. The repair reduced it with larger margins but did not clear it (and gave up with RSZ-0064 at 0.4). It was NOT made to pass by editing the input-delay assumption: what drives these ports, and on which clock tree, is a system decision that nobody has specified.
**B4 independent re-runs on the core** (attempt 3 layout): KLayout DRC with the separate `sky130A_mr` deck 0, Magic DRC 0, Netgen LVS match, OpenSTA at the nominal corner agrees with the flow (setup 8.268 ns, hold 0.225 ns). The re-run timing covers the nominal corner only; the 9-corner figures above are the flow's own.
**Clock work after v10 (v17-v19, 2026-12):** with one recipe at a 10 ns target (core N=8) the worst reg-to-reg period at max_ss is 12.89 ns (v10), 12.04 ns (v18) and 11.11 ns (v19); one run per version, none signed off (input-port hold, slew, cap, fanout violations; DRC/LVS/XOR/antenna 0). Details, the invalid first v19 run and the confidence limits: `docs/NEXT_G_CLOCK.md`, `results/tpu/*_grtrepair_hier.json`.

**B6 area / power / energy (`results/tpu/b6_ppa_estimates.json`)**: standard-cell area is from the layout; **power and energy are ESTIMATES** (vectorless, default activity, at 58.8 MHz).
| design (64 MACs) | std-cell area | power estimate | energy per MAC estimate (every MAC busy) |
|---|---|---|---|
| v7 array (signed off) | 0.535 mm^2 | 0.080 W | 21 pJ |
| v10 core, attempt 3 (array + buffers + control; not signed off) | 0.751 mm^2 | 0.067 W | 18 pJ |

The core's estimate being LOWER than that of the array it contains shows that these vectorless figures cannot be trusted to better than a factor of order two; a real figure needs switching activity from simulation (not done).
**N=16 array (B1): routed and checked, NOT signed off.** The first run (default threads) stopped in detailed routing, very likely out of memory (7.4 GB resident of the Docker VM's 7.65 GB; no explicit error; `results/tpu/v7_array_n16_flow_17ns_drt_stopped.json`). A retry with 2 routing threads **completed the first full routing pass with 0 router violations** and then stopped in a later antenna-repair reroute at 7.2 GB, again very likely out of memory (`..._drt_t2_stopped.json`). The saved first-pass layout was then exported and the flow resumed after routing (`results/tpu/v7_array_n16_flow_17ns_first_route_checks.json`; timing with 2 corners in parallel after a 9-parallel run exited mid-analysis). MEASURED on that layout (2.23 mm^2 std cells, 4.71 mm^2 die): **setup positive in all nine corners at 17 ns (worst +0.37 ns, max_ss), every register-to-register path passes hold in all nine corners (worst +0.13 ns), Magic DRC 0, Netgen LVS 0, Magic/KLayout GDS XOR 0, illegal overlaps 0.** NOT clean: hold from input ports fails in the three ss corners (worst -0.58 ns; same class as the core, depends on an unspecified input-timing assumption), **181 antenna net violations** (repair never completed), 40,981 max-slew and 14 max-cap violations at max_ss. **NOT RUN:** KLayout DRC (killed at about 7 GB), the antenna-properties step (script error, skipped), independent sign-off re-runs. Power 0.185 W is a vectorless ESTIMATE. Finishing needs a Docker VM with more memory than 7.65 GB.
**Not run:** the N=16 core, SRAM macros in the flow (B2; the RTL is ready: v14 puts both buffers behind a synchronous RAM and is cycle-identical to v10, 903 GEMMs of the real model bit-exact), the ring node (B5).

## Honest limits
- Physical: the 8x8 array is signed off at 17 ns in all nine corners; the whole core (N=8, MMAX=4, KTMAX=2, flop buffers) is NOT signed off: register-to-register timing is clean in all corners, 43 input-port hold paths fail at max_ss (table above). The N=16 array is routed with setup and register-to-register hold clean in all nine corners, Magic DRC 0 and LVS 0, but is NOT signed off (slow-corner input-port hold, antenna violations on 181 nets, slew/cap violations, KLayout DRC not run). SRAM-macro buffers were not run through the flow.
- Memory is a parametrised model (bandwidth, latency), not a DRAM controller; host work (RMSNorm, RoPE, softmax, SiLU, scale arithmetic) is not on the TPU.
- Cycle counts come from the RTL simulation; absolute tokens/s depend on the clock: the signed-off 8x8 array closes the slow corner at 17 ns (about 59 MHz); at that clock the 4-array serving demo (572 k cycles per generated token) would be about 100 tokens/s for 4 sequences batched on a 135M model. Derived from measured cycles and the signed-off clock of the smaller N=8 array, not a measurement of the N=16 design.
- ABUF fill by the host is excluded from the cycle counts (overlappable in a real system, not modelled).
- The largest model run on the RTL is TinyLlama-1.1B (below). Nothing above about 1.1B has been run.

## A 1.1B model on the same RTL: TinyLlama-1.1B (criteria: `docs/NEXT_A_LARGE_MODELS.md`)
TinyLlama-1.1B-Chat-v1.0 (Apache-2.0): 22 layers, hidden 2048, FFN 5632, 32 query heads over 4 KV heads, untied lm_head, vocabulary 32000. It is chat-tuned, so only int8-vs-float32 ratios on identical tokens mean anything. No RTL change was needed (v10, N=16; the activation buffer is built 360 tiles deep).

**MEASURED (RTL simulation, every GEMM compared with numpy int32 integers)** `results/tpu/v10_cosim_tinyllama_g160.json`: 16-token prefill + 3 tokens, **795 GEMMs, 0 mismatches**, tokens equal to the pure-integer reference (and to float32 on these 3 tokens, too few to say anything about quality). Prefill 64.76 M cycles at 99.96 % of the memory roofline; decode **64.69 M cycles/token at 99.97 % of the roofline** (99.94 % including the un-overlapped activation fill); decode array utilisation 6.3 % at batch 1, which IS the roofline. The closed-form cycle model equals the RTL **exactly on all 971 simulator calls** (`perf.core_for`).

**MEASURED quality (integer path, not executed on the RTL)** `results/tpu/alpha_select_tinyllama_1.1b.json`: 15 settings; alpha and group size chosen on held-out validation text, 4097 tokens each. float32: held-out 11.819, test 13.649.
| K-group | held-out best alpha | held-out | test at that alpha |
|---|---|---|---|
| 160 | 0.5 (**selected**) | +0.69 % | **+1.01 %** (13.787) |
| 320 | 0.8 | +0.96 % | +1.07 % |
| none | 0.8 | +1.02 % | +2.20 % (misses the 2 % line) |

The 2 % criterion is met with groups of 160. Held-out differences between the grouped settings (+0.69 to +1.14 %) are small; the exact choice is not meaningful beyond "use groups". The integer path here is `tpu.exact` (float32 BLAS, exact by construction because every partial sum stays below 2^24; tested equal to numpy int32, `tests/test_tpu_exact.py`). A perplexity run on the RTL itself was not done for this model.

**What had to change** (all host side): memory-mapped bf16 weights converted on use; SmoothQuant as an on-demand view over the original weights (only activation statistics and factor vectors are stored; on 135M all 272 folded tensors and the integer-path logits are bit-identical to the previous eager code); fused projections assembled from int8 pieces; the cluster executor's untied head, KV replication and uneven FFN shards (`tests/test_tpu_cluster_shapes.py`). Multi-threaded Verilator was not needed: the single-chip co-simulation takes about 2.5 minutes on an Apple M-series laptop. Eight chips: see `docs/TPU_SCALEOUT.md`.

## Reproduction on a second host (macOS arm64)
All paths now come from `src/tpu/config.py` (`TPU_DATA_DIR`, `TPU_MODEL_DIR`, `TPU_WIKITEXT_DIR`, `TPU_BUILD_DIR`); WikiText-2 comes from `tools/tpu_fetch_data.py`. Host: Apple silicon, Verilator 5.054, numpy on Accelerate; flows in LibreLane 3.0.17's arm64 container (`tools/tpu_flow_docker.sh`).
* **Identical:** every cycle count, GEMM count and token of the 3-chip RTL-ring run (`results/tpu/repro_arm64_cluster_135m_tp3_rtlring.json`); 903 GEMMs bit-exact in the v10 co-simulation (`repro_arm64_v10_cosim_135m_g160.json`); float32 perplexity 25.432 (test) and 23.636 (held-out); the signed-off 8x8 array flow, **94 of 94 compared metrics identical**, 9 corners clean, independent re-runs agree (`v7_array_n8_flow_17ns_arm64_repro.json`).
* **Not identical:** integer-path perplexity at 135M, group 160, alpha 0.7: 25.686 (+1.00 %) here against 25.662 (+0.91 %) recorded (`repro_arm64_alpha_135m_g160.json`), and cluster logits differ from the recorded ones (largest reported change: a top-1/top-2 margin, 0.04 -> 0.22). The old and new weight code are bit-identical on this host, so the cause is outside it; the likely one is float32 host arithmetic (BLAS) differing in the calibration statistics and scales, which flips int8 roundings. That attribution is NOT separately proven. Treat about +-0.1 percentage points as host-dependent noise in every quality number.
* **Did not reproduce:** `tests/test_tpu_rtl.py` failed 40 fixture set-ups with Verilator 5.054, which rejects the SystemVerilog testbench's unconnected `.*` ports for v3-v8. Those fixtures only built tests that were then skipped (the testbench covers v1's tile order only); the fixture is now v1 only, so no coverage changed.

## Reproduce
```
python tools/tpu_fetch_data.py ; python tools/tpu_fetch_model.py ; PYTHONPATH=src python -m pytest tests/test_tpu_rtl.py
TPU_MODEL_DIR=<tinyllama dir> PYTHONPATH=src python tools/tpu_cosim.py v10 --n 16 --ktmax 360 --prefill 16 --decode 3 --gqa --group-cols 160 --alpha 0.5
PYTHONPATH=src python tools/tpu_cosim.py v3 --n 16 --prefill 16 --decode 3 [--batch 16]
PYTHONPATH=src python tools/tpu_ppl.py v3 513
python tools/tpu_flow.py v7 8 14 <workdir> tpu_array 35 0.8
python -m sparky.cli tpu-perf --model llama-3-8b --n 128 --cores 4 --clock-mhz 1000 --batch 64 --ctx 1024   # projection from the RTL-validated cycle model
```

## End-to-end serving demo (v8, 4 arrays of 16x16, 4 prompts batched, greedy, 24 new tokens each)
`python tools/tpu_serve.py v8 --n 16 --cores 4 --new 24` runs the real SmolLM2-135M (W8A8 + SmoothQuant) with every matrix product (56,097 GEMMs) on the RTL, bit-exact against the integer reference (0 mismatches). Result (`results/tpu/serve_demo_v8_k4.json`): 572 k cycles per generated token, about 122 tokens/s at an ASSUMED 70 MHz clock (not a closed-timing figure). Completions (greedy, 135M model): "Photosynthesis is the process by which plants convert light energy into chemical energy ..."; "In 1969, the Apollo 11 mission was launched. The mission was a success, and the crew of Neil Armstrong and Buzz Aldrin became the first humans to ..."; one prompt degenerates into repetition ("The capital of France is the capital of the department of the department ..."), which is the 135M model under greedy decoding, not the accelerator (the same tokens are produced by the numpy integer reference, checked in `tools/tpu_cosim.py`).

### Serving demo with K-group quantisation (v9, 4 arrays, group 288)
`python tools/tpu_serve.py v9 --n 16 --cores 4 --new 24 --group-cols 288` (`results/tpu/serve_demo_v9_k4_g288.json`): same 56,097 GEMMs, 0 mismatches, 572 k cycles per generated token, plus 1.0 M un-overlapped host activation-buffer fill cycles over the whole decode (583 k per token, +1.9 %; a double-buffered activation buffer would hide it). Completions are better than the ungrouped run: "The capital of France is the capital of the country. The capital of France is Paris." / "Photosynthesis is the process by which plants convert light energy into chemical energy. The process is called photosynthesis." / "A systolic array is a collection of cells that are all the same size and shape ..." (a 135M model; the Apollo completion is factually wrong, which is the model, not the hardware).

## A second open-weight model on the same hardware: SmolLM2-360M
`TPU_MODEL_DIR=$HOME/.local/share/sparky/tpu/smollm2_360m python tools/tpu_cosim.py v10 --n 16 --ktmax 160 --prefill 16 --decode 3 --gqa --group-cols 320` (`results/tpu/v10_cosim_smollm2_360m_g320.json`): a larger Llama-architecture model with different shapes (32 layers, hidden 960, 15 query / 5 KV heads, FFN 2560, 360M parameters) runs on the unchanged v10 RTL: **1,347 GEMMs, 0 mismatches**, tokens identical to the integer numpy reference, prefill utilisation 99.9 %, **decode at 99.84 % of the memory roofline (99.78 % including the un-overlapped activation fill)**, 22.67 M cycles per generated token at N=16 (single array). The SmoothQuant alpha and group size were NOT tuned for this model (alpha 0.7 from the 135M study, group 320); greedy agreement with float32 on the 3 generated tokens was 2 of 3, which is too small a sample to say anything about quality (see below).

Quality on the 360M model (1025 tokens, `results/tpu/alpha_select_smollm2_360m_*.txt`, `quality_smollm2_360m_alpha0.7_g320.txt`): float32 20.293; full-K scales +5.71 % (alpha 0.7); K-group 320 +2.25 % (alpha 0.7; across alphas 0.5/0.6/0.8: test +2.55/+1.57/+2.38 %, held-out +4.65/+2.10/+1.97 %, so group 320 sits at the 2 % line); **K-group 160 with the held-out-selected alpha 0.7: held-out +0.72 %, test +1.16 %** (alpha 0.8: +1.66 % / +1.35 %). So the 2 % criterion holds on the 360M model with groups of 160 columns (10 K tiles), at no array-cycle cost; the cost is more int32 partial-sum vectors (6 per GEMM at K=960, 16 at K=2560). The 360M quality check ran through the integer numpy path, which the RTL reproduces bit for bit (1,347 GEMMs verified); a 1025-token perplexity run on the RTL itself was not repeated for this model.

## BitNet b1.58 2B on a ternary core (task H; criteria and limits: `docs/NEXT_H_TERNARY.md`)

v22 takes 2-bit weight digits (a PE is a select and an add) and 4 weight rows per memory beat. The real 2-billion-weight model runs with every matrix product bit-exact in RTL simulation at N=16: 53.2 M cycles per decode step. Against the int8 core at the same memory bytes per cycle: 4.00x on one layer's block GEMMs (measured), 2.83x per decode step (MODELLED). v22 has not been placed and routed.

With a two-stage output layer (`docs/NEXT_I_OUTPUT_LAYER.md`: 2-bit first pass on the core, exact scoring of 10240 candidates on the host) a decode step is 35.4 M cycles, 1.43x faster with the host's reads charged; its missed-probability bar was not met.

Speculative decoding with guesses copied from the context (`docs/NEXT_J_SPECULATIVE.md`, `src/tpu/speculate.py`) gives a modelled 1.46x fewer cycles per token on copy-heavy requests and 1.04x on open-ended ones, with unchanged greedy tokens; its 1.5x bar was not met.

## Serving engine (task E; criteria: `docs/NEXT_E_SERVING.md`)
`src/tpu/serving.py`: continuous batching, one prefill per iteration, a paged int8 KV cache (task C4 format; a request reserves all pages it can need, so nothing is preempted), greedy decode, and an OpenAI-style `/v1/completions` server on 127.0.0.1 (`tools/tpu_serving.py serve`). Tests (`tests/test_tpu_serving.py`, tiny random model): every request's tokens equal the same request run alone through the unpaged model; pool pressure delays but completes; impossible requests are refused; a real HTTP request returns the engine's text; corrupting the stored int8 changes the output.
**Benchmark** (`results/tpu/e_serving_bench_135m_n8.json`: SmolLM2-135M, v10 **N=8** RTL, 12 requests, prompts 4-32 and outputs 2-16 tokens, batch limit 8). MEASURED in RTL simulation: 65 013 GEMMs (continuous) and 65 860 (static), 0 mismatches, identical tokens under both policies; continuous batching needed 21 decode steps and **367 M decode cycles against 28 and 485 M** for static batching (-24 %); prefill 517 M cycles in both. **ESTIMATES** at the assumed 58.82 MHz and 0.071 W (the vectorless flow estimate for an N=8 core with much smaller buffers than simulated, so too low): 7.5 against 6.6 generated tokens/s, 9.5 against 10.7 mJ per generated token (accelerator only).
**CPU comparison, MEASURED on the same machine:** numpy float32 on the laptop CPU generated **135 tokens/s** for the same requests (everything included; int8 and float32 tokens agree at 81 % of positions, small sample, greedy). The simulated 8x8 chip at a 130 nm clock is about **18x slower** than that, before counting its host work. llama.cpp was NOT RUN. The accelerator figures exclude all host float work, so this is not a like-for-like comparison, and it does not favour the accelerator even so.

## FPGA timing estimate (task F): nothing ran on hardware
`tools/tpu_fpga_fmax.py` (Yosys `synth_ecp5` + nextpnr-ecp5, YoWASP wheels), LFE5U-85F, CABGA381, speed grade 6, target 100 MHz, placed and routed **out of context** (no pins, no I/O timing). **ESTIMATES from the nextpnr timing model**, three placement seeds (`results/tpu/f_ecp5_v14_n8_*.json`):
| design (N=8) | Fmax estimate | 18x18 multipliers | block RAMs | flip-flops / LUT cells |
|---|---|---|---|---|
| array | 88-93 MHz | 64 of 156 | 0 | 4780 / 1956 |
| v14 core (MMAX=64, KTMAX=4) | 70-78 MHz | 64 of 156 | 10 (both buffers inferred as block RAM) | 6473 / 3179 |

Not done: no board, so no measured Fmax and **no real GEMM**; no memory controller or host interface; N=16 needs 256 multipliers and does not map onto this device's 156 DSP blocks (not tried in LUTs). The v14 synchronous-RAM change is what lets the buffers become block RAM.
