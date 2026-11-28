# Task A: a ~1B Llama-architecture model on the RTL (criteria written BEFORE building)

## Model
TinyLlama-1.1B-Chat-v1.0 (Apache-2.0, ungated). Chosen because it exercises what the code does not yet handle: an **untied lm_head**, 22 layers with hidden 2048 / FFN 5632, 32 query heads over
**4 KV heads** (so tensor parallelism above 4 chips needs KV replication). It is a chat-tuned model: its absolute perplexity on WikiText-2 says nothing about base-model quality; only the
int8-vs-float32 ratio on identical tokens is used. SmolLM2-1.7B (tied) is a second target if time permits; it is not needed to meet these criteria.

## Criteria
| id | criterion |
|---|---|
| A1 infrastructure is exact | (a) lazy (memory-mapped bf16) weights + SmoothQuant applied on demand from stored activation statistics give **bit-identical** folded weights to the existing in-memory `quant.smooth_weights` on SmolLM2-135M, and identical logits through the integer path. (b) The fast integer reference used for large-model quality runs is **proved** exact (every partial sum below 2^24 in float32) and tested equal to numpy int32 matmul on random and worst-case inputs; a test shows the comparison can fail |
| A2 RTL bit-exact | 16-token prefill + >= 2 decode steps of TinyLlama with **every** GEMM on the v10 RTL: 0 mismatches against the numpy **int32** reference (not the fast one), tokens equal to the pure-reference run |
| A3 quality | alpha and group size chosen on **held-out validation text** (disjoint from the 1537 calibration tokens), then test-set perplexity vs float32 on >= 4096 tokens. Reported whatever it is; the 2 % line of `docs/TPU_PLAN.md` is stated as met or not met |
| A4 performance | prefill utilisation and decode cycles/token with the fraction of the memory roofline; cycle model vs RTL cycles on the same GEMM list (expected equal for 1 beat/cycle) |
| A5 sharded | tensor-parallel run on RTL chips with the RTL ring all-reduce, with TP > kv_heads (TP = 8, KV replicated): every GEMM bit-exact, RTL-sharded logits equal numpy-sharded logits exactly (teacher forced); sharded-vs-unsharded differences reported as measured. K shards that are not multiples of 16 are covered by a test |
| A6 evidence | results json under `results/tpu/`, docs updated, MEASURED separated from PROJECTED; host float work and simulated memory stated as such |

## Plan
`src/tpu/llm.py`: lazy weight mapping (single or sharded safetensors). `src/tpu/quant.py`: `SmoothWeights` (statistics computed once, cached; folding on demand), int8-only weight cache, fused
projections assembled from int8 pieces. `src/tpu/exact.py`: float32-BLAS integer GEMM with the 2^24 bound enforced in code. `src/tpu/cluster.py`: untied head, KV replication, shards not divisible by 16.
