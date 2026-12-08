# H: ternary-weight core (BitNet b1.58)

Written before any RTL (2026-12-07).

## Why
Single-user decode is at the weight-memory roofline (v6 and later), so cycles are weight BYTES. A ternary weight needs 2 bits in place of 8.

## What the model needs (microsoft/bitnet-b1.58-2B-4T, MIT)
hidden 2560, 30 layers, 20 heads / 5 key-value heads, FFN 6912, vocabulary 128256 (`config.json`). The transformer blocks hold 2.085 billion weights, ternary in this model; the output layer is tied to the embedding, 328 million weights that are NOT ternary (the published `model.safetensors` is 1,178,623,988 bytes, consistent with 2 bits per block weight plus a 16-bit embedding; to be confirmed from the file itself).

**PROJECTION, not a result:** weight bytes per decode step are 2.413 GB at int8 and 0.849 GB with 2-bit blocks and an int8 output layer: **2.8x** fewer, 4x on the blocks alone. The int8 output layer's effect on quality is unchecked.

## Design (v22, from the multi-row core v15)
- A PE multiplies the int8 activation by a 2-bit digit (a select and an add, no multiplier). Per command the digit is read as signed (-2..1: ternary weights -1, 0, 1 are `11`, `00`, `01`) or unsigned (0..3).
- A memory beat stays N bytes and now carries 4 weight rows. Four shadow banks per PE (v15 had two, which would cap the gain at 2x).
- int8 weights stay exact: four commands over the 2-bit digit planes (three unsigned, the top one signed), added by the host with shifts. Same bytes as int8 today.

## Success criteria
1. Bit-exact against numpy int32 for ternary GEMMs and for int8 GEMMs done as digit planes: random shapes including edge tiles, K groups, throttled and delayed memory. Removing the shadow-bank write rule, or a sign error, must make tests fail.
2. A cycle model equal to the RTL for integer cycles per beat.
3. MEASURED in RTL simulation at the same memory bytes per cycle as v20: at least 3.5x fewer cycles than v20 on single-user ternary block GEMMs at N=16.
4. Synthesized array area and cell count against the int8 array with the same tool and library (synthesis only; no clock claim without a routed run).
5. The real model: a software reference checked against an independent implementation, then co-simulated. Needs the model download; until then every statement is about the matrix unit only, not about BitNet outputs.
   - 5a (reference): `src/tpu/bitnet.py` against Transformers' modules.
   - 5b (integer path; bar written before measuring): int8 attention (int8 key/value cache) and int8 output layer together raise perplexity by at most 2 % over the float-attention, float-output reference on the same WikiText-2 test tokens.
   - 5c (co-simulation): every matrix product of that integer model runs on the v22 RTL and is bit-exact.

## Result (2026-12-07)

- **1 met.** `tests/test_tpu_ternary.py`: ternary GEMMs and int8-as-digit-planes bit-exact at N=4, 8, 16 with K groups, throttled and delayed memory. With the write rule removed, or either digit-sign error, tests fail.
- **2 met.** `perf.core_for("v22")` equals the RTL for one beat per whole number of cycles.
- **3 met.** MEASURED in RTL simulation, N=16, 16 weight bytes per cycle on both cores, the seven block GEMMs of one BitNet layer, one row each: 4,342,040 (v20) vs 1,085,706 (v22) cycles = **4.00x** (`results/tpu/h_ternary_bench_n16.json`). MODELLED whole decode step, context 128, int8 attention and output layer included: 151.1 M vs 53.4 M cycles = **2.83x**. The int8 output layer is then 38 % of v22's step.
- **4 met (synthesis estimate).** N=16 array, sky130 hd, no place and route (`results/tpu/h_area_n16.json`): v22 550,153 um2 and 15,124 flip-flops; v20 int8 1,276,073 um2 and 26,482; v15 int8 multi-row 1,345,960 um2. **2.3x smaller** than v20's array, with four shadow banks.
- **5a met.** `tests/test_tpu_bitnet.py` against Transformers' modules: all 210 ternary linear layers on Transformers' own inputs to 1.9e-7 (reference matrix product in float64); the whole 30-layer model with activation rounding off on both sides to 2e-6. With rounding on, logits differ by up to 3.2e-2 of the largest logit with the same top token at every position of a 6-token prompt; Transformers differs from ITSELF by 2.5e-2 when its embeddings are nudged by 1e-6, so this is rounding sensitivity of the model. The checkpoint's `weight_scale` multiplies (dividing gives perplexity 1559 in place of 20 on a 512-token sample).
- **5b met.** 4096 WikiText-2 test tokens, windows of 256 (`results/tpu/h_bitnet_quality.json`): reference 25.59; int8 attention -0.54 %; int8 output layer +0.21 %; both **-0.39 % +/- 0.15** (standard error over 16 windows), that is, no measurable harm. The absolute perplexity is high because the text is raw WikiText-2 (` @-@ ` and spaced punctuation); on one 512-token sample the model needs 1.03 bits per character against 1.19 for SmolLM2-135M.
- **5c met.** MEASURED in RTL simulation (`results/tpu/h_bitnet_cosim_n16.json`), N=16: a 6-token prompt and two cached decode steps, 1533 matrix products, 0 mismatching, final logits identical to the integer numpy model. **53.2 million cycles per decode step** (context 7-8; the model above said 53.4 million at context 128), 79.9 million for the 6-token prompt. Host float work (norms, softmax, rounding) is not counted.

Limits: v22 is built on the older v15 core, so it has none of the v17-v20 clock work or the v21 queue; it has not been routed and no clock claim is made. Activation-buffer fill and host time are excluded. No v20 run of this model exists: the speed-up over the int8 core is the one-layer measurement (4.00x) and the whole-step model (2.83x).

Reproduce: `tools/tpu_bitnet_quality.py`, `tools/tpu_bitnet_cosim.py` (model files in `$TPU_DATA_DIR/bitnet`).
