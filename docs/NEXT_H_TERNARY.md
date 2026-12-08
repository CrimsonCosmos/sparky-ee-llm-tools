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
