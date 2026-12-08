# I: a cheaper output layer for BitNet b1.58 on the ternary core

Written before any measurement (2026-12-07).

## Why, and the ceiling
A decode step on v22 takes 53.2 M cycles (`docs/NEXT_H_TERNARY.md`). The output layer (128256 x 2560 weights, int8, four digit passes) is about 20.6 M of them (MODELLED split). Removing it entirely would give at most **1.63x**.
Reading half the bytes would give about 1.24x, a quarter 1.41x, an eighth 1.51x.

## Candidates (no new RTL: all are GEMMs the core already runs)
- fewer weight bits for the whole layer;
- a coarse pass over the whole vocabulary (2-bit weights, or a leading block of a rotated basis), then exact int8 rows for the best k candidates only;
- clustering the vocabulary and reading only the probed clusters.

## Success criteria
Reference: the float output layer on the same hidden states. A method yields a candidate set; tokens can then only be drawn from it, so the **missing mass** (reference probability outside the set) is the total-variation distance it introduces.
1. Output-layer weight bytes read per decode step, counting every extra the method needs (rotation, centroids, copied candidate rows read and written), at least **4x** lower than the int8 layer.
2. The reference's top token is the method's top token at **>= 99.5 %** of positions.
3. Mean missing mass **<= 0.5 %**.
4. Held on two kinds of text the method was not tuned on: WikiText-2 test, and Python source. Any parameter is chosen on a third set (WikiText-2 validation).
5. The chosen method runs on the v22 RTL, bit-exact, and its cycles per decode step are measured there.

If nothing meets 1-4, report that, with the numbers.

## Result (2026-12-08): faster and closer on the top token, but criterion 3 FAILED

Method (`src/tpu/head.py`): centre the output matrix, take its 1280 leading principal directions, rotate them randomly (as in RaBitQ and rotated product quantisation), store rows as 2-bit digits.
The core does an int8 rotation GEMM and one 2-bit pass over the vocabulary; the HOST scores the best 10240 rows in int8 and the best 64 of those in float.
Parameters were chosen on WikiText-2 validation only (`tools/tpu_head_bench.py`, `results/tpu/i_head_two_stage.json`).

What did not work (validation screening, 1024 positions): int4 for the whole layer (top token 85 %), 2-bit or ternary for the whole layer (71 %, 65 %), clustering the vocabulary (needed half of it to match int8), and a first pass on principal directions WITHOUT the random rotation.

| | validation (chosen on) | WikiText-2 test | Python source | bar |
|---|---|---|---|---|
| weight bytes vs int8 layer | 4.63x fewer | 4.63x | 4.63x | >= 4x: **met** |
| same top token as float | 100 % | 99.98 % | 99.66 % | >= 99.5 %: **met** |
| mean missing mass | 0.48 % | **0.80 %** | **1.53 %** | <= 0.5 %: **failed** |
| p99 missing mass | 6.2 % | 9.7 % | 15.0 % | |
| mean total variation vs float | 0.71 % | 1.10 % | 1.66 % | |
| *int8 layer it replaces:* top token | 97.8 % | 97.2 % | 98.5 % | |
| *int8 layer:* mean total variation | 1.76 % | 1.90 % | 1.16 % | |

- Criterion 3 could not be met on the held-out text at this size: even a PERFECT ranking with 10240 candidates misses 0.57 % (test) and 0.85 % (code). The bar was written before these floors were known; it is not changed.
- Against the int8 layer it replaces, the two-stage layer agrees with the float layer on the top token more often on all three sets, and is closer in total variation on WikiText but further on code.
- **5 met.** MEASURED in RTL simulation (`results/tpu/i_head_cosim_n16.json`): 1536 matrix products bit-exact; **35.43 M cycles per decode step** against 53.18 M with the int8 layer = **1.50x**.
  The host also reads 26.5 MB of candidate rows per token; charged at the core's 16 bytes per cycle that is 1.66 M cycles, giving **1.43x**.
- Not counted: host compute (about 26 M int8 multiply-adds for the candidates, plus ranking 128256 scores), as for all other host work here. The greedy text of the co-simulated prompt is unchanged, which is one prompt and no more.
- Where sampled tokens matter beyond the top few thousand (high temperature without top-p or top-k), this layer is not equivalent to the full one.
