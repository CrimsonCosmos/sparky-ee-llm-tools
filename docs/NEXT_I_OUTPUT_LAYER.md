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
