# J: speculative decoding for BitNet b1.58 on the ternary core

Written before measuring any guess accuracy (2026-12-08).

## Ceiling (MODELLED, cycle model at context 128, two-stage output layer, host candidate reads charged)
Checking M tokens in one step costs 1.00x, 1.05x, 1.11x, 1.16x a single step for M = 1..4. From M = 4 the core is compute-bound (four weight rows arrive per beat), so M = 8 costs 2.31x.
With every guess right the ceiling is **3.45x** at M = 4 (three guesses). Larger M cannot beat it.

## Method
Guesses without a draft model ("prompt lookup"): find the latest earlier occurrence of the last n tokens in the context and propose what followed it. No guess, no extra cost.
The model checks all of them in one step; rejected positions are dropped from the key/value cache. Greedy decoding only.

## Success criteria
1. The tokens equal plain one-token greedy decoding on the same model, on every evaluated prompt.
2. On held-out copy-heavy requests (edit this code, answer from this text): at least **1.5x** fewer modelled cycles per generated token.
3. On held-out open-ended requests: no worse than **0.97x**.
4. Guess length and minimum match length are chosen on separate development prompts.
5. One held-out run on the v22 RTL: bit-exact, same tokens, cycles measured.

If 2 or 3 fails, report it with the numbers.
