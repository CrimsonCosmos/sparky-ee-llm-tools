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

## Result (2026-12-08)
Setting chosen on 8 development requests: match as little as 1 token, propose up to 3 (modelled 1.48x copy, 1.03x open there).
Held-out: 16 copy requests and 8 open ones, up to 128 new tokens each (`results/tpu/j_speculate_heldout.json`). Cycles MODELLED.

| Criterion | Bar | Measured | |
|---|---|---|---|
| 1. Same tokens as plain greedy | every request | 24 of 24 | met |
| 2. Copy-heavy, cycles per token | >= 1.5x fewer | **1.46x** (per request 1.07x to 2.25x, median 1.54x) | **not met** |
| 3. Open-ended | >= 0.97x | 1.04x (worst single request 0.97x) | met |
| 4. Setting chosen on separate prompts | | development set | met |

Copy requests split 1.32x on the 8 code edits and 1.64x on the 8 paragraph tasks. Copy-heavy requests produced 1.65 tokens per step, open-ended 1.11.
The bar was not moved. The shortfall comes from guess accuracy: the ceiling needs all three guesses right every step.

Not tried: a draft model, a smarter proposer, tree-shaped guesses. A larger step does not help on this core (compute-bound past 4 tokens).

## RTL (criterion 5: met)
Held-out request 3 (a code edit, modelled 1.53x over its whole reply, close to the median), first 16 new tokens, v22 N = 16, both ways (`results/tpu/j_speculate_cosim_n16.json`).
14848 matrix products, all bit-exact; same tokens; on all 29 decode steps the RTL cycle count equals the cycle model's (error 0).
**Speed-up over those 16 tokens: 0.99x with the host's candidate reads charged (1.05x core only).** They are mostly the reply's preamble, where there is little to copy.
So the RTL run confirms correctness and the cycle model, not the 1.46x; that figure rests on the model. The prompt pass ran in numpy.
Request 0 was the tool's default and is the best of the 16, so it was not used (request chosen after the held-out numbers were known).
