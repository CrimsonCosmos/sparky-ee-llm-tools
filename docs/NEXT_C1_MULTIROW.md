# Task C1: multi-row weight write (design analysis and criteria written BEFORE building)

## Hazard analysis
v6-v10 write one weight row per cycle into one shadow register per PE; the swap tag of a tile reaches PE(i,j) at `t0 + i + j` (activation skew), and the write path has the matching column skew
`j`. With R rows per beat, row i is written `floor(i/R)` cycles after the beat that starts the tile, but the swap wave still moves down one row per cycle. With ONE shadow register, the write of
the next tile into PE(i,j) must not precede that PE's swap of the previous tile: for the last row this forces the load to start at `t0 + N - N/R`, so it ends at `t0 + N`: the tile period stays
`>= N` for every R. A faster port alone buys nothing.

v15 gives each PE **two shadow banks** (tile k loads into bank k mod 2; the swap tag carries the bank bit). A bank is free after the swap that consumed it, i.e. the swap TWO tiles earlier, so
each PE's write window is two tile periods wide. Rule enforced per beat g (rows gR..gR+R-1): the beat may be written in cycle c only if `c - t_prev >= (g+1)R - 1` (its highest row), where `t_prev`
is the cycle in which the swap that last read this bank entered PE(0,0). For R = 1 the rule holds automatically. The earliest swap of a tile then satisfies `t_k >= t_(k-2) + N`, i.e. `2P >= N`; the memory port needs `P >= N/(R * beats
per cycle)`; activations need `P >= M`; the accumulator's two-stage read-modify-write needs `P >= 2`.
Cost: one more 8-bit register and a 2:1 multiplexer per PE (area to be measured by synthesis), R column-skew chains on the write path, and a memory port R times wider.

## Criteria
| id | criterion |
|---|---|
| C1.1 | v15 bit-exact against numpy for R in {1, 2, 4} over random shapes (edge tiles, M above and below N, K-groups) with throttled and delayed memory; a test that removes the per-beat rule must FAIL (the hazard is real and the tests can see it) |
| C1.2 | closed-form cycle model extended and checked against the RTL (exact for integer beats per tile, else max(2 cycles, 1 %)) |
| C1.3 | co-simulation on a real model, every GEMM bit-exact; speed-up reported at equal AND at R-times memory bandwidth, so the part bought with bandwidth is visible |
| C1.4 | PE / array area cost from synthesis, labelled pre-layout |

Expected (projection from `docs/TPU_GAP.md`, to be replaced by the measurement): 1.1x at N=16 with 16 sequences; none at equal bandwidth when the run is memory bound.

**Correction (first build):** the criteria first stated the rule as `c - t_prev >= (R-1)(g+1)` with `2P >= N - N/R + 1`. That was wrong (it subtracted the beat index from the row offset). The
throttled random tests failed for every R > 1 (e.g. 16 of 40 cases at R = 2) and passed at R = 1; the rule above replaces it. The criteria themselves are unchanged.
