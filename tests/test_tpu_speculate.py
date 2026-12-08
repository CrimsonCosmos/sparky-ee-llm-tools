"""tpu.speculate against one-at-a-time greedy decoding, on a toy model whose next token depends on every cached token (so a stale cache entry changes the output)."""
import numpy as np
from tpu import speculate


class Toy:
    """Mostly repeats a period-7 pattern (so lookups often hit), perturbed by a function of the whole prefix (so they also miss)."""

    def new_cache(self):
        return [{"k": np.zeros(0, int), "v": np.zeros(0, int)}]

    def forward(self, tokens, cache, start):
        c = cache[0]
        assert len(c["k"]) == start, "cache length differs from the position"
        out = np.zeros((len(tokens), 50), np.float32)
        for i, t in enumerate(tokens):
            c["k"] = np.append(c["k"], t)
            c["v"] = c["k"]
            h = int((c["k"] * (1 + np.arange(len(c["k"])))).sum())
            nxt = (len(c["k"]) % 7) if h % 5 else 10 + h % 31
            out[i, nxt] = 1
        return out


PROMPT = [1, 2, 3, 4, 5, 6, 0, 1, 2, 3]


def test_same_tokens_as_greedy_and_fewer_steps():
    ref, ref_steps = speculate.generate(Toy(), PROMPT, 200, set())
    for n_min, g in [(1, 1), (1, 3), (2, 3), (3, 5)]:
        out, steps = speculate.generate(Toy(), PROMPT, 200, set(), n_min=n_min, g=g)
        assert out == ref, (n_min, g)
        assert len(steps) < len(ref_steps)
        assert steps == speculate.replay(PROMPT, ref, n_min, 3, g)
    assert len(ref) == 200 and len(ref_steps) == 199


def test_stop_token_ends_inside_a_guess():
    ref, _ = speculate.generate(Toy(), PROMPT, 100, set())
    stop = {ref[40]}
    a, _ = speculate.generate(Toy(), PROMPT, 100, stop)
    b, _ = speculate.generate(Toy(), PROMPT, 100, stop, g=3)
    assert a == b and a[-1] in stop and len(a) < 100


def test_propose():
    s = [5, 6, 7, 8, 5, 6]
    assert speculate.propose(s, 1, 3, 2) == [7, 8]
    assert speculate.propose([1, 2, 3], 1, 3, 3) == []
    assert speculate.propose(s, 3, 3, 2) == []
    assert speculate.propose([9, 1, 2, 4, 1, 3, 1], 1, 3, 1) == [3]       # the LATEST occurrence
