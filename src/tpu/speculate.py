"""Greedy decoding with guesses looked up in the context ("prompt lookup", no draft model): docs/NEXT_J_SPECULATIVE.md. The model checks the guesses in one multi-token step; rejected positions are
cut from the key/value cache, so the tokens are those of one-at-a-time greedy decoding."""
from __future__ import annotations

import numpy as np


def propose(seq: list[int], n_min: int, n_max: int, g: int) -> list[int]:
    """Up to g tokens that followed the latest earlier occurrence of the longest tail of `seq` (n_max down to n_min tokens); [] if no tail occurred before."""
    if g <= 0:
        return []
    for n in range(min(n_max, len(seq) - 1), n_min - 1, -1):
        tail = seq[-n:]
        for i in range(len(seq) - n - 1, -1, -1):
            if seq[i:i + n] == tail:
                return seq[i + n:i + n + g]
    return []


def generate(model, prompt: list[int], max_new: int, stop: set[int], n_min: int = 1, n_max: int = 3, g: int = 0) -> tuple[list[int], list[tuple[int, int]]]:
    """Returns (new tokens, steps); one step is (tokens fed, tokens already cached). g = 0 is plain greedy decoding. The prompt pass is not listed as a step."""
    cache = model.new_cache()
    out = [int(model.forward(np.array(prompt), cache, 0)[-1].argmax())]
    cached, steps = len(prompt), []
    while len(out) < max_new and out[-1] not in stop:
        draft = propose(prompt + out, n_min, n_max, g)
        feed = [out[-1]] + draft
        pred = model.forward(np.array(feed), cache, cached).argmax(-1)
        accepted = 0
        while accepted < len(draft) and pred[accepted] == draft[accepted]:
            accepted += 1
        steps.append((len(feed), cached))
        cached += 1 + accepted
        for layer in cache:
            layer["k"], layer["v"] = layer["k"][:cached], layer["v"][:cached]
        for t in [*draft[:accepted], int(pred[accepted])]:
            out.append(t)
            if t in stop or len(out) >= max_new:
                break
    return out, steps


def replay(prompt: list[int], out: list[int], n_min: int, n_max: int, g: int) -> list[tuple[int, int]]:
    """The steps generate() would take, computed from the known greedy tokens `out` without running the model."""
    done, steps = 1, []
    while done < len(out):
        draft = propose(prompt + out[:done], n_min, n_max, g)
        accepted = 0
        while accepted < len(draft) and done + accepted < len(out) and out[done + accepted] == draft[accepted]:
            accepted += 1
        steps.append((1 + len(draft), len(prompt) + done - 1))
        done += accepted + 1
    return steps
