"""Closed-form cycle model of the TPU core (versions v3-v5 share the schedule; they differ only in array latency), fitted to and TESTED against the RTL (tests/test_tpu_perf.py checks exact equality
with the Verilator model over random shapes, bandwidths and latencies; the RTL is the reference, nothing here is used to produce the expected value).
GEMM of M rows over K x N weights on an NA x NA array:
    tiles T = ceil(K/NA) * ceil(N/NA);  L = cycles to stream one tile = ceil(NA * bd / bn). Exact when NA*bd/bn is an integer; for fractional rates (credit carries across tiles) the model is within max(2 cycles, 1 %) (tested) for a port delivering bn/bd beats (NA bytes each) per cycle;
    period P = max(M, L, NA + bubble): the shadow-weight write port takes one row per cycle, plus (v3-v5) one bubble at each tile hand-over;
    cycles = (T-1) * P + M + L + lat + (LAT + 3 + bubble) + (1 if lat == 0 and bn >= bd else 0),  LAT = array latency (2*NA - 1 for v3, 2*NA for v4/v5).
M larger than the activation-buffer depth `mmax` is chunked (weights re-streamed per chunk)."""
from __future__ import annotations
import functools
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Core:
    n: int = 16                 # array dimension
    mmax: int = 64              # activation rows per command
    bn: int = 1                 # beats per cycle numerator (one beat = n bytes)
    bd: int = 1
    lat: int = 0                # memory latency (cycles)
    array_lat_extra: int = 0    # 0 for v4/v5/v6 (LAT = 2n); -1 for v3 (LAT = 2n-1)
    bubble: int = 1             # idle cycle at each tile hand-over: 1 for v3-v5, 0 for v6 (swap decided in the cycle of the last weight beat)
    rows_per_beat: int = 1      # v15: weight rows per memory beat; a beat is rows_per_beat * n bytes and bn/bd counts THOSE beats (bd = rows_per_beat * bd0 keeps the byte bandwidth equal)
    banks: int = 1              # shadow banks per PE: 1 up to v14, 2 for v15, 4 for v22 (whose beats carry 4 rows of 2-bit digits: gemm_cycles counts ONE pass)


def two_bank_span(c: Core, m: int, tiles: int) -> int:
    """v15: cycles from the first tile's swap to the last one's, by recurrence over tiles (O(1) per tile). B = n/R beats per tile, tau = bd/bn cycles per beat, s_k = swap of tile k, done_k = its last beat:
        done_k = max(done_{k-1} + B tau, s_{k-2} + max(R - 1 + (B - 1) tau, n - 1))      (port rate; bank freed two swaps ago and the per-beat write rule)
        s_k    = max(s_{k-1} + max(m, 2), done_k + 1)                                    (activation rows; single-row commands need 2 cycles for the accumulator)"""
    beats_per_tile = c.n // c.rows_per_beat
    if c.bd % c.bn:                                     # fractional beats per cycle: leftover bandwidth carries from beat to beat, so follow the port beat by beat
        return _two_bank_span_by_beat(c, m, tiles, beats_per_tile)
    load = -(-beats_per_tile * c.bd // c.bn)
    first_done = (beats_per_tile - 1) * c.bd // c.bn
    held = max(c.rows_per_beat - 1 + first_done, c.n - 1)
    done, swaps = first_done, [first_done + 1]          # swaps of the last `banks` tiles, oldest first
    s0 = swaps[0]
    for _ in range(1, tiles):
        done = done + load if len(swaps) < c.banks else max(done + load, swaps[0] + held)
        swaps = (swaps + [max(swaps[-1] + max(m, 2), done + 1)])[-c.banks:]
    return swaps[-1] - s0


def core_for(version: str, **kw) -> Core:
    """The schedule parameters of an RTL version (v3 onwards; each entry is checked cycle-exact by tests/test_tpu_perf.py): v3 array latency 2n-1; v3-v5 one hand-over bubble; v6+ none;
    v10+ one more cycle for the pipelined accumulator; v17 one more for the two-stage multiplier, v18 one more for registered multiplier operands."""
    v = int(version.lstrip("v"))
    if v < 3:
        raise ValueError("the closed-form model covers v3 onwards")
    if v == 22:                                         # ternary digit core, based on v15 (not on v17-v21)
        return Core(array_lat_extra=1, bubble=0, banks=4, rows_per_beat=4, **kw)
    return Core(array_lat_extra=-1 if v == 3 else (3 if v >= 18 else 2 if v == 17 else 1 if v >= 10 else 0), bubble=1 if v <= 5 else 0, banks=2 if v == 15 else 1, **kw)


def _two_bank_span_by_beat(c: Core, m: int, tiles: int, beats_per_tile: int) -> int:
    """Same recurrence with the memory port's credit counter: a beat arrives when the accumulated credit (+bn per cycle) reaches bd; a beat that cannot be accepted yet is held and no credit
    accrues while it is held."""
    credit, t, first_swap = 0, 0, 0
    swaps: list[int] = []
    for k in range(tiles):
        for g in range(beats_per_tile):
            wait = max(1, -(-(c.bd - credit) // c.bn))
            credit += wait * c.bn - c.bd
            t += wait
            if len(swaps) == c.banks:                                # the swap that last read this bank: tile k - banks
                t = max(t, swaps[0] + (g + 1) * c.rows_per_beat - 1)
        s = t + 1 if not swaps else max(swaps[-1] + max(m, 2), t + 1)
        if not swaps:
            first_swap = s
        swaps = (swaps + [s])[-c.banks:]
    return swaps[-1] - first_swap


def gemm_cycles(c: Core, m: int, k: int, n_out: int, cores: int = 1) -> int:
    """`cores` arrays (tpu_multi) split the output column tiles; the slowest core (largest share, ceil(nt/cores) tiles) sets the time."""
    if cores > 1:
        n_out = -(-(-(-n_out // c.n)) // cores) * c.n
    total = 0
    for m0 in range(0, m, c.mmax):
        mm = min(c.mmax, m - m0)
        t = -(-k // c.n) * -(-n_out // c.n)
        beats = -(-(c.n // c.rows_per_beat) * c.bd // c.bn)
        span = two_bank_span(c, mm, t) if c.banks >= 2 else (t - 1) * max(mm, beats, c.n + c.bubble)
        edge = 1 if (c.lat == 0 and c.bn >= c.bd) else 0
        total += span + mm + beats + c.lat + (2 * c.n + c.array_lat_extra) + 3 + c.bubble + edge
    return total


def queued_cycles(c: Core, cmds: list[tuple[int, int, int, bool]], done_extra: int = 1) -> int:
    """Cycles of a command stream on the queued core (v21) in the host/memory model of hardware/tpu/tb/harness_queue.cpp: `cmds` is [(m, k, n_out, barrier)] with m <= mmax; the result runs from the
    first activation write to the last cmd_done. Needs an integer number of cycles per memory beat (bd % bn == 0). Tested for equality with the RTL (tests/test_tpu_queue.py).
        fill_i  = kt m activation writes, starting at max(accept_{i-1} + 1, end_{i-2} + 1 (its slot is free), done_{i-1} + 1 if barrier); the command is accepted right after
        request = max(accept + 2, previous request + 3)
        beat    = presented tau = bd/bn cycles after the previous one was taken (a request's first beat: no earlier than request + lat); taken once the shadow is free (after the previous swap)
        swap_k  = max(last beat of tile k, swap_{k-1} + m of tile k-1)
        end_i   = swap of its last tile + m;  done_i = end_i + array latency + done_extra"""
    if c.bd % c.bn:
        raise ValueError("the queued model needs an integer number of cycles per beat")
    tau, latency = c.bd // c.bn, 2 * c.n + c.array_lat_extra
    accept = -1
    ends: list[int] = []
    done = 0
    request = -3
    beat = None            # cycle the previous beat was taken
    swap, prev_m = None, 0
    for i, (m, k, n_out, barrier) in enumerate(cmds):
        kt, nt = -(-k // c.n), -(-n_out // c.n)
        start = max(accept + 1, ends[i - 2] + 1 if i >= 2 else 0, done + 1 if (barrier and i) else 0)
        accept = start + kt * m
        request = max(accept + 2, request + 3)
        for t in range(kt * nt):
            if t:
                first = beat + tau
            else:                                   # the request's first beat: also waits for the memory latency and for the request handshake
                first = max((request + c.lat if beat is None else max(beat, request + c.lat)) + tau, request + 2)
            if swap is not None:
                first = max(first, swap + 1)
            beat = first + (c.n - 1) * tau
            swap = beat if swap is None else max(beat, swap + prev_m)
            prev_m = m
        ends.append(swap + m)
        done = ends[-1] + latency + done_extra
    return done


def workload_gemms(layers: int, hidden: int, heads: int, kv_heads: int, head_dim: int, ffn: int, vocab: int, m: int, ctx: int, gqa_group: bool = True) -> list[tuple[int, int, int]]:
    """GEMM list (M, K, N) of one forward step of a Llama-style model for `m` rows (tokens in prefill, sequences in batched decode) with `ctx` cached positions per sequence.
    Attention GEMMs are per sequence (rows = query heads of one KV group when gqa_group); counted once per sequence for the m rows (m sequences => m times)."""
    rep = heads // kv_heads
    g = []
    for _ in range(layers):
        g += [(m, hidden, heads * head_dim), (m, hidden, kv_heads * head_dim), (m, hidden, kv_heads * head_dim), (m, heads * head_dim, hidden),
              (m, hidden, ffn), (m, hidden, ffn), (m, ffn, hidden)]
        for _seq in range(m):                       # decode: one query row per sequence; prefill callers pass m=1 per-sequence tokens separately
            for _kv in range(kv_heads):
                rows = rep if gqa_group else 1
                for _r in range(1 if gqa_group else rep):
                    g += [(rows, head_dim, ctx), (rows, ctx, head_dim)]
    g.append((m, hidden, vocab))
    return g


def workload_cycles(c: Core, gemms: list[tuple[int, int, int]]) -> int:
    return sum(gemm_cycles(c, *x) for x in gemms)


MODELS = {   # published architecture shapes (config.json of the open-weight models)
    "smollm2-135m": dict(layers=30, hidden=576, heads=9, kv_heads=3, head_dim=64, ffn=1536, vocab=49152),
    "llama-3-8b": dict(layers=32, hidden=4096, heads=32, kv_heads=8, head_dim=128, ffn=14336, vocab=128256),
}


def decode_step_cycles(core: Core, cores: int, model: dict, batch: int, ctx: int, gqa_group: bool = True) -> int:
    """Cycles of one batched decode step: batch sequences, each with ctx cached positions, `cores` arrays splitting the output columns of every GEMM."""
    return sum(gemm_cycles(core, m, k, n, cores) for m, k, n in workload_gemms(m=batch, ctx=ctx, gqa_group=gqa_group, **model))


def project(model: str, n: int, cores: int, clock_hz: float, batch: int, ctx: int, bubble: int = 0, mem_beats: tuple[int, int] = (1, 1), lat: int = 0) -> dict:
    """Throughput projection with the RTL-validated schedule; clock and memory rate are inputs (assumptions), not results."""
    core = Core(n=n, mmax=max(64, batch), bn=mem_beats[0], bd=mem_beats[1], lat=lat, bubble=bubble)
    cyc = decode_step_cycles(core, cores, MODELS[model], batch, ctx)
    return {"model": model, "n": n, "cores": cores, "clock_hz": clock_hz, "batch": batch, "ctx": ctx, "cycles_per_step": cyc, "steps_per_s": clock_hz / cyc, "tokens_per_s": batch * clock_hz / cyc,
            "weight_port_gb_per_s": n * cores * mem_beats[0] / mem_beats[1] * clock_hz / 1e9, "peak_tops": 2 * n * n * cores * clock_hz / 1e12}


def ring_allgather_cycles(chips: int, nbytes: int, link_bytes_per_cycle: int) -> int:
    """Cycles of the RTL ring all-gather (hardware/tpu/v11/tpu_ring.v): every chip contributes `nbytes`; beats = ceil(nbytes / link width); the link of every node carries (chips-1)*beats beats
    back to back (own vector first, then cut-through forwarding), plus one cycle of delivery; with very short vectors the C-1 hop latency (twice: out and back around) dominates.
    Exact against the RTL (tests/test_tpu_ring.py)."""
    if chips <= 1:
        return 0
    nb = -(-nbytes // link_bytes_per_cycle)
    return max((chips - 1) * nb + 1, 2 * (chips - 1))


def ring_allreduce_cycles(chips: int, nbytes: int, link_bytes_per_cycle: int, version: str = "v13") -> int:
    """Cycles of the RTL ring all-reduce (hardware/tpu/v12_ring_allreduce.v): the vector (nbytes of float32) is padded to C chunks of nbc beats (beat = link width); 2 (C-1) steps (reduce-scatter then all-gather)
    of nbc + 6 cycles (v13, 4-stage pipelined adder; nbc + 1 for the v12 combinational-adder node), plus one cycle for the start pulse. Exact against the RTL (tests/test_tpu_ring.py)."""
    if chips <= 1:
        return 0
    beats = -(-nbytes // link_bytes_per_cycle)
    nbc = -(-beats // chips)
    step = nbc + (6 if version == "v13" else 1)      # v13: receive capture + 4-stage float adder + write-back; v12: combinational adder
    return 2 * (chips - 1) * step + 1


def ring_fc_full_rate_credit(latency: int, bn: int = 1, bd: int = 1) -> int:
    """Receive-buffer beats needed to keep a v16 link busy: the credit round trip (2 latency + 4 cycles) times the rate (the bandwidth-delay product)."""
    return -(-(2 * latency + 4) * bn // bd)


@functools.lru_cache(maxsize=4096)
def ring_allreduce_fc_cycles(chips: int, nbc: int, bn: int = 1, bd: int = 1, latency: int = 0, credit: int = 64, rs_only: bool = False) -> int:
    """Cycles of the flow-controlled ring all-reduce (v16, hardware/tpu/v16_ring_flow.v) with IDENTICAL links: chunks of nbc beats, link rate bn/bd beats per core cycle (bn <= bd), one-way latency
    in core cycles, `credit` beats of receive buffer. By symmetry every node follows one timeline; for beat i (counted over all 2(C-1) steps), S = first cycle of its step:
        send_i = max(S, port ready, pop_(i-credit) + 2 + latency)        (the credit comes back over the link)
        pop_i  = max(send_i + 2 + latency, pop_(i-1) + 1, S)             (register, link, FIFO write)
        step ends at max(pop_last + 5, send_last)                        (4-stage adder + write-back)
    Exact against the RTL (tests/test_tpu_ring_flow.py). With credit >= the round trip (about 2 latency + 4 cycles, times the rate) the link runs at full rate and a step takes
    nbc/rate + latency + 7 cycles; below that, throughput falls to `credit` beats per round trip."""
    if chips <= 1:
        return 0
    if bn > bd:
        raise ValueError("the link model delivers at most one beat per core cycle (bn <= bd)")
    pops: list[int] = []
    acc, t_prev, start, end = bd - 1, None, 1, 0
    for _step in range((1 if rs_only else 2) * (chips - 1)):
        pop = -1
        for b in range(nbc):
            i = len(pops)
            t = start
            if i >= credit:
                t = max(t, pops[i - credit] + 2 + latency)
            if t_prev is not None:
                # port: after a send the accumulator holds the remainder `acc`; k idle cycles later it holds min(acc + k bn, bd - 1)
                need = max(0, -(-(bd - bn - acc) // bn))
                t = max(t, t_prev + 1 + need)
                acc = min(acc + (t - t_prev - 1) * bn, bd - 1)
            acc = acc + bn - bd
            t_prev = t
            pop = max(t + 2 + latency, (pops[-1] + 1) if pops else 0, start)
            pops.append(pop)
        end = max(pop + 5, t_prev)
        start = end + 1
    return end + 1
