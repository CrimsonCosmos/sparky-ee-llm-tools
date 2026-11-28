"""A small serving engine over one (simulated) matrix unit: continuous batching, a paged int8 KV cache, greedy decoding, and an OpenAI-style completions server on localhost.
Host float work (norms, rope, softmax, SiLU, scales, sampling) runs on the CPU and is not part of any accelerator cycle count."""
from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from . import quant


class PagedKV:
    """A pool of fixed-size KV pages. A page holds `page_tokens` positions of every layer: keys and values as int8, with one float32 scale per (position, KV head) for each (the int8 KV format
    of quant.QuantLlama.kv_int8). A sequence reserves all the pages it can ever need when it is admitted, so an admitted request never runs out of memory."""

    def __init__(self, cfg, pages: int, page_tokens: int):
        self.cfg, self.page_tokens, self.total = cfg, page_tokens, pages
        shape = (pages, cfg.layers, page_tokens, cfg.kv_heads)
        self.q = {n: np.zeros(shape + (cfg.head_dim,), np.int8) for n in ("k", "v")}
        self.s = {n: np.zeros(shape, np.float32) for n in ("k", "v")}
        self.free = list(range(pages))

    @property
    def bytes_per_page(self) -> int:
        return sum(a[0].nbytes for a in self.q.values()) + sum(a[0].nbytes for a in self.s.values())

    def pages_for(self, tokens: int) -> int:
        return -(-tokens // self.page_tokens)

    def reserve(self, tokens: int):
        """A new sequence able to cache `tokens` positions, or None if the pool cannot hold it now."""
        n = self.pages_for(tokens)
        if n > len(self.free):
            return None
        pages, self.free = self.free[:n], self.free[n:]
        return PagedSequence(self, pages)


class PagedSequence:
    def __init__(self, pool: PagedKV, pages: list[int]):
        self.pool, self.pages = pool, pages
        self.length = [0] * pool.cfg.layers

    def extend(self, layer: int, k: np.ndarray, v: np.ndarray):
        pool, pt = self.pool, self.pool.page_tokens
        T, H, hd = k.shape
        start = self.length[layer]
        if start + T > len(self.pages) * pt:
            raise RuntimeError("sequence exceeds its reservation")
        for name, x in (("k", k), ("v", v)):
            q, s = quant.quant_rows(x.reshape(T * H, hd))
            q, s = q.reshape(T, H, hd), s.reshape(T, H)
            for i in range(T):
                page, off = self.pages[(start + i) // pt], (start + i) % pt
                pool.q[name][page, layer, off] = q[i]; pool.s[name][page, layer, off] = s[i]
        self.length[layer] += T
        return self.read(layer, "k"), self.read(layer, "v")

    def read(self, layer: int, name: str) -> np.ndarray:
        """The cached positions, dequantised: [S, kv_heads, hd] float32."""
        S, pt = self.length[layer], self.pool.page_tokens
        used = self.pages[:-(-S // pt)]
        q = np.concatenate([self.pool.q[name][p, layer] for p in used])[:S]
        s = np.concatenate([self.pool.s[name][p, layer] for p in used])[:S]
        return q.astype(np.float32) * s[..., None]

    def release(self):
        self.pool.free += self.pages
        self.pages = []


class ServingLlama(quant.QuantLlama):
    """QuantLlama with the int8 KV format; its caches are PagedSequence objects."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.kv_int8 = True

    def kv_extend(self, cache, layer, k, v):
        if isinstance(cache, PagedSequence):
            return cache.extend(layer, k, v)
        return super().kv_extend(cache, layer, k, v)


@dataclass(eq=False)                                      # identity, not field, equality: fields hold arrays
class Request:
    prompt_ids: np.ndarray
    max_new: int
    eos_id: int | None = None
    tokens: list[int] = field(default_factory=list)
    finish_reason: str | None = None
    error: str | None = None
    seq: PagedSequence | None = None
    done: threading.Event = field(default_factory=threading.Event)
    admitted_at_iteration: int | None = None


class Engine:
    """Each iteration: admit (and prefill) at most one waiting request if a batch slot and enough pages are free, then run ONE batched decode step over every running sequence, then retire the
    finished ones. `cycles()` returns the accelerator's cycle counter (0 for a software backend)."""

    def __init__(self, model: ServingLlama, pool: PagedKV, max_batch: int, cycles=lambda: 0, static_batching: bool = False):
        self.model, self.pool, self.max_batch, self.cycles = model, pool, max_batch, cycles
        self.static = static_batching                 # for comparison: admit only when the running batch is empty
        self.queue: deque[Request] = deque()
        self.running: list[Request] = []
        self.iteration = 0
        self.stats = {"prefill_cycles": 0, "decode_cycles": 0, "prefill_tokens": 0, "decode_tokens": 0, "decode_steps": 0, "batch_sizes": [], "max_pages_in_use": 0}
        self._filling = True

    def submit(self, req: Request) -> Request:
        need = req_positions(req)
        if len(req.prompt_ids) < 1 or req.max_new < 1:
            req.error = "prompt and max_new must be non-empty"
        elif self.pool.pages_for(need) > self.pool.total:
            req.error = f"needs {self.pool.pages_for(need)} KV pages, the pool has {self.pool.total}"
        if req.error:
            req.done.set()
        else:
            self.queue.append(req)
        return req

    def busy(self) -> bool:
        return bool(self.queue or self.running)

    def _admit(self) -> bool:
        if not self.queue or len(self.running) >= self.max_batch:
            return False
        req = self.queue[0]
        seq = self.pool.reserve(req_positions(req))
        if seq is None:
            return False
        self.queue.popleft()
        req.seq, req.admitted_at_iteration = seq, self.iteration
        c0 = self.cycles()
        logits = self.model.forward(req.prompt_ids, seq, 0)
        self.stats["prefill_cycles"] += self.cycles() - c0
        self.stats["prefill_tokens"] += len(req.prompt_ids)
        self.running.append(req)
        self._emit(req, int(np.argmax(logits[-1])))
        self.stats["max_pages_in_use"] = max(self.stats["max_pages_in_use"], self.pool.total - len(self.pool.free))
        return True

    def _emit(self, req: Request, token: int):
        req.tokens.append(token)
        if req.eos_id is not None and token == req.eos_id:
            req.finish_reason = "stop"
        elif len(req.tokens) >= req.max_new:
            req.finish_reason = "length"

    def _retire(self):
        for r in [r for r in self.running if r.finish_reason]:
            r.seq.release()
            self.running.remove(r)
            r.done.set()

    def step(self):
        self.iteration += 1
        if not self.static:
            self._admit()
        else:                                         # static batching: fill a batch (one prefill per iteration), run it to completion, then fill the next
            self._filling = self._filling or not self.running
            if self._filling:
                admitted = self._admit()
                self._retire()
                if admitted and self.queue and len(self.running) < self.max_batch:
                    return
                self._filling = False
        self._retire()
        if not self.running:
            return
        toks = np.array([r.tokens[-1] for r in self.running])
        starts = [r.seq.length[0] for r in self.running]
        c0 = self.cycles()
        logits = self.model.forward_batch(toks, [r.seq for r in self.running], starts)
        self.stats["decode_cycles"] += self.cycles() - c0
        self.stats["decode_steps"] += 1
        self.stats["decode_tokens"] += len(self.running)
        self.stats["batch_sizes"].append(len(self.running))
        for r, lg in zip(list(self.running), logits):
            self._emit(r, int(np.argmax(lg)))
        self._retire()

    def run_until_idle(self, limit: int = 100000):
        for _ in range(limit):
            if not self.busy():
                return
            self.step()
        raise RuntimeError("engine did not drain")


def req_positions(req: Request) -> int:
    """KV positions a request can need: the prompt plus every generated token that is fed back (the last one never is)."""
    return len(req.prompt_ids) + max(0, req.max_new - 1)


def make_server(engine: Engine, tokenizer, model_name: str, port: int = 0, info: dict | None = None):
    """OpenAI-style server on 127.0.0.1 (greedy only). Returns (server, engine thread stop event). The engine runs on its own thread; port 0 picks a free port."""
    wake, stop = threading.Event(), threading.Event()
    lock = threading.Lock()

    def loop():
        while not stop.is_set():
            with lock:
                busy = engine.busy()
                if busy:
                    engine.step()
            if not busy:
                wake.wait(0.05); wake.clear()
    threading.Thread(target=loop, daemon=True).start()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data))); self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/v1/models":
                return self._send(200, {"object": "list", "data": [{"id": model_name, "object": "model"}]})
            self._send(404, {"error": {"message": "unknown path"}})

        def do_POST(self):
            if self.path != "/v1/completions":
                return self._send(404, {"error": {"message": "unknown path"}})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                prompt, max_new = body["prompt"], int(body["max_tokens"])
                if not isinstance(prompt, str) or not prompt:
                    raise ValueError("prompt must be a non-empty string")
                if float(body.get("temperature", 0)) != 0 or body.get("stream") or body.get("n", 1) != 1:
                    raise ValueError("only greedy (temperature 0), non-streaming, n=1 is implemented")
            except (KeyError, ValueError, TypeError) as e:
                return self._send(400, {"error": {"message": f"bad request: {e}"}})
            req = Request(np.array(tokenizer.encode(prompt).ids), max_new)
            with lock:
                engine.submit(req)
            wake.set()
            if not req.done.wait(timeout=3600):
                return self._send(504, {"error": {"message": "timed out"}})
            if req.error:
                return self._send(400, {"error": {"message": req.error}})
            self._send(200, {"id": f"cmpl-{int(time.time() * 1000)}", "object": "text_completion", "model": model_name,
                             "choices": [{"index": 0, "text": tokenizer.decode(req.tokens), "finish_reason": req.finish_reason}],
                             "usage": {"prompt_tokens": len(req.prompt_ids), "completion_tokens": len(req.tokens), "total_tokens": len(req.prompt_ids) + len(req.tokens)},
                             **({"simulation": info} if info else {})})
    server = ThreadingHTTPServer(("127.0.0.1", port), H)
    return server, stop
