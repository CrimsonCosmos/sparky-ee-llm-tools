"""Serving engine on a tiny random model: the reference for every request is that request run ALONE through the unpaged model with the same quantisation."""
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from tpu import exact, quant, serving
from test_tpu_cluster_shapes import VOCAB, make_model


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    return make_model(tmp_path_factory.mktemp("serve"), inter=256)


def build(d):
    return serving.ServingLlama(d, igemm=exact.igemm, igemm_groups=exact.igemm_groups)


def alone(d, prompt, n):
    """Independent path: plain QuantLlama (int8 KV) with growing float arrays, one request, one token per step."""
    m = quant.QuantLlama(d, igemm=exact.igemm, igemm_groups=exact.igemm_groups); m.kv_int8 = True
    cache = m.new_cache()
    out = [int(np.argmax(m.forward(prompt, cache, 0)[-1]))]
    pos = len(prompt)
    while len(out) < n:
        out.append(int(np.argmax(m.forward_batch(np.array([out[-1]]), [cache], [pos])[0]))); pos += 1
    return out


def requests(count, seed):
    rng = np.random.default_rng(seed)
    return [(rng.integers(0, VOCAB, int(rng.integers(1, 14))), int(rng.integers(1, 12))) for _ in range(count)]


@pytest.mark.parametrize("static", [False, True])
def test_batched_paged_requests_equal_alone(model_dir, static):
    m = build(model_dir)
    pool = serving.PagedKV(m.cfg, pages=12, page_tokens=4)
    eng = serving.Engine(m, pool, max_batch=4, static_batching=static)
    spec = requests(11, 1)
    reqs = [eng.submit(serving.Request(p, n)) for p, n in spec]
    eng.run_until_idle()
    for r, (p, n) in zip(reqs, spec):
        assert r.finish_reason == "length" and r.tokens == alone(model_dir, p, n), (len(p), n)
    assert len(pool.free) == pool.total                                   # every page returned
    assert eng.stats["max_pages_in_use"] <= pool.total and max(eng.stats["batch_sizes"]) > 1
    assert len({r.admitted_at_iteration for r in reqs}) == len(reqs)       # one admission per iteration


def test_pool_pressure_delays_but_completes_and_impossible_request_is_refused(model_dir):
    m = build(model_dir)
    pool = serving.PagedKV(m.cfg, pages=4, page_tokens=4)                  # room for one long request at a time
    eng = serving.Engine(m, pool, max_batch=8)
    reqs = [eng.submit(serving.Request(np.arange(10), 6)) for _ in range(3)]
    too_big = eng.submit(serving.Request(np.arange(30), 6))
    assert too_big.error and "pages" in too_big.error and too_big.done.is_set()
    eng.run_until_idle()
    assert all(r.finish_reason == "length" and r.tokens == reqs[0].tokens for r in reqs)
    assert eng.stats["max_pages_in_use"] <= 4 and max(eng.stats["batch_sizes"]) == 1 and len(pool.free) == 4


def test_paged_store_holds_int8_and_detects_corruption(model_dir):
    """The comparison against the 'alone' run can fail: flipping bytes in the pool changes the output."""
    m = build(model_dir)
    pool = serving.PagedKV(m.cfg, pages=8, page_tokens=4)
    eng = serving.Engine(m, pool, max_batch=1)
    p = np.arange(5, 17)
    r = eng.submit(serving.Request(p, 10))
    eng.step()                                                              # admitted, prefilled, one decode step
    pool.q["v"][:] = -pool.q["v"]
    eng.run_until_idle()
    assert pool.q["v"].dtype == np.int8 and r.tokens != alone(model_dir, p, 10)


class _Tok:
    class _E:
        def __init__(self, ids):
            self.ids = ids

    def encode(self, s):
        return self._E([ord(c) % VOCAB for c in s])

    def decode(self, ids):
        return " ".join(str(i) for i in ids)


def test_http_completions_match_engine_and_reject_bad_requests(model_dir):
    m = build(model_dir)
    eng = serving.Engine(m, serving.PagedKV(m.cfg, 16, 4), max_batch=4)
    server, stop = serving.make_server(eng, _Tok(), "tiny")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/v1/completions"

    def post(body):
        return json.loads(urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=60).read())
    try:
        res = post({"prompt": "hello", "max_tokens": 6})
        assert res["choices"][0]["text"] == _Tok().decode(alone(model_dir, np.array(_Tok().encode("hello").ids), 6))
        assert res["usage"] == {"prompt_tokens": 5, "completion_tokens": 6, "total_tokens": 11}
        for bad in ({"prompt": "x"}, {"prompt": "x", "max_tokens": 2, "temperature": 0.7}, {"prompt": "", "max_tokens": 2}, {"prompt": "y" * 500, "max_tokens": 2}):
            with pytest.raises(urllib.error.HTTPError) as e:
                post(bad)
            assert e.value.code == 400
    finally:
        stop.set(); server.shutdown(); server.server_close()
