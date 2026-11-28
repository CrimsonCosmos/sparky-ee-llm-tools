# Task E: serving stack (criteria written BEFORE building)

A single-process engine over ONE simulated chip: request queue, **continuous batching** (finished sequences leave and waiting ones join between decode steps), prefill of one admitted request per engine
iteration before the batched decode step, a **paged int8 KV cache** (fixed-size pages from a pool whose size is an input; admission reserves the pages a request can ever need, so nothing is preempted),
greedy decoding, and a small OpenAI-style `/v1/completions` server on localhost. The matrix unit is the RTL (cycles measured, every GEMM checked) or the exact numpy backend. All host float work stays on
the CPU and is **not** in the cycle counts.

| id | criterion |
|---|---|
| E1 correctness | every request's tokens equal those of the same request run ALONE through the unpaged model with the same quantisation (continuous batching and paging change no result); with the RTL backend every GEMM is bit-exact |
| E2 scheduler | tests: more requests than fit at once are all completed; pool exhaustion delays admission and never over-commits; all pages are returned; a request that can never fit is refused with a reason |
| E3 server | a real HTTP request to the server on localhost returns the same text as the engine; malformed requests get an error status |
| E4 accounting | simulated accelerator cycles per phase; tokens/s and energy as ESTIMATES with the clock and power as required inputs, printed with their source |
| E5 comparison | CPU reference on the same machine and requests: numpy float32 (BLAS). llama.cpp: NOT RUN unless installed. The comparison states that accelerator time is simulated cycles at an assumed clock and excludes host work, so it is not a like-for-like speed claim |
