"""Fast integer GEMM that is exact by construction: int8 x int8 -> int32 computed with the host's float32 BLAS.

Proof: an int8 product has magnitude <= 128 * 128 = 2^14. float32 represents every integer of magnitude <= 2^24 exactly, and a sum of integers is computed without rounding as long as every partial sum
stays within that range, in any summation order (so also with BLAS blocking, SIMD reductions and fused multiply-add). A chunk of at most CHUNK = 2^24 / 2^14 = 1024 K columns satisfies this; we use
1023 and add the chunk results in int32. This is a REFERENCE for large-model quality runs, where numpy's integer matmul (no BLAS) is far too slow. It is tested equal to numpy int32 matmul on
random and worst-case operands (tests/test_tpu_exact.py); the RTL is still checked against the plain numpy int32 reference in co-simulation."""
from __future__ import annotations

import numpy as np

FLOAT32_EXACT_INT = 1 << 24                 # every integer up to this magnitude is exact in float32
INT8_PRODUCT_MAX = 128 * 128
CHUNK = FLOAT32_EXACT_INT // INT8_PRODUCT_MAX - 1


def igemm(xq: np.ndarray, wq: np.ndarray) -> np.ndarray:
    """xq [M,K] int8, wq [N,K] int8 -> int32 [M,N] (same contract as quant.igemm_reference)."""
    assert xq.dtype == np.int8 and wq.dtype == np.int8 and CHUNK * INT8_PRODUCT_MAX <= FLOAT32_EXACT_INT
    out = None
    for k0 in range(0, xq.shape[1], CHUNK):
        part = (xq[:, k0:k0 + CHUNK].astype(np.float32) @ wq[:, k0:k0 + CHUNK].astype(np.float32).T).astype(np.int32)
        out = part if out is None else out + part
    return out


def igemm_groups(xq: np.ndarray, wq: np.ndarray, group_cols: int) -> np.ndarray:
    """One exact int32 partial sum per group of `group_cols` K columns: [groups, M, N] (same contract as quant.igemm_groups_reference)."""
    return np.stack([igemm(xq[:, k0:k0 + group_cols], wq[:, k0:k0 + group_cols]) for k0 in range(0, xq.shape[1], group_cols)])
