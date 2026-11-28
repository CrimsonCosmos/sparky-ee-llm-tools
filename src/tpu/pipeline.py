"""Pipeline-parallel and data-parallel execution on RTL chips (every chip is its own Verilator simulation).

Pipeline parallel (PP): the layers are cut into `pp` consecutive stages, one chip each (the last stage also has the lm_head). The batch is cut into `microbatches`; each (micro-batch, stage)
is executed on that stage's chip and its RTL cycles are measured. Data parallel (DP): `dp` chips each hold the whole model and serve a disjoint part of the batch.
What is MEASURED is the cycle count of every chip for every piece of work. The TIMELINE (which piece starts when) is composed from those measurements by `pipeline_makespan` under the stated
assumptions: a stage handles one micro-batch at a time, in order; handing activations to the next stage costs `rows * hidden * 4 bytes / link bytes per cycle` cycles on a link that overlaps
with computation of other micro-batches; a micro-batch's next decode step starts only after its previous step left the last stage. There is no inter-chip RTL for the hand-over."""
from __future__ import annotations

import re

import numpy as np

from . import quant

_LAYER = re.compile(r"model\.layers\.(\d+)\.")


class StagedLlama(quant.QuantLlama):
    """QuantLlama whose GEMMs run on the chip that owns the current layer. `stage_backends[s]` has igemm / igemm_groups / cycles (cluster.RtlBackend or cluster.RefBackend)."""

    def __init__(self, model_dir, stage_backends: list):
        self._stage = 0
        self.stage_backends = stage_backends
        super().__init__(model_dir, igemm=lambda x, w: self.stage_backends[self._stage].igemm(x, w),
                         igemm_groups=lambda x, w, g: self.stage_backends[self._stage].igemm_groups(x, w, g))
        self.pp = len(stage_backends)

    def stage_of_layer(self, layer: int) -> int:
        return layer * self.pp // self.cfg.layers

    def _select(self, name: str):
        m = _LAYER.search(name)
        self._stage = self.stage_of_layer(int(m.group(1))) if m else self.pp - 1          # not in a layer: the final head, on the last stage

    def linear(self, x, name):
        self._select(name)
        return super().linear(x, name)

    def linear_multi(self, x, names):
        self._select(names[0])                       # the attention GEMMs that follow belong to the same layer, so the selection stays
        return super().linear_multi(x, names)

    def cycles(self) -> list[int]:
        return [b.cycles for b in self.stage_backends]


def pipeline_makespan(cyc: np.ndarray, hop: int) -> int:
    """cyc[step, microbatch, stage] measured cycles. Returns the cycle at which the last micro-batch of the last step leaves the last stage."""
    steps, mbs, stages = cyc.shape
    chip_free = [0] * stages
    ready = [0] * mbs                     # when each micro-batch may enter stage 0 (its previous token exists)
    end = 0
    for t in range(steps):
        for b in range(mbs):
            at = ready[b]
            for s in range(stages):
                start = max(at, chip_free[s])
                done = start + int(cyc[t, b, s])
                chip_free[s] = done
                at = done + (hop if s + 1 < stages else 0)
            ready[b] = at
            end = max(end, at)
    return end
