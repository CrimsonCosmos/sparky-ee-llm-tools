"""Pipeline timeline composition (hand-computed cases) and the staged model on a tiny random model with the numpy backend."""
import numpy as np

from tpu import cluster, llm, pipeline
from test_tpu_cluster_shapes import PROMPT, make_model


def test_makespan_hand_cases():
    c = np.full((1, 1, 3), 10)                       # one micro-batch, three stages: stages are sequential, plus two hand-overs
    assert pipeline.pipeline_makespan(c, 2) == 34
    c = np.full((1, 3, 2), 10)                       # three micro-batches, two stages, no hop: classic pipeline (3 + 2 - 1) * 10
    assert pipeline.pipeline_makespan(c, 0) == 40
    c = np.full((2, 1, 2), 10)                       # one micro-batch cannot overlap its own next step
    assert pipeline.pipeline_makespan(c, 1) == 2 * (10 + 1 + 10)
    c = np.array([[[5, 20], [5, 20]]])               # unbalanced: the slow stage sets the pace
    assert pipeline.pipeline_makespan(c, 0) == 5 + 20 + 20


def test_staged_model_equals_unstaged_and_routes_by_layer(tmp_path):
    d = make_model(tmp_path, inter=256)
    one = pipeline.StagedLlama(d, [cluster.RefBackend()])
    bes = [cluster.RefBackend(), cluster.RefBackend()]
    two = pipeline.StagedLlama(d, bes)
    a = one.forward(PROMPT, one.new_cache(), 0)
    b = two.forward(PROMPT, two.new_cache(), 0)
    assert np.array_equal(a, b)
    assert bes[0].calls > 0 and bes[1].calls == bes[0].calls + 1          # two equal layers, one per stage; the second stage also has the head
    assert isinstance(llm.Llama(d), llm.Llama)
