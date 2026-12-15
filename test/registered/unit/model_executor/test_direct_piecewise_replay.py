import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from sglang.srt.compilation.compile import _build_direct_replay, _direct_replay_output


@pytest.fixture
def replay_inputs():
    model = torch.nn.Linear(4, 4, bias=False)
    env = ShapeEnv()
    with FakeTensorMode(shape_env=env):
        tokens = env.create_unbacked_symint()
        hidden = torch.empty((tokens, 4))
        positions = torch.empty((3, tokens), dtype=torch.long)

    graph = torch.fx.Graph()
    token_node = graph.placeholder("s0")
    token_node.meta["example_value"] = tokens
    hidden_node = graph.placeholder("L_kwargs_hidden_")
    hidden_node.meta["example_value"] = hidden
    weight_node = graph.placeholder("L_self_parameters_weight_")
    position_node = graph.placeholder("L_kwargs_positions_")
    position_node.meta["example_value"] = positions
    graph.output((token_node, hidden_node, weight_node, position_node))
    module = torch.fx.GraphModule(torch.nn.Module(), graph)

    warmup = {
        "hidden": torch.randn(8, 4),
        "positions": torch.zeros(3, 8, dtype=torch.long),
    }
    captured = (8, warmup["hidden"], model.weight, warmup["positions"])
    return module, captured, warmup, model


def test_direct_replay_rebinds_dynamic_inputs(replay_inputs):
    graph, captured, warmup, model = replay_inputs
    bind = _build_direct_replay(graph, captured, warmup, model)
    assert bind is not None
    hidden = torch.randn(11, 4)
    positions = torch.zeros(3, 11, dtype=torch.long)
    inputs = bind({"hidden": hidden, "positions": positions})
    assert inputs[0] == 11
    assert inputs[1] is hidden
    assert inputs[2] is model.weight
    assert inputs[3] is positions
    assert bind({"hidden": hidden, "positions": warmup["positions"]}) is None
    assert bind({"hidden": hidden.to(torch.float64), "positions": positions}) is None


def test_direct_replay_rejects_unbound_tensor(replay_inputs):
    graph, captured, warmup, model = replay_inputs
    unbound = captured[:2] + (torch.empty_like(model.weight),) + captured[3:]
    assert _build_direct_replay(graph, unbound, warmup, model) is None


def test_direct_replay_unwraps_a_single_backend_output():
    output = torch.empty(2)

    def graph(value):
        return (value,)

    replay = _direct_replay_output(graph, graph(output), output)
    assert replay is not None
    live_output = torch.empty(3)
    assert replay(live_output) is live_output
    assert _direct_replay_output(graph, graph(output), torch.empty_like(output)) is None


def test_direct_replay_binds_symbolic_stride():
    env = ShapeEnv()
    with FakeTensorMode(shape_env=env):
        stride = env.create_unbacked_symint()
        fake = torch.empty_strided((3, 8), (stride, 1), dtype=torch.long)

    graph = torch.fx.Graph()
    stride_node = graph.placeholder("s0")
    stride_node.meta["example_value"] = stride
    positions_node = graph.placeholder("L_kwargs_positions_")
    positions_node.meta["example_value"] = fake
    graph.output((stride_node, positions_node))
    module = torch.fx.GraphModule(torch.nn.Module(), graph)

    warmup = torch.zeros((3, 16), dtype=torch.long)[:, :8]
    bind = _build_direct_replay(
        module, (16, warmup), {"positions": warmup}, torch.nn.Module()
    )
    assert bind is not None
    live = torch.ones((3, 16), dtype=torch.long)[:, :8]
    inputs = bind({"positions": live})
    assert inputs[0] == live.stride(0)
    assert inputs[1] is live
