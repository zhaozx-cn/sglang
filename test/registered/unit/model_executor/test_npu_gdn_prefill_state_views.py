from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.hardware_backend.npu.attention.ascend_gdn_backend import (
    AscendGDNAttnBackend,
)
from sglang.srt.mem_cache.memory_pool import MambaPool


def test_piecewise_prefill_state_reuses_live_views_and_routes_every_call():
    pool = MambaPool.State(conv=[torch.zeros(2, 3)], temporal=torch.zeros(2, 3))
    view = SimpleNamespace(
        mamba_cache=pool, mamba2_layer_cache=Mock(side_effect=pool.at_layer_idx)
    )
    route = SimpleNamespace(view=view, view_layer_id=0)
    backend = AscendGDNAttnBackend.__new__(AscendGDNAttnBackend)
    backend._prefill_state_views = {}
    backend.state_layer = Mock(return_value=route)

    first = backend._get_piecewise_prefill_state(7)
    pool.conv[0][0].fill_(3)
    first.temporal.fill_(5)

    assert backend._get_piecewise_prefill_state(7) is first
    torch.testing.assert_close(first.conv[0], torch.full((3,), 3.0))
    torch.testing.assert_close(pool.temporal[0], torch.full((3,), 5.0))
    assert backend.state_layer.call_count == 2
    view.mamba2_layer_cache.assert_called_once_with(0)

    route.view_layer_id = 1
    remapped = backend._get_piecewise_prefill_state(7)
    assert remapped is not first
    assert remapped.temporal.data_ptr() == pool.temporal[1].data_ptr()

    replacement = MambaPool.State(
        conv=[torch.zeros_like(pool.conv[0])], temporal=torch.zeros_like(pool.temporal)
    )
    view.mamba_cache = replacement
    view.mamba2_layer_cache.side_effect = replacement.at_layer_idx
    rebuilt = backend._get_piecewise_prefill_state(7)
    assert rebuilt is not remapped
    assert rebuilt.temporal.data_ptr() == replacement.temporal[1].data_ptr()
    assert backend._get_piecewise_prefill_state(7) is rebuilt
    assert backend.state_layer.call_count == 5
    assert view.mamba2_layer_cache.call_count == 3
