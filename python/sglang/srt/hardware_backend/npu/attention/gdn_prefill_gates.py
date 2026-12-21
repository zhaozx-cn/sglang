"""Compatibility import for the migrated GDN gate kernel."""

from sglang.kernels.ops.attention.gdn_prefill_gates import (
    prepare_gdn_head_major_gates,
)

__all__ = ["prepare_gdn_head_major_gates"]
