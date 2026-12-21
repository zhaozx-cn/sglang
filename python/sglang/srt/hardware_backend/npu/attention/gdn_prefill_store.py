"""Compatibility import for the migrated GDN state-store kernel."""

from sglang.kernels.ops.attention.gdn_prefill_store import (
    store_gdn_prefill_states,
)

__all__ = ["store_gdn_prefill_states"]
