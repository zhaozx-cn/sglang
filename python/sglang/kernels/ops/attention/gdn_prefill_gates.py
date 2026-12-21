"""SGLang wrapper for the reusable NPU GDN gate Triton kernel."""
from sgl_kernel_npu.fla.gdn_prefill_gates import prepare_gdn_head_major_gates
__all__ = ["prepare_gdn_head_major_gates"]
