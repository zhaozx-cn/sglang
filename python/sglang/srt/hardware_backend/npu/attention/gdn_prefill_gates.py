import torch
import triton
import triton.language as tl


@triton.jit
def _prepare_gdn_head_major_gates(
    a_log, a, b, dt_bias, g, beta,
    tokens: tl.constexpr, heads: tl.constexpr,
    a_token_stride: tl.constexpr, a_head_stride: tl.constexpr,
    b_token_stride: tl.constexpr, b_head_stride: tl.constexpr,
    head_tile: tl.constexpr, token_tile: tl.constexpr,
):
    head = tl.program_id(1) * head_tile + tl.arange(0, head_tile)
    token = tl.program_id(0) * token_tile + tl.arange(0, token_tile)
    valid = (head[:, None] < heads) & (token[None, :] < tokens)
    bias = tl.load(dt_bias + head, head < heads, other=0).to(tl.float32)
    log_decay = tl.load(a_log + head, head < heads, other=0).to(tl.float32)
    a_offsets = token[None, :] * a_token_stride + head[:, None] * a_head_stride
    b_offsets = token[None, :] * b_token_stride + head[:, None] * b_head_stride
    x = tl.load(a + a_offsets, valid, other=0).to(tl.float32) + bias[:, None]
    softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    decay = -tl.exp(log_decay[:, None]) * softplus
    raw_beta = tl.load(b + b_offsets, valid, other=0)
    out_offsets = head[:, None] * tokens + token[None, :]
    tl.store(g + out_offsets, decay, valid)
    tl.store(beta + out_offsets, raw_beta, valid)


def prepare_gdn_head_major_gates(
    a_log: torch.Tensor, a: torch.Tensor, b: torch.Tensor, dt_bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens, heads = a.shape
    g = torch.empty((heads, tokens), dtype=torch.float32, device=a.device)
    beta = torch.empty((heads, tokens), dtype=torch.bfloat16, device=b.device)
    token_tile, head_tile = 128, 8
    grid = (triton.cdiv(tokens, token_tile), triton.cdiv(heads, head_tile))
    _prepare_gdn_head_major_gates[grid](
        a_log, a, b, dt_bias, g, beta, tokens, heads, *a.stride(), *b.stride(),
        head_tile, token_tile, num_warps=1,
    )
    return g, beta
