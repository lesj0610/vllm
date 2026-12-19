# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer's `fp8_ds_mla` sparse MQA attention for SM8x (Ampere, Ada).

`flashinfer.sparse.qsa_sparse_paged_attention` reads the 528-byte rows
`[K e4m3 (256) | V e4m3 (256) | 4 fp32 scales]` of `sparse_mqa_fp8_cache` in
place (its `kv_row_scales` argument) and can run on compute capability 8.x.
On SM80/SM86 it avoids the Triton `fp8e4nv` type. It takes the indexer's
request-relative token positions and maps them through the block table itself,
so neither the
bf16 prefill workspace nor the row-index conversion of the Triton path is
needed: decodes and prefills take the same call.

It returns no log-sum-exp, so decode context parallelism keeps the Triton path.

Numeric domain: the kernel starts each row's running maximum at a -1e20
sentinel, so a row whose valid scaled logits all lie below -1e20 gets no weight,
where the Triton path has no such sentinel; and it merges split partial results
through a float32 `max + log2(sum)` whose rounding grows with |logit| (about
6e-8 * |logit| on a split's relative weight, an estimate that is not a bound on
the output). Nothing in the model bounds the logits, so this path is opt-in
(`VLLM_USE_FLASHINFER_SPARSE_MQA=1`) and the default Triton path stays in use.
On platforms without FP8 support that path uses the integer soft-fp8 conversion.
"""

import functools
import inspect

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

# The kernel serves 1 to 16 query heads per KV head.
MAX_QUERY_HEADS = 16

# FlashInfer takes zero or 2**k scales and leaves K and V codes of a group whose
# scale is above 2**119 undefined: a code of 448 times 2**120 is past the bf16
# range. Capping the absolute maximum of a group at 448 * 2**119 (2.977e38) caps
# its scale at 2**119 and keeps every dequantized value finite; larger values
# saturate to +-448 codes. It only acts on values above 2.977e38, close to the
# bf16 maximum (3.39e38).
FP8_ROW_AMAX_CAP = 448.0 * 2.0**119

_HEAD_SIZE = 256
_K_END = _HEAD_SIZE
_V_END = 2 * _HEAD_SIZE


@functools.cache
def _flashinfer_fp8_row_attention():
    """`qsa_sparse_paged_attention` when this FlashInfer serves `kv_row_scales`
    on this GPU, else None."""
    if not (
        current_platform.is_cuda() and current_platform.is_device_capability_family(80)
    ):
        return None
    try:
        from flashinfer.sparse import qsa_sparse_paged_attention
    except ImportError:
        return None
    if "kv_row_scales" not in inspect.signature(qsa_sparse_paged_attention).parameters:
        return None
    return qsa_sparse_paged_attention


def uses_flashinfer_fp8_rows(num_heads: int, dcp_size: int) -> bool:
    """Whether the `fp8_ds_mla` sparse MQA runs on FlashInfer: on SM8x, when
    `VLLM_USE_FLASHINFER_SPARSE_MQA` is set, FlashInfer has `kv_row_scales`, the
    layer has at most `MAX_QUERY_HEADS` query heads, and the cache is not split
    by DCP (no LSE to combine). When it is set but the Triton path is used, the
    reason is logged."""
    if not (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(80)
        and envs.VLLM_USE_FLASHINFER_SPARSE_MQA
    ):
        return False
    if dcp_size != 1:
        reason = f"decode context parallelism ({dcp_size}) needs a log-sum-exp"
    elif num_heads > MAX_QUERY_HEADS:
        reason = f"{num_heads} query heads exceed the kernel's {MAX_QUERY_HEADS}"
    elif _flashinfer_fp8_row_attention() is None:
        reason = "this FlashInfer has no qsa_sparse_paged_attention(kv_row_scales)"
    else:
        logger.info_once("SPARSE_MQA fp8_ds_mla runs FlashInfer's SM8x kernel.")
        return True
    logger.warning_once(
        "VLLM_USE_FLASHINFER_SPARSE_MQA is set but SPARSE_MQA fp8_ds_mla uses "
        "the Triton path: %s.",
        reason,
    )
    return False


@triton.jit
def _append_span_kernel(
    topk_ptr,
    out_ptr,
    topk_stride,
    out_stride,
    NUM_TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    span = 0
    for start in tl.static_range(0, NUM_TOPK, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < NUM_TOPK
        index = tl.load(topk_ptr + row * topk_stride + cols, mask=mask, other=-1)
        tl.store(out_ptr + row * out_stride + cols, index, mask=mask)
        # One past the last valid slot: also right when a hole sits before it.
        span = tl.maximum(span, tl.max(tl.where(index >= 0, cols + 1, 0), axis=0))
    tl.store(out_ptr + row * out_stride + NUM_TOPK, span)


def selection_with_span(topk_indices: torch.Tensor) -> torch.Tensor:
    """The indexer's `[tokens, topk]` request-relative positions (-1 padded
    after the valid ones) with each row's span, one past its last valid slot, as
    an extra last column: FlashInfer's `logical_indices` `[tokens, topk + 1]`.
    FlashInfer skips a negative entry inside the span."""
    assert topk_indices.dtype == torch.int32 and topk_indices.stride(-1) == 1
    num_tokens, num_topk = topk_indices.shape
    out = torch.empty(
        num_tokens, num_topk + 1, dtype=torch.int32, device=topk_indices.device
    )
    if num_tokens:
        _append_span_kernel[(num_tokens,)](
            topk_indices,
            out,
            topk_indices.stride(0),
            out.stride(0),
            NUM_TOPK=num_topk,
            BLOCK=min(triton.next_power_of_2(num_topk), 1024),
        )
    return out


def fp8_row_views(
    kv_cache: torch.Tensor,  # uint8 [num_blocks, block_size, 528]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """K and V as e4m3fn `[num_blocks, block_size, 1, 256]` and the scales as
    fp32 `[num_blocks, block_size, 1, 4]` (`[K0, K1, V0, V1]`): strided views of
    the 528-byte rows, which FlashInfer reads in place."""
    k = kv_cache[..., :_K_END].view(torch.float8_e4m3fn).unsqueeze(2)
    v = kv_cache[..., _K_END:_V_END].view(torch.float8_e4m3fn).unsqueeze(2)
    scales = kv_cache[..., _V_END:].view(torch.float32).unsqueeze(2)
    return k, v, scales


def flashinfer_sparse_mqa_fp8_rows(
    query: torch.Tensor,  # bf16 [tokens, heads, 256]
    kv_cache: torch.Tensor,  # uint8 [num_blocks, block_size, 528]
    topk_indices: torch.Tensor,  # int32 [tokens, topk], -1 padded
    token_to_req: torch.Tensor,  # int32 [tokens]
    block_table: torch.Tensor,  # int32 [requests, blocks]
    sm_scale: float,
    output: torch.Tensor,  # bf16 [tokens, heads, 256]
) -> None:
    attention = _flashinfer_fp8_row_attention()
    assert attention is not None
    k, v, scales = fp8_row_views(kv_cache)
    attention(
        query,
        k,
        v,
        selection_with_span(topk_indices),
        block_table,
        token_to_req,
        False,  # use_prefill_config: no effect on the default backend
        output,
        sm_scale=sm_scale,
        kv_row_scales=scales,
        backend="default",
    )
