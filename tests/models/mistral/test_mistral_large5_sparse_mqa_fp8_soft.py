# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`fp8_ds_mla` sparse MQA without the Triton `fp8e4nv` type (SM80/SM86).

The soft path moves e4m3fn codes through uint8 with integer operations. It runs
on any CUDA GPU, so these tests force it (`soft_fp8=True`) and compare it with
PyTorch's e4m3fn conversion; on compute capability >= 8.9 they also compare it
with the hardware path.
"""

import pytest
import torch

from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa_triton
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_fp8_cache import (
    FP8_ROW_BYTES,
    dequantize_e4m3fn_u8,
    quantize_e4m3fn_u8,
    write_fp8_rows,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA GPU"
)

HAS_HW_FP8 = torch.cuda.is_available() and current_platform.supports_fp8()
HEAD = 256
GROUP = 128


@triton.jit
def _dequantize_kernel(code_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    code = tl.load(code_ptr + offs, mask=mask, other=0)
    tl.store(out_ptr + offs, dequantize_e4m3fn_u8(code), mask=mask)


@triton.jit
def _quantize_kernel(y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, quantize_e4m3fn_u8(tl.clamp(y, -448.0, 448.0)), mask=mask)


def _dequantize(codes: torch.Tensor) -> torch.Tensor:
    out = torch.empty(codes.shape, dtype=torch.float32, device=codes.device)
    _dequantize_kernel[(triton.cdiv(codes.numel(), 1024),)](
        codes, out, codes.numel(), BLOCK=1024
    )
    return out


def _quantize(y: torch.Tensor) -> torch.Tensor:
    out = torch.empty(y.shape, dtype=torch.uint8, device=y.device)
    _quantize_kernel[(triton.cdiv(y.numel(), 1024),)](y, out, y.numel(), BLOCK=1024)
    return out


def _reference_codes(y: torch.Tensor) -> torch.Tensor:
    return y.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)


def test_dequantize_all_e4m3fn_codes_bit_exact():
    codes = torch.arange(256, dtype=torch.uint8, device="cuda")
    got = _dequantize(codes)
    ref = codes.view(torch.float8_e4m3fn).to(torch.float32)
    nan = ref.isnan()
    # S.1111.111 (0x7F and 0xFF) are the only NaN codes.
    assert nan.nonzero().flatten().tolist() == [0x7F, 0xFF]
    assert got.isnan().equal(nan)
    assert got[~nan].view(torch.int32).equal(ref[~nan].view(torch.int32))
    # The value is the same in bf16 (what the attention kernel multiplies).
    assert got[~nan].to(torch.bfloat16).equal(ref[~nan].to(torch.bfloat16))


def _tie_points() -> torch.Tensor:
    """Every e4m3fn midpoint and the fp32 neighbours of every code value."""
    codes = torch.arange(128, dtype=torch.uint8).view(torch.float8_e4m3fn)
    values = codes.to(torch.float64)[:127]  # drop the NaN code
    mids = (values[:-1] + values[1:]) / 2
    pts = torch.cat([values, mids]).to(torch.float32)
    bits = pts.view(torch.int32)
    pts = torch.cat([pts] + [(bits + d).view(torch.float32) for d in (-1, 1, -2, 2)])
    pts = torch.cat([pts, -pts])
    return pts[~pts.isnan()]  # the neighbours of +-0 include NaN bit patterns


def test_quantize_matches_torch_rounding():
    gen = torch.Generator().manual_seed(0)
    all_fp16 = (
        torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.float16)
    )
    all_fp16 = all_fp16[all_fp16.isfinite()].to(torch.float32)
    all_bf16 = (
        torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    )
    all_bf16 = all_bf16[all_bf16.isfinite()].to(torch.float32)
    # Random fp32 with log-uniform magnitude from the underflow to the overflow
    # range, plus fully random mantissas.
    exp = torch.empty(1 << 22).uniform_(-14.0, 10.0, generator=gen)
    rand = torch.exp2(exp) * (torch.randint(0, 2, (1 << 22,), generator=gen) * 2 - 1)
    zeros = torch.tensor([0.0, -0.0, 1e-30, -1e-30, 1e-45, -1e-45, 448.0, -448.0])
    big = torch.tensor([449.0, 464.0, 1e30, -1e30, float("inf"), float("-inf")])
    y = torch.cat([all_fp16, all_bf16, _tie_points(), rand, zeros, big]).cuda()
    got = _quantize(y)
    ref = _reference_codes(y)
    bad = (got != ref).nonzero().flatten()
    assert bad.numel() == 0, (
        f"{bad.numel()} mismatches, e.g. y={y[bad[:5]].tolist()} "
        f"got={got[bad[:5]].tolist()} ref={ref[bad[:5]].tolist()}"
    )


def _reference_rows(
    key: torch.Tensor, value: torch.Tensor, scale_floor: float
) -> torch.Tensor:
    """528-byte rows by the formulas of `_write_fp8_rows_kernel` in PyTorch."""
    num_tokens = key.shape[0]
    rows = torch.empty(
        (num_tokens, FP8_ROW_BYTES), dtype=torch.uint8, device=key.device
    )
    floor = torch.tensor(448.0 * scale_floor, dtype=torch.float32, device=key.device)
    scales = []
    for part, x in enumerate((key, value)):
        x = x.float().view(num_tokens, HEAD // GROUP, GROUP)
        amax = torch.maximum(x.abs().amax(dim=-1), floor)
        scale = amax / 448.0
        scale = ((scale.view(torch.int32) + 0x7FFFFF) & 0x7F800000).view(torch.float32)
        quant_scale = torch.where(scale == 0, 0.0, 1.0 / scale)
        codes = _reference_codes(x * quant_scale[..., None])
        rows[:, part * HEAD : (part + 1) * HEAD] = codes.view(num_tokens, HEAD)
        scales.append(scale)
    rows[:, 2 * HEAD :] = torch.cat(scales, dim=-1).contiguous().view(torch.uint8)
    return rows


@pytest.fixture(params=[True, False], ids=["soft", "hw"])
def soft(request) -> bool:
    if not request.param and not HAS_HW_FP8:
        pytest.skip("hardware fp8e4nv needs compute capability >= 8.9")
    return request.param


def _kv_inputs(num_tokens: int, seed: int, scale: float = 1.0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    key = torch.randn(num_tokens, HEAD, generator=gen, device="cuda") * scale
    value = torch.randn(num_tokens, HEAD, generator=gen, device="cuda") * scale
    # Wide dynamic range inside a group, and a few exact powers of two.
    key[:, ::7] *= 37.0
    value[:, 3::11] *= 0.003
    key[0, :GROUP] = 0.0
    value[1, :] = 448.0
    key[2, 5] = -448.0 * 2.0**-10
    return key.to(torch.bfloat16), value.to(torch.bfloat16)


@pytest.mark.parametrize("scale_floor", [0.0, 1e-3])
def test_write_fp8_rows_matches_reference(soft, scale_floor):
    num_blocks, block_size, num_tokens = 6, 64, 200
    key, value = _kv_inputs(num_tokens, seed=1)
    cache = torch.full(
        (num_blocks, block_size, FP8_ROW_BYTES), 0xA5, dtype=torch.uint8, device="cuda"
    )
    slots = torch.randperm(num_blocks * block_size, device="cuda")[:num_tokens]
    slots = slots.to(torch.int64)
    slots[7] = -1  # padding token: nothing is written
    write_fp8_rows(key, value, cache, slots, scale_floor=scale_floor, soft_fp8=soft)
    ref_rows = _reference_rows(key, value, scale_floor)
    flat = cache.view(-1, FP8_ROW_BYTES)
    written = slots >= 0
    assert flat[slots[written]].equal(ref_rows[written])
    untouched = torch.ones(flat.shape[0], dtype=torch.bool, device="cuda")
    untouched[slots[written]] = False
    assert (flat[untouched] == 0xA5).all()


def test_write_fp8_rows_hw_equals_soft():
    if not HAS_HW_FP8:
        pytest.skip("hardware fp8e4nv needs compute capability >= 8.9")
    key, value = _kv_inputs(256, seed=2)
    slots = torch.arange(256, device="cuda", dtype=torch.int64)
    caches = []
    for soft in (True, False):
        cache = torch.zeros((4, 64, FP8_ROW_BYTES), dtype=torch.uint8, device="cuda")
        write_fp8_rows(key, value, cache, slots, soft_fp8=soft)
        caches.append(cache)
    assert caches[0].equal(caches[1])


def test_write_fp8_rows_cuda_graph(soft):
    num_tokens = 96
    key, value = _kv_inputs(num_tokens, seed=3)
    slots = torch.arange(num_tokens, device="cuda", dtype=torch.int64)
    eager = torch.zeros((2, 64, FP8_ROW_BYTES), dtype=torch.uint8, device="cuda")
    write_fp8_rows(key, value, eager, slots, soft_fp8=soft)
    cache = torch.zeros_like(eager)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):  # compile and warm up outside the capture
        write_fp8_rows(key, value, cache, slots, soft_fp8=soft)
    torch.cuda.current_stream().wait_stream(stream)
    cache.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        write_fp8_rows(key, value, cache, slots, soft_fp8=soft)
    graph.replay()
    torch.accelerator.synchronize()
    assert cache.equal(eager)
    # Replay with new inputs: the graph reads the captured tensors.
    key.copy_(torch.flip(key, dims=[0]))
    value.copy_(torch.flip(value, dims=[0]))
    cache.zero_()
    graph.replay()
    eager.zero_()
    write_fp8_rows(key, value, eager, slots, soft_fp8=soft)
    torch.accelerator.synchronize()
    assert cache.equal(eager)


def _dequantized_rows(rows: torch.Tensor) -> torch.Tensor:
    """bf16 `[K | V]` of 528-byte rows, by PyTorch."""
    n = rows.shape[0]
    vals = rows[:, : 2 * HEAD].contiguous().view(torch.float8_e4m3fn).float()
    scales = rows[:, 2 * HEAD :].contiguous().view(torch.float32)
    return (vals.view(n, 4, GROUP) * scales[..., None]).view(n, 2 * HEAD)


def _make_cache(num_rows: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """`(kv [S, 1, 528] uint8, dequantized [S, 512] float32)` written by the
    reference quantizer."""
    key, value = _kv_inputs(num_rows, seed=seed)
    rows = _reference_rows(key, value, 0.0)
    return rows.unsqueeze(1), _dequantized_rows(rows)


def _indices(num_q: int, num_rows: int, topk: int, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    idx = torch.stack(
        [
            torch.randperm(num_rows, generator=gen, device="cuda")[:topk]
            for _ in range(num_q)
        ]
    ).to(torch.int32)
    lengths = torch.randint(
        1, topk + 1, (num_q,), generator=gen, device="cuda", dtype=torch.int32
    )
    lengths[0] = topk
    if num_q > 1:
        lengths[1] = 0
    # -1 padding and out-of-range entries inside the valid length: masked.
    idx[:, 5] = -1
    idx[:, 9] = num_rows + 3
    return idx.unsqueeze(1).contiguous(), lengths


def _reference_attention(q, kv_deq, indices, lengths, sm_scale):
    num_q, num_heads, _ = q.shape
    num_rows = kv_deq.shape[0]
    out = torch.zeros(num_q, num_heads, HEAD, dtype=torch.float32, device=q.device)
    lse = torch.full((num_q, num_heads), float("inf"), device=q.device)
    for t in range(num_q):
        idx = indices[t, 0, : int(lengths[t])].long()
        idx = idx[(idx >= 0) & (idx < num_rows)]
        if idx.numel() == 0:
            continue
        k, v = kv_deq[idx, :HEAD], kv_deq[idx, HEAD:]
        logits = (q[t].float() @ k.T) * sm_scale
        lse[t] = torch.logsumexp(logits, dim=-1)
        out[t] = torch.softmax(logits, dim=-1) @ v
    return out, lse


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


@pytest.mark.parametrize("num_q", [1, 4, 33])
@pytest.mark.parametrize("num_splits", [None, 1, 4])
def test_sparse_mqa_fp8_fwd_matches_reference(soft, num_q, num_splits):
    num_rows, topk, num_heads = 4096, 2048, 16
    kv, kv_deq = _make_cache(num_rows, seed=10)
    gen = torch.Generator(device="cuda").manual_seed(11)
    q = torch.randn(num_q, num_heads, HEAD, generator=gen, device="cuda").to(
        torch.bfloat16
    )
    indices, lengths = _indices(num_q, num_rows, topk, seed=12)
    sm_scale = HEAD**-0.5
    out, _, lse = sparse_mqa_triton.triton_sparse_mqa_fp8_fwd(
        q, kv, indices, sm_scale, None, lengths, None, num_splits, soft_fp8=soft
    )
    ref_out, ref_lse = _reference_attention(q, kv_deq, indices, lengths, sm_scale)
    assert not out.isnan().any()
    assert _rel_l2(out, ref_out) < 3e-3
    finite = ref_lse.isfinite()
    assert (lse[finite] - ref_lse[finite]).abs().max() < 1e-3
    assert (lse[~finite] == float("inf")).all()
    # bf16 KV with the dequantized values: the same arithmetic up to the order
    # of the power-of-two scale and the bf16 rounding of p.
    kv_bf16 = kv_deq.to(torch.bfloat16).unsqueeze(1)
    assert kv_bf16.float().equal(kv_deq.unsqueeze(1)), "scale must be exact in bf16"
    bf16_out, _, bf16_lse = sparse_mqa_triton.triton_sparse_mqa_fwd(
        q, kv_bf16, indices, sm_scale, None, lengths, None, num_splits
    )
    assert _rel_l2(out, bf16_out) < 1e-3
    assert (lse[finite] - bf16_lse[finite]).abs().max() < 1e-3


def test_sparse_mqa_fp8_gather_matches_dequantization(soft):
    num_rows = 1000
    kv, kv_deq = _make_cache(num_rows, seed=20)
    rows = torch.randint(-3, num_rows + 5, (777,), dtype=torch.int32, device="cuda")
    out = sparse_mqa_triton.triton_sparse_mqa_fp8_gather_bf16(kv, rows, soft_fp8=soft)
    valid = (rows >= 0) & (rows < num_rows)
    ref = torch.zeros(rows.shape[0], 2 * HEAD, dtype=torch.bfloat16, device="cuda")
    ref[valid] = kv_deq[rows[valid].long()].to(torch.bfloat16)
    assert out.view(-1, 2 * HEAD).view(torch.int16).equal(ref.view(torch.int16))


def test_default_selects_platform_path():
    """Without `soft_fp8` the kernels follow `supports_fp8()`."""
    soft = not current_platform.supports_fp8()
    key, value = _kv_inputs(64, seed=4)
    slots = torch.arange(64, device="cuda", dtype=torch.int64)
    default = torch.zeros((1, 64, FP8_ROW_BYTES), dtype=torch.uint8, device="cuda")
    explicit = torch.zeros_like(default)
    write_fp8_rows(key, value, default, slots)
    write_fp8_rows(key, value, explicit, slots, soft_fp8=soft)
    assert default.equal(explicit)
    kv = default.view(-1, 1, FP8_ROW_BYTES)
    rows = torch.arange(64, dtype=torch.int32, device="cuda")
    got = sparse_mqa_triton.triton_sparse_mqa_fp8_gather_bf16(kv, rows)
    ref = sparse_mqa_triton.triton_sparse_mqa_fp8_gather_bf16(kv, rows, soft_fp8=soft)
    assert got.view(torch.int16).equal(ref.view(torch.int16))
