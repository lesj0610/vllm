# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Writer of the FP8 sparse MQA KV cache (`kv_cache_dtype="fp8_ds_mla"`).

Each token is stored as a 528-byte row
`[K e4m3 (256) | V e4m3 (256) | 4 fp32 scales]`,
with one power-of-two scale per 128 values.

Triton has no `fp8e4nv` type below compute capability 8.9 (SM80/SM86). There the
kernels (`SOFT_FP8=True`) move the e4m3fn codes through uint8 and convert with
integer bit operations (`quantize_e4m3fn_u8`, `dequantize_e4m3fn_u8`); both
match the PyTorch e4m3fn conversion bit for bit and allocate no extra tensors.
"""

import math

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

FP8_ROW_BYTES = 528
_HEAD_SIZE = 256
_GROUP = 128


def use_soft_fp8(force: bool | None = None) -> bool:
    """Whether the kernels convert e4m3fn with integer operations: Triton has
    no `fp8e4nv` below compute capability 8.9. `force` overrides the choice."""
    return not current_platform.supports_fp8() if force is None else force


@triton.jit
def quantize_e4m3fn_u8(y: tl.tensor) -> tl.tensor:
    """e4m3fn code (uint8) of the fp32 `y`, round-to-nearest-even, `|y| <= 448`.

    Same codes as the PyTorch e4m3fn conversion (the hardware `cvt.rn.satfinite`)
    for finite input in range (the sign of zero is kept), using no fp8 type.
    """
    bits = y.to(tl.int32, bitcast=True)
    mag = bits & 0x7FFFFFFF
    # Normal codes (|y| >= 2^-6): round the fp32 mantissa to 3 bits; a carry
    # moves into the exponent. Rebias the exponent by 127 - 7.
    normal = ((mag + 0x7FFFF + ((mag >> 20) & 1)) >> 20) - 960
    # Subnormal codes (|y| < 2^-6) are |y| * 2^9 rounded to an integer, which
    # the fp32 adder does when |y| is added to 2^14 (its ulp is 2^-9).
    subnormal = (mag.to(tl.float32, bitcast=True) + 16384.0).to(
        tl.int32, bitcast=True
    ) - 0x46800000
    code = tl.where(mag >= 0x3C800000, normal, subnormal)
    return (code | ((bits >> 24) & 0x80)).to(tl.uint8)


@triton.jit
def dequantize_e4m3fn_u8(code: tl.tensor) -> tl.tensor:
    """Exact fp32 value of the e4m3fn codes (uint8), NaN for `S.1111.111`.

    The 7 magnitude bits placed at fp16 bits 7..13 read as the fp16 number with
    the value divided by 2^8 (subnormals included).
    """
    b = code.to(tl.int32)
    half = (((b & 0x80) << 8) | ((b & 0x7F) << 7)).to(tl.int16)
    value = half.to(tl.float16, bitcast=True).to(tl.float32) * 256.0
    return tl.where((b & 0x7F) == 0x7F, float("nan"), value)


@triton.jit
def _write_fp8_rows_kernel(
    key_ptr: tl.tensor,
    value_ptr: tl.tensor,
    key_stride: tl.tensor,
    value_stride: tl.tensor,
    cache_ptr: tl.tensor,
    block_stride: tl.tensor,
    slot_mapping_ptr: tl.tensor,
    block_size: tl.tensor,
    amax_floor: tl.tensor,
    HEAD_SIZE: tl.constexpr,
    GROUP: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    SOFT_FP8: tl.constexpr,
    AMAX_CAP: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_mapping_ptr + token).to(tl.int64)
    if slot < 0:
        return
    row = (
        cache_ptr
        + (slot // block_size) * block_stride
        + (slot % block_size) * ROW_BYTES
    )
    scales = (row + 2 * HEAD_SIZE).to(tl.pointer_type(tl.float32))
    cols = tl.arange(0, GROUP)
    for part in tl.static_range(2):
        if part == 0:
            src = key_ptr + token * key_stride
        else:
            src = value_ptr + token * value_stride
        for group in tl.static_range(HEAD_SIZE // GROUP):
            x = tl.load(src + group * GROUP + cols).to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(x), axis=0), amax_floor.to(tl.float32))
            if AMAX_CAP is not None:
                amax = tl.minimum(amax, AMAX_CAP)
            scale = amax / 448.0
            tl.static_assert(scale.dtype == tl.float32)
            scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(
                tl.float32, bitcast=True
            )
            quant_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
            clamped = tl.clamp(x * quant_scale, -448.0, 448.0)
            if SOFT_FP8:
                code = quantize_e4m3fn_u8(clamped)
            else:
                code = clamped.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
            tl.store(row + part * HEAD_SIZE + group * GROUP + cols, code)
            tl.store(scales + part * (HEAD_SIZE // GROUP) + group, scale)


def write_fp8_rows(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    scale_floor: float = 0.0,
    soft_fp8: bool | None = None,
    amax_cap: float | None = None,
) -> None:
    """Quantize `key` and `value` ([tokens, 256], 16-bit) into 528-byte rows.

    `soft_fp8` forces the integer conversion (see `use_soft_fp8`). With
    `amax_cap`, a group's absolute maximum is capped there before its scale is
    taken, so the scale stays at or below `amax_cap / 448` rounded up to a power
    of two and larger values saturate to the +-448 codes. Without it the kernel
    is unchanged."""
    if not torch.compiler.is_compiling():
        assert math.isfinite(scale_floor) and scale_floor >= 0.0, (
            f"Expected finite non-negative scale_floor, got {scale_floor!r}"
        )
    assert cache.dtype == torch.uint8 and cache.shape[-1] == FP8_ROW_BYTES, (
        f"Expected uint8 rows of {FP8_ROW_BYTES} bytes, got {cache.dtype} "
        f"{list(cache.shape)}"
    )
    assert cache.stride(1) == FP8_ROW_BYTES and cache.stride(2) == 1, (
        f"Rows of a block must be contiguous, got strides {cache.stride()}"
    )
    assert key.shape[-1] == value.shape[-1] == _HEAD_SIZE, (
        f"Expected K and V of {_HEAD_SIZE} values, got {key.shape} and {value.shape}"
    )
    key, value = key.reshape(-1, _HEAD_SIZE), value.reshape(-1, _HEAD_SIZE)
    assert key.stride(-1) == 1 and value.stride(-1) == 1, (
        "K and V rows must be contiguous"
    )
    num_tokens = slot_mapping.shape[0]
    if num_tokens == 0:
        return
    _write_fp8_rows_kernel[(num_tokens,)](
        key,
        value,
        key.stride(0),
        value.stride(0),
        cache,
        cache.stride(0),
        slot_mapping,
        cache.shape[1],
        448.0 * float(scale_floor),
        HEAD_SIZE=_HEAD_SIZE,
        GROUP=_GROUP,
        ROW_BYTES=FP8_ROW_BYTES,
        SOFT_FP8=use_soft_fp8(soft_fp8),
        AMAX_CAP=amax_cap,
        num_warps=1,
    )
