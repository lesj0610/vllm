# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`fp8_ds_mla` sparse MQA through FlashInfer's SM8x kernel.

The cache is written by the production writer (`write_fp8_rows`), the selection
is the indexer's layout (request-relative positions, -1 padded), and the result
is compared with the Triton soft-fp8 path on the same rows and with an fp32
reference built from the dequantized cache.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.models.mistral.mistral5.nvidia import (
    sparse_mqa as sparse_mqa_module,
)
from vllm.models.mistral.mistral5.nvidia import (
    sparse_mqa_flashinfer as sparse_mqa_fi,
)
from vllm.models.mistral.mistral5.nvidia import sparse_mqa_triton
from vllm.models.mistral.mistral5.nvidia.sparse_mqa_fp8_cache import (
    FP8_ROW_BYTES,
    write_fp8_rows,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA GPU"
)

needs_flashinfer = pytest.mark.skipif(
    not torch.cuda.is_available()
    or sparse_mqa_fi._flashinfer_fp8_row_attention() is None,
    reason="needs an SM8x GPU and a FlashInfer with kv_row_scales",
)

HEAD = 256
GROUP = 128
TOPK = 2048
BLOCK_SIZE = 64


def _write_cache(
    num_blocks: int,
    seed: int,
    amax_cap: float | None = None,
    key_scale: float = 1.0,
    value_scale: float = 1.0,
):
    """`[num_blocks, block_size, 528]` rows written by the production writer."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    num_tokens = num_blocks * BLOCK_SIZE
    key = torch.randn(num_tokens, HEAD, generator=gen, device="cuda")
    value = torch.randn(num_tokens, HEAD, generator=gen, device="cuda")
    key[:, ::7] *= 37.0  # wide dynamic range inside a scale group
    value[:, 3::11] *= 0.003
    key *= key_scale
    value *= value_scale
    key[0, :GROUP] = 0.0
    value[1, :] = 448.0
    cache = torch.zeros(
        num_blocks, BLOCK_SIZE, FP8_ROW_BYTES, dtype=torch.uint8, device="cuda"
    )
    slots = torch.arange(num_tokens, device="cuda", dtype=torch.int64)
    write_fp8_rows(
        key.to(torch.bfloat16),
        value.to(torch.bfloat16),
        cache,
        slots,
        soft_fp8=True,
        amax_cap=amax_cap,
    )
    return cache


def _dequantize(cache: torch.Tensor) -> torch.Tensor:
    """fp32 `[num_blocks * block_size, 512]` K | V of the rows, by PyTorch."""
    rows = cache.reshape(-1, FP8_ROW_BYTES)
    n = rows.shape[0]
    codes = rows[:, : 2 * HEAD].contiguous().view(torch.float8_e4m3fn).float()
    scales = rows[:, 2 * HEAD :].contiguous().view(torch.float32)
    return (codes.view(n, 4, GROUP) * scales[..., None]).view(n, 2 * HEAD)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


class _Batch:
    """Requests with scattered physical blocks, the indexer's selection for
    every query token, and the same selection as global cache rows."""

    def __init__(self, seq_lens, query_lens, num_blocks, seed, shuffle=False):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        max_blocks = max((s + BLOCK_SIZE - 1) // BLOCK_SIZE for s in seq_lens)
        pool = torch.randperm(num_blocks, generator=gen, device="cuda")
        self.block_table = torch.zeros(
            len(seq_lens), max_blocks, dtype=torch.int32, device="cuda"
        )
        next_block = 0
        for r, s in enumerate(seq_lens):
            n = (s + BLOCK_SIZE - 1) // BLOCK_SIZE
            self.block_table[r, :n] = pool[next_block : next_block + n].to(torch.int32)
            next_block += n
        assert next_block <= num_blocks
        token_to_req, selections, lengths = [], [], []
        for r, (s, q) in enumerate(zip(seq_lens, query_lens)):
            for i in range(q):
                visible = s - q + i + 1  # causal: the query sees `visible` tokens
                n = min(visible, TOPK)
                pos = torch.randperm(visible, generator=gen, device="cuda")[:n]
                if not shuffle:
                    pos = pos.sort().values
                row = torch.full((TOPK,), -1, dtype=torch.int32, device="cuda")
                row[:n] = pos.to(torch.int32)
                token_to_req.append(r)
                selections.append(row)
                lengths.append(n)
        self.token_to_req = torch.tensor(token_to_req, dtype=torch.int32, device="cuda")
        self.topk = torch.stack(selections)
        self.lengths = torch.tensor(lengths, dtype=torch.int32, device="cuda")

    def global_rows(self) -> torch.Tensor:
        """The selection as rows of the flattened cache (-1 where padded)."""
        pos = self.topk.long()
        req = self.token_to_req.long()[:, None].expand_as(pos)
        block = self.block_table.long()[req, (pos.clamp_min(0) // BLOCK_SIZE)]
        rows = block * BLOCK_SIZE + pos % BLOCK_SIZE
        return torch.where(pos >= 0, rows, -1).to(torch.int32)


def _reference(q, kv_deq, rows, sm_scale):
    num_q, num_heads, _ = q.shape
    out = torch.zeros(num_q, num_heads, HEAD, dtype=torch.float32, device=q.device)
    for t in range(num_q):
        idx = rows[t][rows[t] >= 0].long()
        k, v = kv_deq[idx, :HEAD], kv_deq[idx, HEAD:]
        logits = (q[t].float() @ k.T) * sm_scale
        out[t] = torch.softmax(logits, dim=-1) @ v
    return out


def test_selection_with_span():
    gen = torch.Generator(device="cuda").manual_seed(0)
    num_tokens = 37
    counts = torch.randint(0, TOPK + 1, (num_tokens,), generator=gen, device="cuda")
    counts[0], counts[1] = 0, TOPK
    base = torch.full((num_tokens, TOPK), -1, dtype=torch.int32, device="cuda")
    for t in range(num_tokens):
        n = int(counts[t])
        base[t, :n] = torch.randperm(10_000, generator=gen, device="cuda")[:n].int()
    # A row stride wider than the row, like a view into a larger buffer.
    wide = torch.zeros(num_tokens, TOPK + 24, dtype=torch.int32, device="cuda")
    wide[:, :TOPK] = base
    for topk in (base, wide[:, :TOPK]):
        out = sparse_mqa_fi.selection_with_span(topk)
        assert out.shape == (num_tokens, TOPK + 1) and out.dtype == torch.int32
        assert out[:, :TOPK].equal(base)
        assert out[:, TOPK].equal(counts.int())
    empty = sparse_mqa_fi.selection_with_span(base[:0])
    assert empty.shape == (0, TOPK + 1)

    # Holes inside the valid prefix: the span ends after the last valid slot.
    holed = base.clone()
    holed[2:, 0] = -1
    holed[3:, 5:9] = -1
    out = sparse_mqa_fi.selection_with_span(holed)
    slots = torch.arange(1, TOPK + 1, dtype=torch.int32, device="cuda")
    assert out[:, :TOPK].equal(holed)
    assert out[:, TOPK].equal((torch.where(holed >= 0, slots, 0)).amax(dim=1))


def test_fp8_row_views_alias_the_cache():
    cache = _write_cache(num_blocks=5, seed=1)
    kv_cache = cache.unsqueeze(1)[:, 0]  # `kv_cache[:, 0]` of the vLLM layout
    k, v, scales = sparse_mqa_fi.fp8_row_views(kv_cache)
    assert k.shape == v.shape == (5, BLOCK_SIZE, 1, HEAD)
    assert scales.shape == (5, BLOCK_SIZE, 1, 4)
    assert k.data_ptr() == cache.data_ptr()
    deq = _dequantize(cache)
    flat = lambda x: x.reshape(-1, x.shape[-1])  # noqa: E731
    assert (
        (flat(k).float().view(-1, 2, GROUP) * flat(scales)[:, :2, None])
        .view(-1, HEAD)
        .equal(deq[:, :HEAD])
    )
    assert (
        (flat(v).float().view(-1, 2, GROUP) * flat(scales)[:, 2:, None])
        .view(-1, HEAD)
        .equal(deq[:, HEAD:])
    )


def test_writer_amax_cap():
    cap = sparse_mqa_fi.FP8_ROW_AMAX_CAP
    num_tokens = 8
    key = torch.full((num_tokens, HEAD), 1.0, device="cuda")
    value = torch.full((num_tokens, HEAD), -1.0, device="cuda")
    key[0, :GROUP] = 3.3e38  # past the cap, below the bf16 maximum
    value[1, GROUP:] = -3.3e38
    key[2, 0] = 2.0e38  # below the cap
    key, value = key.to(torch.bfloat16), value.to(torch.bfloat16)
    slots = torch.arange(num_tokens, device="cuda", dtype=torch.int64)
    capped = torch.zeros((1, 64, FP8_ROW_BYTES), dtype=torch.uint8, device="cuda")
    plain = torch.zeros_like(capped)
    write_fp8_rows(key, value, capped, slots, soft_fp8=True, amax_cap=cap)
    write_fp8_rows(key, value, plain, slots, soft_fp8=True)
    scales = capped.view(-1, FP8_ROW_BYTES)[:num_tokens, 512:].contiguous()
    scales = scales.view(torch.float32)
    assert scales.max().item() == 2.0**119
    assert scales[0, 0].item() == 2.0**119 and scales[1, 3].item() == 2.0**119
    deq = _dequantize(capped)[:num_tokens]
    assert deq.isfinite().all()
    # Saturated, not wrapped: 3.3e38 -> 448 * 2**119.
    assert deq[0, 0].item() == 448.0 * 2.0**119
    assert deq[1, HEAD + GROUP].item() == -448.0 * 2.0**119
    # Below the cap nothing changes.
    untouched = torch.ones(num_tokens, dtype=torch.bool)
    untouched[:2] = False
    assert capped.view(-1, FP8_ROW_BYTES)[:num_tokens][untouched.cuda()].equal(
        plain.view(-1, FP8_ROW_BYTES)[:num_tokens][untouched.cuda()]
    )
    # Without the cap the scale of the first group is 2**120.
    assert plain.view(-1, FP8_ROW_BYTES)[0, 512:520].view(torch.float32)[0] == 2.0**120


@needs_flashinfer
@pytest.mark.parametrize("num_heads", [16, 8])
@pytest.mark.parametrize(
    "seq_lens,query_lens",
    [
        ([3000, 500, 1, 2100], [1, 1, 1, 1]),  # decode
        ([3000, 700], [37, 20]),  # prefill chunks
        ([2500, 1, 64], [5, 1, 3]),  # mixed, short contexts
    ],
    ids=["decode", "prefill", "mixed"],
)
@pytest.mark.parametrize("shuffle", [False, True], ids=["sorted", "shuffled"])
def test_matches_triton_and_reference(num_heads, seq_lens, query_lens, shuffle):
    num_blocks = 256
    cache = _write_cache(num_blocks, seed=2)
    batch = _Batch(seq_lens, query_lens, num_blocks, seed=3, shuffle=shuffle)
    num_tokens = batch.topk.shape[0]
    gen = torch.Generator(device="cuda").manual_seed(4)
    q = torch.randn(num_tokens, num_heads, HEAD, generator=gen, device="cuda")
    q = q.to(torch.bfloat16)
    sm_scale = HEAD**-0.5

    out = torch.empty_like(q)
    sparse_mqa_fi.flashinfer_sparse_mqa_fp8_rows(
        q,
        cache,
        batch.topk,
        batch.token_to_req,
        batch.block_table,
        sm_scale,
        out,
    )
    rows = batch.global_rows()
    ref = _reference(q, _dequantize(cache), rows, sm_scale)
    kv = cache.view(-1, 1, FP8_ROW_BYTES)
    triton_out, _, _ = sparse_mqa_triton.triton_sparse_mqa_fp8_fwd(
        q, kv, rows.unsqueeze(1), sm_scale, None, batch.lengths, soft_fp8=True
    )
    assert not out.isnan().any()
    assert _rel_l2(out, ref) < 3e-3
    assert _rel_l2(out, triton_out) < 3e-3


@needs_flashinfer
def test_single_token_empty_and_holed_rows():
    """Rows the softmax must not be thrown by: one valid token (the output is
    that token's V), none (zero output) and holes inside the valid prefix."""
    num_blocks = 64
    cache = _write_cache(num_blocks, seed=8)
    batch = _Batch([1500, 900, 40, 600], [1, 1, 1, 1], num_blocks, seed=9)
    batch.topk[0, 1:] = -1
    batch.topk[1, :] = -1
    batch.topk[2, 3:20] = -1
    batch.topk[3, 0] = -1
    batch.topk[3, 100:130] = -1
    num_tokens = batch.topk.shape[0]
    gen = torch.Generator(device="cuda").manual_seed(10)
    q = torch.randn(num_tokens, 16, HEAD, generator=gen, device="cuda")
    q = q.to(torch.bfloat16)
    sm_scale = HEAD**-0.5

    out = torch.full_like(q, 7.0)  # every element must be overwritten
    sparse_mqa_fi.flashinfer_sparse_mqa_fp8_rows(
        q,
        cache,
        batch.topk,
        batch.token_to_req,
        batch.block_table,
        sm_scale,
        out,
    )
    rows = batch.global_rows()
    kv_deq = _dequantize(cache)
    ref = _reference(q, kv_deq, rows, sm_scale)
    assert not out.isnan().any()
    assert out[1].abs().max().item() == 0.0
    only = int(rows[0, 0])
    for head in range(16):
        assert _rel_l2(out[0, head], kv_deq[only, HEAD:]) < 4e-3
    for t in range(num_tokens):
        assert _rel_l2(out[t], ref[t]) < 3e-3


@needs_flashinfer
def test_noncontiguous_query_and_topk_views():
    """The model's query, the indexer's buffer and the KV cache are views of
    larger tensors: row strides wider than the data."""
    num_blocks = 64
    cache = _write_cache(num_blocks, seed=5)
    batch = _Batch([1500, 300], [4, 1], num_blocks, seed=6)
    num_tokens = batch.topk.shape[0]
    gen = torch.Generator(device="cuda").manual_seed(7)
    # A fused projection's output: the query heads, then other columns.
    fused = torch.randn(num_tokens + 3, 16 * HEAD + 512, generator=gen, device="cuda")
    q = fused.to(torch.bfloat16)[:num_tokens, : 16 * HEAD].unflatten(1, (16, HEAD))
    assert not q.is_contiguous() and q.stride(-1) == 1
    wide_topk = torch.full((num_tokens + 3, TOPK + 16), -1, dtype=torch.int32)
    wide_topk = wide_topk.cuda()
    wide_topk[:num_tokens, :TOPK] = batch.topk
    # Blocks further apart than one page, as in a layout shared with other caches.
    page_bytes = BLOCK_SIZE * FP8_ROW_BYTES
    padded = torch.zeros(
        num_blocks, page_bytes + 2 * FP8_ROW_BYTES, dtype=torch.uint8, device="cuda"
    )
    strided = padded[:, :page_bytes].view(num_blocks, BLOCK_SIZE, FP8_ROW_BYTES)
    strided.copy_(cache)
    assert strided.stride(0) == page_bytes + 2 * FP8_ROW_BYTES
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    sparse_mqa_fi.flashinfer_sparse_mqa_fp8_rows(
        q,
        strided,
        wide_topk[:num_tokens, :TOPK],
        batch.token_to_req,
        batch.block_table,
        HEAD**-0.5,
        out,
    )
    ref = _reference(q, _dequantize(cache), batch.global_rows(), HEAD**-0.5)
    assert _rel_l2(out, ref) < 3e-3


@needs_flashinfer
def test_cuda_graph_replay():
    num_blocks = 64
    cache = _write_cache(num_blocks, seed=8)
    batch = _Batch([1800, 900, 40], [1, 1, 1], num_blocks, seed=9)
    num_tokens = batch.topk.shape[0]
    gen = torch.Generator(device="cuda").manual_seed(10)
    q = torch.randn(num_tokens, 16, HEAD, generator=gen, device="cuda")
    q = q.to(torch.bfloat16)
    out = torch.zeros_like(q)

    def run():
        sparse_mqa_fi.flashinfer_sparse_mqa_fp8_rows(
            q,
            cache,
            batch.topk,
            batch.token_to_req,
            batch.block_table,
            HEAD**-0.5,
            out,
        )

    run()  # compile and warm up outside the capture
    eager = out.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    out.zero_()
    graph.replay()
    torch.accelerator.synchronize()
    assert out.equal(eager)
    # Replay after the inputs change in place: the graph reads the captured
    # tensors, and the valid counts follow the new selection.
    q.copy_(torch.flip(q, dims=[0]))
    batch.topk[:, 100:] = -1
    out.zero_()
    graph.replay()
    expected = torch.zeros_like(q)
    sparse_mqa_fi.flashinfer_sparse_mqa_fp8_rows(
        q,
        cache,
        batch.topk,
        batch.token_to_req,
        batch.block_table,
        HEAD**-0.5,
        expected,
    )
    torch.accelerator.synchronize()
    assert out.equal(expected)
    assert not out.equal(eager)


@needs_flashinfer
def test_large_magnitude_values():
    """K near 1e3 and V near 1e4 (scales up to 2**6 and 2**5): logits, softmax
    and the PV accumulation stay finite and track the reference."""
    cap = sparse_mqa_fi.FP8_ROW_AMAX_CAP
    num_blocks = 16
    cache = _write_cache(
        num_blocks, seed=11, amax_cap=cap, key_scale=1e3, value_scale=1e4
    )
    batch = _Batch([700, 40], [1, 1], num_blocks, seed=12)
    gen = torch.Generator(device="cuda").manual_seed(13)
    q = torch.randn(2, 16, HEAD, generator=gen, device="cuda").to(torch.bfloat16) * 0.1
    out = torch.empty_like(q)
    sparse_mqa_fi.flashinfer_sparse_mqa_fp8_rows(
        q, cache, batch.topk, batch.token_to_req, batch.block_table, HEAD**-0.5, out
    )
    ref = _reference(q, _dequantize(cache), batch.global_rows(), HEAD**-0.5)
    assert out.isfinite().all()
    assert _rel_l2(out, ref) < 3e-3


def test_flashinfer_is_opt_in(monkeypatch):
    """Without `VLLM_USE_FLASHINFER_SPARSE_MQA` the Triton path is kept; with it,
    DCP splits the cache and more than 16 query heads exceed the kernel, so
    neither selects FlashInfer, whatever the GPU."""
    monkeypatch.delenv("VLLM_USE_FLASHINFER_SPARSE_MQA", raising=False)
    assert not sparse_mqa_fi.uses_flashinfer_fp8_rows(num_heads=16, dcp_size=1)
    monkeypatch.setenv("VLLM_USE_FLASHINFER_SPARSE_MQA", "1")
    assert not sparse_mqa_fi.uses_flashinfer_fp8_rows(num_heads=16, dcp_size=2)
    assert not sparse_mqa_fi.uses_flashinfer_fp8_rows(num_heads=32, dcp_size=1)
    assert not sparse_mqa_fi.uses_flashinfer_fp8_rows(num_heads=64, dcp_size=1)


@needs_flashinfer
def test_opt_in_selects_flashinfer(monkeypatch):
    monkeypatch.setenv("VLLM_USE_FLASHINFER_SPARSE_MQA", "1")
    assert sparse_mqa_fi.uses_flashinfer_fp8_rows(num_heads=16, dcp_size=1)
    assert sparse_mqa_fi.uses_flashinfer_fp8_rows(num_heads=8, dcp_size=1)
    monkeypatch.setenv("VLLM_USE_FLASHINFER_SPARSE_MQA", "0")
    assert not sparse_mqa_fi.uses_flashinfer_fp8_rows(num_heads=16, dcp_size=1)


@needs_flashinfer
def test_impl_writes_and_attends_through_flashinfer(monkeypatch):
    """`SparseMQAImpl` on an `fp8_ds_mla` cache: the writer applies the amax cap
    and `forward` takes the FlashInfer call with the load-time sizing reservation."""
    monkeypatch.setenv("VLLM_USE_FLASHINFER_SPARSE_MQA", "1")
    text_config = SimpleNamespace(dsa_fp8_kv_cache_scale_floor=0.0)
    vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(sparse_mla_prefill_workspace_factor=1),
        model_config=SimpleNamespace(hf_text_config=text_config, max_model_len=1024),
    )
    workspace_manager = SimpleNamespace(get_simultaneous=Mock())
    monkeypatch.setattr(
        sparse_mqa_module, "get_current_vllm_config", lambda: vllm_config
    )
    monkeypatch.setattr(
        sparse_mqa_module, "current_workspace_manager", lambda: workspace_manager
    )
    impl = sparse_mqa_module.SparseMQAImpl(
        num_heads=16,
        head_size=HEAD,
        scale=HEAD**-0.5,
        num_kv_heads=1,
        kv_cache_dtype="fp8_ds_mla",
    )
    assert impl.uses_flashinfer_rows
    assert impl.fp8_amax_cap == sparse_mqa_fi.FP8_ROW_AMAX_CAP
    assert impl.workspace_spec == ((1024, 1, 2 * HEAD), torch.bfloat16)
    workspace_manager.get_simultaneous.assert_called_once_with(impl.workspace_spec)

    num_blocks, seq_lens, query_lens = 64, [900, 300, 2000], [1, 1, 3]
    batch = _Batch(seq_lens, query_lens, num_blocks, seed=14)
    # The tokens written this step are the last `query_len` of each request.
    slots = []
    for r, (s, q) in enumerate(zip(seq_lens, query_lens)):
        for pos in range(s - q, s):
            block = int(batch.block_table[r, pos // BLOCK_SIZE])
            slots.append(block * BLOCK_SIZE + pos % BLOCK_SIZE)
    num_tokens = len(slots)
    gen = torch.Generator(device="cuda").manual_seed(15)
    key = torch.randn(num_tokens, HEAD, generator=gen, device="cuda")
    value = torch.randn(num_tokens, HEAD, generator=gen, device="cuda")
    # One more row, in a block no request uses, holds a key past the cap: the
    # writer saturates it instead of overflowing, and no query reads it.
    used = {
        int(batch.block_table[r, i])
        for r, s in enumerate(seq_lens)
        for i in range((s + BLOCK_SIZE - 1) // BLOCK_SIZE)
    }
    spare_slot = next(b for b in range(num_blocks) if b not in used) * BLOCK_SIZE
    huge_key = torch.ones(1, HEAD, device="cuda")
    huge_key[0, :GROUP] = 3.3e38
    key = torch.cat([key, huge_key]).to(torch.bfloat16)
    value = torch.cat([value, torch.ones(1, HEAD, device="cuda")]).to(torch.bfloat16)
    kv_cache = torch.zeros(
        num_blocks, 1, BLOCK_SIZE, FP8_ROW_BYTES, dtype=torch.uint8, device="cuda"
    )
    # The rest of the context was written by earlier steps.
    kv_cache[:] = _write_cache(num_blocks, seed=16).unsqueeze(1)
    layer = SimpleNamespace()
    slot_idx = torch.tensor(slots + [spare_slot], device="cuda")
    impl.do_kv_cache_update(layer, key, value, kv_cache, slot_idx)
    deq = _dequantize(kv_cache[:, 0])
    assert deq.isfinite().all()
    assert deq[spare_slot, 0].item() == 448.0 * 2.0**119
    slot_idx = slot_idx[:num_tokens]
    key, value = key[:num_tokens], value[:num_tokens]

    padded = num_tokens + 5  # the model's buffers are longer than the step
    layer.topk_indices_buffer = torch.full(
        (padded, TOPK), -1, dtype=torch.int32, device="cuda"
    )
    layer.topk_indices_buffer[:num_tokens] = batch.topk
    metadata = sparse_mqa_module.SparseMQAMetadata(
        num_actual_tokens=num_tokens,
        block_table=batch.block_table,
        slot_mapping=slot_idx,
        token_to_req=torch.cat(
            [
                batch.token_to_req,
                torch.zeros(5, dtype=torch.int32, device="cuda"),
            ]
        ),
    )
    query = torch.randn(padded, 16, HEAD, generator=gen, device="cuda").to(
        torch.bfloat16
    )
    output = torch.zeros_like(query)
    returned = impl.forward(layer, query, key, value, kv_cache, metadata, output)
    assert returned.data_ptr() == output.data_ptr()
    ref = _reference(query[:num_tokens], deq, batch.global_rows(), HEAD**-0.5)
    assert _rel_l2(output[:num_tokens], ref) < 3e-3
    assert (output[num_tokens:] == 0).all()
