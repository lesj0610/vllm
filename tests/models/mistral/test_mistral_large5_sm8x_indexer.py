# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shape and decode-layout rules of the SM8x sparse indexer path."""

import pytest

from vllm.models.mistral.mistral5.nvidia import indexer as ml5_indexer
from vllm.utils import deep_gemm
from vllm.v1.attention.backends.mla import indexer as mla_indexer


@pytest.fixture
def sm8x_scorers(monkeypatch):
    monkeypatch.setattr(ml5_indexer, "has_sm8x_indexer_logits", lambda: True)
    monkeypatch.setattr(mla_indexer, "has_sm8x_indexer_logits", lambda: True)


def test_sm8x_probe_follows_current_platform(monkeypatch):
    monkeypatch.setattr(deep_gemm, "_import_sm8x_indexer_logits", lambda: object())
    monkeypatch.setattr(deep_gemm.current_platform, "is_cuda", lambda: True)
    for family in (80, 90, 120, 80):
        monkeypatch.setattr(
            deep_gemm.current_platform,
            "is_device_capability_family",
            lambda capability, device_id=0, family=family: capability == family,
        )
        assert deep_gemm.has_sm8x_indexer_logits() == (family == 80)
    monkeypatch.setattr(deep_gemm.current_platform, "is_cuda", lambda: False)
    assert not deep_gemm.has_sm8x_indexer_logits()


@pytest.mark.parametrize("num_heads", [1, 4, 8])
def test_sm8x_pads_indexer_heads_to_eight(sm8x_scorers, num_heads):
    assert ml5_indexer._padded_indexer_num_heads(num_heads) == 8


def test_sm8x_rejects_more_than_eight_indexer_heads(sm8x_scorers):
    with pytest.raises(ValueError, match="at most 8 heads"):
        ml5_indexer._padded_indexer_num_heads(9)


@pytest.mark.parametrize("next_n", [2, 3, 4])
def test_sm8x_flattens_speculative_decode(sm8x_scorers, next_n):
    # Mixed decode lengths would misalign the head weights of a padded pack.
    assert not mla_indexer._supports_native_decode(next_n)


def test_sm8x_keeps_plain_decode_native(sm8x_scorers):
    assert mla_indexer._supports_native_decode(1)
