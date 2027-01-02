# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Workspace sizing must not depend on the sparse-MQA kernel selection."""

from types import SimpleNamespace
from unittest.mock import Mock

import torch

from vllm.models.mistral.mistral5.nvidia import sparse_mqa


def test_flashinfer_path_keeps_load_time_workspace_reservation(monkeypatch):
    text_config = SimpleNamespace(dsa_fp8_kv_cache_scale_floor=0.0)
    vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(sparse_mla_prefill_workspace_factor=1),
        model_config=SimpleNamespace(hf_text_config=text_config, max_model_len=1024),
    )
    workspace_manager = SimpleNamespace(get_simultaneous=Mock())
    monkeypatch.setattr(
        sparse_mqa, "uses_flashinfer_fp8_rows", lambda num_heads, dcp_size: True
    )
    monkeypatch.setattr(sparse_mqa, "_sm100_sparse_mqa_kernels", lambda: None)
    monkeypatch.setattr(sparse_mqa, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(
        sparse_mqa, "current_workspace_manager", lambda: workspace_manager
    )

    impl = sparse_mqa.SparseMQAImpl(
        num_heads=16,
        head_size=256,
        scale=256**-0.5,
        num_kv_heads=1,
        kv_cache_dtype="fp8_ds_mla",
    )

    assert impl.uses_flashinfer_rows
    assert impl.workspace_spec == ((1024, 1, 512), torch.bfloat16)
    workspace_manager.get_simultaneous.assert_called_once_with(impl.workspace_spec)
