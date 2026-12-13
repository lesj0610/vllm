# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for FlashInfer CuTeDSL NVFP4 MoE."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from tests.kernels.quantization.nvfp4_utils import (
    FLOAT4_E2M1_MAX,
    FLOAT8_E4M3_MAX,
    break_fp4_bytes,
)
from vllm import _custom_ops as ops
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.activation import (
    SiluAndMul,
    SiluAndMulWithClamp,
    SwigluOAIAndMul,
)
from vllm.model_executor.layers.fused_moe import fused_topk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    maybe_make_prepare_finalize,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
    nvfp4_moe_quant_config,
    nvfp4_w4a16_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_moe import (
    FlashInferCuteDSLExperts,
    _below_sm100,
)
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
    NvFp4MoeBackend,
    make_nvfp4_moe_quant_config,
)
from vllm.model_executor.layers.quantization.utils.flashinfer_fp4_moe import (
    prepare_nvfp4_moe_layer_for_fi_sm80,
    prepare_nvfp4_moe_layer_for_flashinfer_cutedsl,
)
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
    quantize_nvfp4_per_token_input,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kNvfp4Dynamic,
    kNvfp4DynamicToken,
    kNvfp4Static,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import next_power_of_2
from vllm.utils.torch_utils import set_random_seed

if not FlashInferCuteDSLExperts._supports_current_device():
    pytest.skip(
        "Requires FlashInfer CuTeDSL NVFP4 MoE on this device",
        allow_module_level=True,
    )

_SWIGLU_ALPHA = 1.702
_SWIGLU_BETA = 1.0
# The GEMM1 output is O(0.5) at these tensor scales, so the OAI default of 7.0
# would never clamp anything. Pick a limit that actually bites.
_SWIGLU_LIMIT = 0.3

_ACT_CASES = [
    pytest.param(MoEActivation.SILU, None, None, None, id="silu"),
    pytest.param(MoEActivation.SILU, None, None, _SWIGLU_LIMIT, id="silu-clamp"),
    pytest.param(MoEActivation.RELU2_NO_MUL, None, None, None, id="relu2_no_mul"),
    pytest.param(
        MoEActivation.SWIGLUOAI,
        _SWIGLU_ALPHA,
        _SWIGLU_BETA,
        _SWIGLU_LIMIT,
        id="swigluoai",
    ),
    pytest.param(
        MoEActivation.SWIGLUOAI_UNINTERLEAVE,
        _SWIGLU_ALPHA,
        _SWIGLU_BETA,
        _SWIGLU_LIMIT,
        id="swigluoai_uninterleave",
    ),
]


def _reference_activation(
    activation: MoEActivation,
    alpha: float | None,
    beta: float | None,
    limit: float | None,
):
    """VLLM's own op for this activation, so the reference is not re-derived."""
    if activation == MoEActivation.RELU2_NO_MUL:
        return lambda x: torch.square(torch.relu(x))
    if activation == MoEActivation.SWIGLUOAI:
        # SwigluOAIAndMul hardcodes beta=1 and reads gate/up interleaved.
        assert beta == 1.0
        return SwigluOAIAndMul(alpha=alpha, limit=limit)
    if activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE:
        return SiluAndMulWithClamp(limit, alpha, beta, compile_native=False)
    if limit is not None:
        return SiluAndMulWithClamp(limit, compile_native=False)
    return SiluAndMul()


def _torch_moe_reference(
    a: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    score: torch.Tensor,
    topk: int,
    act_fn,
) -> torch.Tensor:
    m = a.shape[0]
    weights, ids = torch.topk(torch.softmax(score, dim=-1, dtype=torch.float32), topk)
    x = a.view(m, 1, -1).repeat(1, topk, 1).reshape(m * topk, -1)
    flat_ids = ids.reshape(-1)
    out = torch.zeros(m * topk, w2.shape[1], dtype=a.dtype, device=a.device)
    for expert in range(w1.shape[0]):
        mask = flat_ids == expert
        if mask.any():
            acc = act_fn(x[mask] @ w1[expert].transpose(0, 1)).to(a.dtype)
            out[mask] = acc @ w2[expert].transpose(0, 1)
    return (
        (out.view(m, topk, -1).float() * weights.view(m, topk, 1))
        .sum(dim=1)
        .to(a.dtype)
    )


def _quantize_nvfp4_linear(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    weights_q = []
    scales = []
    global_scales = []
    for expert_weight in weight:
        global_scale = (
            FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / expert_weight.abs().max()
        ).to(torch.float32)
        weight_q, scale = ops.scaled_fp4_quant(
            expert_weight,
            global_scale,
            is_sf_swizzled_layout=False,
        )
        weights_q.append(weight_q)
        scales.append(scale)
        global_scales.append(global_scale)
    return torch.stack(weights_q), torch.stack(scales), torch.stack(global_scales)


def _dequantize_nvfp4_linear(
    tensor_fp4: torch.Tensor,
    tensor_sf: torch.Tensor,
    global_scale: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    assert tensor_fp4.dtype == torch.uint8
    m, packed_k = tensor_fp4.shape
    k = packed_k * 2
    tensor_f32 = break_fp4_bytes(tensor_fp4, torch.float32)
    tensor_f32 = tensor_f32.reshape(m, k // 16, 16)
    tensor_sf = tensor_sf.view(torch.float8_e4m3fn).to(torch.float32)
    tensor_sf = tensor_sf[:, : k // 16] / global_scale
    return (tensor_f32 * tensor_sf.unsqueeze(-1)).reshape(m, k).to(dtype)


@pytest.mark.parametrize(
    "m,n,k,e,topk",
    [
        (16, 128, 512, 4, 2),
        (16, 192, 512, 4, 2),
        (16, 192, 2688, 4, 2),
        (16, 256, 512, 1, 1),
        (16, 256, 512, 4, 2),
    ],
)
@pytest.mark.parametrize("activation,alpha,beta,limit", _ACT_CASES)
@pytest.mark.parametrize("per_token_activation", [False, True])
@pytest.mark.parametrize("w4a16", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("localization", ["off", "retain", "free"])
@torch.inference_mode()
def test_flashinfer_cutedsl_fp4_moe(
    m: int,
    n: int,
    k: int,
    e: int,
    topk: int,
    activation: MoEActivation,
    alpha: float | None,
    beta: float | None,
    limit: float | None,
    per_token_activation: bool,
    w4a16: bool,
    dtype: torch.dtype,
    localization: str,
    monkeypatch,
    workspace_init,
):
    import vllm.distributed.localization as loc
    import vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_moe as mod

    if w4a16 and (per_token_activation or not _below_sm100()):
        pytest.skip("FlashInfer runs NVFP4 W4A16 MoE below SM100")
    if current_platform.is_device_capability(107) and per_token_activation:
        pytest.skip("Rubin CuTeDSL MoE does not support per-token activation scales")
    if current_platform.is_device_capability(107) and (
        alpha is not None or beta is not None or limit is not None
    ):
        pytest.skip("Rubin CuTeDSL does not support custom SwiGLU parameters")
    resources = None
    if localization != "off":
        if per_token_activation:
            pytest.skip("Localized CuTeDSL MoE does not support per-token scales")
        if n != 256:
            pytest.skip("Localized regression uses aligned per-domain shards")
        if not current_platform.is_device_capability(107):
            pytest.skip("Localized CuTeDSL MoE requires Rubin")
        if not hasattr(torch.cuda, "LocalizedAllocator") or not hasattr(
            torch.cuda, "execute_on_streams"
        ):
            pytest.skip(
                "Requires PyTorch locality allocation and stream execution APIs"
            )
        monkeypatch.setenv("VLLM_USE_LOCALITY_DOMAINS", "1")
        resources = loc.maybe_init_localized_resources(torch.device("cuda"))
        assert resources is not None, "localization initialization failed"
    monkeypatch.setattr(loc, "get_localized_resources", lambda: resources)
    monkeypatch.setattr(mod, "get_localized_resources", lambda: resources)
    monkeypatch.setenv(
        "VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_FREE_FULL_WEIGHTS",
        str(int(localization == "free")),
    )
    set_random_seed(7)
    with set_current_vllm_config(
        VllmConfig(parallel_config=ParallelConfig(pipeline_parallel_size=1))
    ):
        hidden_states = torch.randn((m, k), device="cuda", dtype=dtype) / 10
        # Keep GEMM1 activation variance stable as K changes, so the fixed
        # tolerance against the BF16 GEMM2 reference measures comparable FP4
        # quantization error at each hidden width.
        hidden_states *= (512 / k) ** 0.5

        w1_rows = 2 * n if activation.is_gated else n
        w1 = torch.randn((e, w1_rows, k), device="cuda", dtype=dtype) / 15
        w2 = torch.randn((e, k, n), device="cuda", dtype=dtype) / 15
        w1_q, w1_scale, w1_global_scale = _quantize_nvfp4_linear(w1)
        w2_q, w2_scale, w2_global_scale = _quantize_nvfp4_linear(w2)

        score = torch.randn((m, e), device="cuda", dtype=dtype)
        topk_weights, topk_ids, _ = fused_topk(
            hidden_states, score, topk, renormalize=False
        )

        moe_config = FusedMoEConfig(
            num_experts=e,
            experts_per_token=topk,
            hidden_dim=k,
            intermediate_size=n,
            num_local_experts=e,
            num_logical_experts=e,
            activation=activation,
            device="cuda",
            moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
            in_dtype=dtype,
            routing_method=RoutingMethodType.TopK,
            max_num_tokens=next_power_of_2(m),
            swiglu_limit=limit,
            swiglu_alpha=alpha,
            swiglu_beta=beta,
        )
        supported, _ = FlashInferCuteDSLExperts.is_supported_config(
            FlashInferCuteDSLExperts,
            moe_config,
            kNvfp4Static,
            None
            if w4a16
            else kNvfp4DynamicToken
            if per_token_activation
            else kNvfp4Dynamic,
            mk.FusedMoEActivationFormat.Standard,
        )
        # W4A16 is verified in BF16 only.
        if w4a16 and dtype != torch.bfloat16:
            assert not supported
            return
        assert supported
        fake_layer = torch.nn.Module()
        fake_layer.activation = activation
        fake_layer.moe_config = moe_config
        # With 16-bit activations the activation scales must go unused.
        a1_scale = torch.full((1,), 0.5 if w4a16 else 1.0, device="cuda")
        a2_scale = torch.full((1,), 0.5 if w4a16 else 1.0, device="cuda")
        # Below SM100 FlashInfer runs on packed weights.
        prepare = (
            partial(
                prepare_nvfp4_moe_layer_for_fi_sm80,
                NvFp4MoeBackend.FLASHINFER_CUTEDSL,
            )
            if _below_sm100()
            else prepare_nvfp4_moe_layer_for_flashinfer_cutedsl
        )
        (
            w1_cutedsl,
            w1_scale_cutedsl,
            w1_alpha,
            a1_scale,
            w2_cutedsl,
            w2_scale_cutedsl,
            w2_alpha,
            a2_scale,
        ) = prepare(
            layer=fake_layer,
            w13=w1_q.clone(),
            w13_scale=w1_scale,
            w13_scale_2=(1.0 / w1_global_scale),
            a13_scale=a1_scale,
            w2=w2_q.clone(),
            w2_scale=w2_scale,
            w2_scale_2=(1.0 / w2_global_scale),
            a2_scale=a2_scale,
        )
        # I=192 must remain unpadded for gated experts. From SM100 on it
        # becomes 256 for non-gated experts and the hidden size a multiple of
        # 256; the SM80 kernels below SM100 take both as they are (multiples of 16).
        # The reference below uses the checkpoint shapes.
        expected_n = (
            n if activation.is_gated or _below_sm100() else (n + 127) // 128 * 128
        )
        assert moe_config.intermediate_size_per_partition == expected_n
        assert w1_cutedsl.shape[1] == expected_n * (2 if activation.is_gated else 1)
        assert w2_cutedsl.shape[2] * 2 == expected_n
        expected_k = k if _below_sm100() else (k + 255) // 256 * 256
        assert moe_config.hidden_dim == expected_k
        assert moe_config.hidden_dim_unpadded == k
        assert w1_cutedsl.shape[2] * 2 == expected_k
        assert w2_cutedsl.shape[1] == expected_k
        quant_config = make_nvfp4_moe_quant_config(
            backend=NvFp4MoeBackend.FLASHINFER_CUTEDSL,
            w13_scale_2=w1_alpha,
            w2_scale_2=w2_alpha,
            a13_scale=a1_scale,
            a2_scale=a2_scale,
            w13_scale=w1_scale_cutedsl,
            w2_scale=w2_scale_cutedsl,
            # Unset params must be omitted rather than forwarded as None into
            # the kernel's float-typed SwiGLU arguments.
            swiglu_alpha=alpha,
            swiglu_beta=beta,
            swiglu_limit=limit,
            use_a16=w4a16,
        )

        if resources is not None and activation.is_gated:
            from cuda.bindings import driver
            from torch.cuda._utils import _check_cuda_bindings as check

            for domain, shard in enumerate(fake_layer.localized_shards):
                for name in ("w13_weight", "w2_weight"):
                    weight = shard[name]
                    assert weight.untyped_storage().nbytes() > 0
                    handle = check(
                        driver.cuMemRetainAllocationHandle(weight.data_ptr())
                    )
                    try:
                        prop = check(
                            driver.cuMemGetAllocationPropertiesFromHandle(handle)
                        )
                        assert prop.location.type == (
                            driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
                        )
                        assert prop.location.localized.localityDomainId == domain
                        assert prop.location.localized.deviceId == weight.device.index
                    finally:
                        check(driver.cuMemRelease(handle))
            if localization == "free":
                assert w1_cutedsl.untyped_storage().nbytes() == 0
                assert w2_cutedsl.untyped_storage().nbytes() == 0
        else:
            assert not getattr(fake_layer, "localized_shards", None)
            assert w1_cutedsl.untyped_storage().nbytes() > 0
            assert w2_cutedsl.untyped_storage().nbytes() > 0

        experts = FlashInferCuteDSLExperts(
            moe_config, quant_config, per_token_activation=per_token_activation
        )
        for name, param in (
            ("w13_weight", w1_cutedsl),
            ("w13_weight_scale", w1_scale_cutedsl),
            ("w2_weight", w2_cutedsl),
            ("w2_weight_scale", w2_scale_cutedsl),
        ):
            setattr(fake_layer, name, torch.nn.Parameter(param, requires_grad=False))
        fake_layer.w13_weight_scale_2 = w1_alpha
        fake_layer.w2_weight_scale_2 = w2_alpha
        fake_layer.w13_input_scale = a1_scale
        fake_layer.w2_input_scale = a2_scale
        alphas = (w1_alpha.clone(), w2_alpha.clone())
        experts.process_weights_after_loading(fake_layer)
        if w4a16:
            assert torch.equal(w1_alpha, alphas[0])
            assert torch.equal(w2_alpha, alphas[1])
        if _below_sm100():
            # FlashInfer runs these on packed weights, prepared at load in place of the
            # block scales, which hold the weights too: those are released.
            for name in ("w13_weight", "w2_weight"):
                assert getattr(fake_layer, name).untyped_storage().nbytes() == 0
            prepared_scale = experts.w1_scale
            assert prepared_scale is not None
            assert prepared_scale.dim() == 2

        cutedsl_experts = mk.FusedMoEKernel(
            maybe_make_prepare_finalize(
                moe=moe_config,
                quant_config=quant_config,
                allow_new_interface=True,
                use_monolithic=False,
            ),
            experts,
        )

        # The model runner pads inputs and trims outputs around this kernel.
        padded_hidden_states = torch.nn.functional.pad(
            hidden_states, (0, expected_k - k)
        )

        def run():
            out = cutedsl_experts.apply(
                hidden_states=padded_hidden_states,
                w1=fake_layer.w13_weight,
                w2=fake_layer.w2_weight,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=activation,
                global_num_experts=e,
                expert_map=None,
                apply_router_weight_on_input=False,
            )
            assert isinstance(out, torch.Tensor)
            return out[:, :k]

        cutedsl_output = run()
        assert cutedsl_output.dtype == dtype
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured_output = run()
        for _ in range(3):
            graph.replay()
        torch.accelerator.synchronize()
        torch.testing.assert_close(captured_output, cutedsl_output)

        if w4a16:
            a_in_dtype = hidden_states
        else:
            a_global_scale = torch.ones(1, device="cuda", dtype=torch.float32)
            if per_token_activation:
                a_q, a_scale, a_row_scale = quantize_nvfp4_per_token_input(
                    hidden_states
                )
            else:
                a_q, a_scale = ops.scaled_fp4_quant(
                    hidden_states,
                    a_global_scale,
                    is_sf_swizzled_layout=False,
                )
            a_in_dtype = _dequantize_nvfp4_linear(
                a_q,
                a_scale,
                a_global_scale,
                dtype=dtype,
            )
            if per_token_activation:
                a_in_dtype = (a_in_dtype.float() * a_row_scale.view(-1, 1)).to(dtype)

        w1_d = torch.empty((e, w1_rows, k), device="cuda", dtype=dtype)
        w2_d = torch.empty((e, k, n), device="cuda", dtype=dtype)
        for idx in range(e):
            w1_d[idx] = _dequantize_nvfp4_linear(
                w1_q[idx],
                w1_scale[idx],
                w1_global_scale[idx],
                dtype=dtype,
            )
            w2_d[idx] = _dequantize_nvfp4_linear(
                w2_q[idx],
                w2_scale[idx],
                w2_global_scale[idx],
                dtype=dtype,
            )

        torch_output = _torch_moe_reference(
            a_in_dtype,
            w1_d,
            w2_d,
            score,
            topk,
            _reference_activation(activation, alpha, beta, limit),
        )
        torch.testing.assert_close(
            torch_output,
            cutedsl_output,
            atol=3e-2,
            rtol=2e-1,
        )
        # Outputs here are O(1e-2) while NVFP4 noise is O(1e-3), so an absolute
        # tolerance loose enough for the quantization error also accepts a zero
        # tensor. Compare direction too, which dropped SwiGLU params or a wrong
        # w13 layout would break.
        cosine = torch.nn.functional.cosine_similarity(
            cutedsl_output.flatten().float(), torch_output.flatten().float(), dim=0
        )
        assert cosine > 0.99, f"cosine similarity {cosine:.4f} below 0.99"


@pytest.mark.skipif(
    not _below_sm100(), reason="FlashInfer runs W4A16 SM80 kernels below SM100"
)
@pytest.mark.parametrize("mode", ["layerwise", "direct"])
def test_w4a16_sm80_weights_refilled_in_place_on_reload(monkeypatch, mode):
    from flashinfer.fused_moe import prepare_sm80_nvfp4_weights

    from vllm.model_executor.layers.quantization.base_config import (
        QuantizeMethodBase,
    )
    from vllm.model_executor.model_loader.reload import (
        finish_reload,
        record_metadata_for_reloading,
        start_reload,
    )
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm.model_executor.utils import replace_parameter, set_weight_attrs

    monkeypatch.setenv("VLLM_RELOAD_MODE", mode)
    e, n, k = 4, 128, 512
    moe_config = FusedMoEConfig(
        num_experts=e,
        experts_per_token=2,
        hidden_dim=k,
        intermediate_size=n,
        num_local_experts=e,
        num_logical_experts=e,
        activation=MoEActivation.SILU,
        device="cuda",
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
        routing_method=RoutingMethodType.TopK,
    )
    one = torch.ones(1, device="cuda")
    # The packed weights hold no global scales.
    ones = torch.ones(e, device="cuda")
    names = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")

    def checkpoint(seed: int) -> dict[str, torch.Tensor]:
        set_random_seed(seed)
        w1 = torch.randn((e, 2 * n, k), device="cuda", dtype=torch.bfloat16) / 15
        w2 = torch.randn((e, k, n), device="cuda", dtype=torch.bfloat16) / 15
        w1_q, w1_scale, _ = _quantize_nvfp4_linear(w1)
        w2_q, w2_scale, _ = _quantize_nvfp4_linear(w2)
        return dict(zip(names, (w1_q, w1_scale, w2_q, w2_scale)))

    def packed_weights(weights: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        w1_q, w1_scale, w2_q, w2_scale = weights.values()
        # FlashInfer's [up; gate] order.
        w1_q, w1_scale = (
            torch.cat([t[:, n:], t[:, :n]], dim=1) for t in (w1_q, w1_scale)
        )
        prepared = prepare_sm80_nvfp4_weights(
            w1_q,
            w1_scale.view(torch.float8_e4m3fn),
            ones,
            w2_q,
            w2_scale.view(torch.float8_e4m3fn),
            ones,
            num_local_experts=e,
            hidden_size=k,
            intermediate_size=n,
        )
        return prepared["w1"], prepared["w2"]

    class Method(QuantizeMethodBase):
        """Builds the experts on every load, as ModelOpt does."""

        def create_weights(self, layer, *args, **kwargs):
            pass

        def apply(self, layer, *args, **kwargs):
            raise NotImplementedError

        def process_weights_after_loading(self, layer):
            prepared = prepare_nvfp4_moe_layer_for_fi_sm80(
                NvFp4MoeBackend.FLASHINFER_CUTEDSL,
                layer,
                w13=layer.w13_weight,
                w13_scale=layer.w13_weight_scale,
                w13_scale_2=ones,
                a13_scale=one,
                w2=layer.w2_weight,
                w2_scale=layer.w2_weight_scale,
                w2_scale_2=ones,
                a2_scale=one,
            )
            for name, i in zip(names, (0, 1, 4, 5)):
                replace_parameter(layer, name, prepared[i])
            quant_config = nvfp4_w4a16_moe_quant_config(
                g1_alphas=one,
                g2_alphas=one,
                w1_scale=layer.w13_weight_scale,
                w2_scale=layer.w2_weight_scale,
            )
            experts = FlashInferCuteDSLExperts(moe_config, quant_config)
            experts.process_weights_after_loading(layer)

    def load(weights: dict[str, torch.Tensor]) -> None:
        for name, weight in weights.items():
            param = getattr(model, name)
            param.weight_loader(param, weight)

    model_config = SimpleNamespace(
        word_embeddings_untied_by_checkpoint=False, quantization=None
    )
    model = torch.nn.Module()
    model.quant_method = Method()
    model.activation = moe_config.activation
    model.moe_config = moe_config
    for name, weight in checkpoint(0).items():
        param = torch.nn.Parameter(torch.empty_like(weight), requires_grad=False)
        set_weight_attrs(param, {"weight_loader": default_weight_loader})
        setattr(model, name, param)
    # As the model loader, which builds the model on the target device.
    with torch.device("cuda"):
        record_metadata_for_reloading(model)
    load(checkpoint(0))
    process_weights_after_loading(model, model_config, torch.device("cuda"))
    scales = ("w13_weight_scale", "w2_weight_scale")
    # Captured CUDA graphs read the packed weights at these addresses.
    addresses = [getattr(model, name).data_ptr() for name in scales]
    old = [getattr(model, name).clone() for name in scales]

    weights = checkpoint(1)
    expected = packed_weights(weights)
    start_reload(model)
    load(weights)
    finish_reload(model, model_config, torch.device("cuda"))

    for name, address, prior, want in zip(scales, addresses, old, expected):
        new = getattr(model, name)
        assert new.data_ptr() == address
        assert torch.equal(new, want) and not torch.equal(new, prior)
    # The packed weights hold the weights too.
    for name in ("w13_weight", "w2_weight"):
        assert getattr(model, name).numel() == 0


@pytest.mark.parametrize("localized", [False, True])
@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("max_capture_size", [0, 256])
@pytest.mark.parametrize("activation", [MoEActivation.SILU, MoEActivation.SITU])
def test_localization_arguments_initialized_after_loading(
    monkeypatch, localized, overlap, max_capture_size, activation
):
    import vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_moe as mod

    # Localization splits a multi-die SM100 device.
    monkeypatch.setattr(mod, "_below_sm100", lambda: False)
    scale = torch.ones(1)
    config = FusedMoEConfig(
        num_experts=2,
        experts_per_token=1,
        hidden_dim=128,
        intermediate_size=128,
        num_local_experts=2,
        num_logical_experts=2,
        activation=activation,
        activation_situ_beta=1.0 if activation == MoEActivation.SITU else None,
        activation_situ_linear_beta=0.5 if activation == MoEActivation.SITU else None,
        device="cpu",
        in_dtype=torch.bfloat16,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        routing_method=RoutingMethodType.TopK,
        max_capture_size=max_capture_size,
    )
    experts = FlashInferCuteDSLExperts(
        config,
        nvfp4_moe_quant_config(
            g1_alphas=scale,
            g2_alphas=scale,
            a1_gscale=scale,
            a2_gscale=scale,
            w1_scale=scale,
            w2_scale=scale,
        ),
    )
    shard = {
        name: torch.ones(1)
        for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
    }
    layer = SimpleNamespace(
        w13_weight_scale_2=scale.clone(),
        w2_weight_scale_2=scale.clone(),
        w13_input_scale=scale,
        w2_input_scale=scale,
        localized_shards=[shard] if localized else [],
    )
    resources = SimpleNamespace(
        split_streams=[object()],
        split_sm_counts=[8],
        aux_stream=object(),
    )
    lookup = Mock(return_value=resources)
    monkeypatch.setattr(mod, "get_localized_resources", lookup)
    monkeypatch.setenv(
        "VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_MEMSET_OVERLAP", str(int(overlap))
    )
    monkeypatch.setenv("VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_FREE_FULL_WEIGHTS", "1")
    experts.process_weights_after_loading(layer)
    lookup.assert_called_once_with()
    lookup.side_effect = AssertionError(
        "apply must not discover localization resources"
    )
    backend = Mock()
    monkeypatch.setattr(mod, "flashinfer_cute_dsl_fused_moe_nvfp4", backend)
    experts.apply(
        output=scale,
        hidden_states=scale,
        w1=scale,
        w2=scale,
        topk_weights=scale,
        topk_ids=scale.int(),
        activation=activation,
        global_num_experts=2,
        expert_map=None,
        a1q_scale=scale,
        a2_scale=None,
        workspace13=None,
        workspace2=None,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )
    kwargs = backend.call_args.kwargs
    if activation == MoEActivation.SITU:
        assert kwargs["situ_beta"] == 1.0
        assert kwargs["situ_linear_beta"] == 0.5
        assert kwargs["activation_type"] == mod.activation_to_flashinfer_int(
            MoEActivation.SILU
        )
    else:
        assert "situ_beta" not in kwargs
        assert "situ_linear_beta" not in kwargs
    assert kwargs["autotune_use_cuda_graph"] is (max_capture_size > 0)
    if localized:
        assert kwargs["localized_weights"][0]["w1_weight"] is shard["w13_weight"]
        assert kwargs["localized_streams"] is resources.split_streams
        assert kwargs["localized_sm_count"] == 8
        assert kwargs["localized_allow_nonlocalized"] is False
        assert ("localized_memset_stream" in kwargs) == overlap
        if overlap:
            assert kwargs["localized_memset_stream"] is resources.aux_stream
    else:
        assert not any(key.startswith("localized_") for key in kwargs)
