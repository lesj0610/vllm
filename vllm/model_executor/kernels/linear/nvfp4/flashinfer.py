# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

import vllm.envs as envs
from vllm._custom_ops import scaled_fp4_quant
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
    pad_nvfp4_weight_for_cutlass,
    slice_nvfp4_output,
    swizzle_blockscale,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kNvfp4Dynamic,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.utils.flashinfer import (
    flashinfer_prepare_bf16_fp4_weights,
    flashinfer_scaled_fp4_mm,
    has_flashinfer,
    has_flashinfer_b12x_gemm,
    has_flashinfer_bf16_fp4,
    has_flashinfer_sm89_fp4_dense,
    is_flashinfer_fp4_gemm_supported,
)

from .base import NvFp4LinearKernel, NvFp4LinearLayerConfig

logger = init_logger(__name__)


def _flashinfer_supports_below_sm100(
    backend: str, compute_capability: int | None = None, weight_only: bool = False
) -> bool:
    """Return whether FlashInfer reports this NVFP4 GEMM backend on a GPU
    below SM100, which the SM100+ checks of these kernels do not admit."""
    if compute_capability is None:
        capability = current_platform.get_device_capability()
        if capability is None:
            return False
        compute_capability = capability.to_int()
    return compute_capability < 100 and is_flashinfer_fp4_gemm_supported(
        backend, compute_capability, weight_only
    )


class FlashInferCuteDslNvFp4W4A16LinearKernel(NvFp4LinearKernel):
    """BF16 x NVFP4 GEMM via FlashInfer's CuTe-DSL backend."""

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if compute_capability is None:
            if not current_platform.is_cuda():
                return False, "FlashInfer CuTe-DSL W4A16 requires CUDA"
            capability = current_platform.get_device_capability()
            if capability is None:
                return False, "CUDA compute capability is unavailable"
            compute_capability = capability.to_int()

        if (
            compute_capability not in (100, 103)
            and not (compute_capability >= 120 and compute_capability < 130)
            and not _flashinfer_supports_below_sm100(
                "cute-dsl", compute_capability, weight_only=True
            )
        ):
            return False, "FlashInfer CuTe-DSL W4A16 requires sm_100 or sm_12x"
        if not has_flashinfer_bf16_fp4():
            return False, "FlashInfer CuTe-DSL BF16 x FP4 GEMM is unavailable"
        return True, None

    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        return None

    @classmethod
    def can_implement(cls, config: NvFp4LinearLayerConfig) -> tuple[bool, str | None]:
        act_dtype = config.act_dtype if config is not None else None
        if act_dtype not in (None, torch.bfloat16):
            return False, f"requires BF16 activations, got {act_dtype}"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        padded_weight, weights_padding_bytes = pad_nvfp4_weight_for_cutlass(
            layer.weight.data, alignment=64
        )
        swizzled_scale = swizzle_blockscale(layer.weight_scale.data)
        weight, weight_scale, global_scale = flashinfer_prepare_bf16_fp4_weights(
            padded_weight,
            swizzled_scale,
            layer.weight_global_scale.data.reshape(1),
            backend="cute-dsl",
        )
        assert global_scale is not None

        replace_parameter(layer, "weight", weight)
        replace_parameter(layer, "weight_scale", weight_scale)
        replace_parameter(layer, "weight_global_scale", global_scale)
        layer.weights_padding_cols = weights_padding_bytes

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.dtype != torch.bfloat16:
            raise ValueError(
                f"FlashInfer CuTe-DSL W4A16 requires BF16 input, got {x.dtype}"
            )

        output_size = layer.output_size_per_partition
        output_shape = [*x.shape[:-1], output_size]
        x_2d = x.reshape(-1, x.shape[-1])
        weights_padding_bytes = getattr(layer, "weights_padding_cols", 0)
        if weights_padding_bytes:
            x_2d = torch.nn.functional.pad(x_2d, (0, weights_padding_bytes * 2))
        x_2d = x_2d.contiguous()

        from vllm.utils.flashinfer import flashinfer_mm_bf16_fp4

        out = flashinfer_mm_bf16_fp4(
            x_2d,
            layer.weight,
            layer.weight_scale,
            layer.weight_global_scale,
        )
        out = slice_nvfp4_output(out, output_size)
        if bias is not None:
            out = out + bias
        return out.view(*output_shape)


class FlashInferCuteDslNvFp4LinearKernel(NvFp4LinearKernel):
    """NVFP4 GEMM via FlashInfer's cutedsl backend."""

    def input_quant_key(self) -> QuantKey | None:
        return kNvfp4Dynamic

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not (
            current_platform.is_device_capability_family(100)
            or _flashinfer_supports_below_sm100("cute-dsl", compute_capability)
        ):
            return False, "FlashInfer cutedsl requires sm_10x"
        if not has_flashinfer():
            return False, "FlashInfer required"
        return True, None

    @classmethod
    def can_implement(cls, config: NvFp4LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # cutedsl uses the same swizzled + padded layout as cutlass.
        replace_parameter(
            layer,
            "weight_scale",
            swizzle_blockscale(layer.weight_scale.data),
        )
        padded_weight, _ = pad_nvfp4_weight_for_cutlass(layer.weight.data)
        replace_parameter(layer, "weight", padded_weight)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output_size = layer.output_size_per_partition
        qa = self.prepare_input(layer, x)

        out = flashinfer_scaled_fp4_mm(
            qa.data,
            layer.weight,
            qa.scale,
            layer.weight_scale,
            layer.alpha,
            qa.orig_dtype,
            backend="cute-dsl",
        )

        out = slice_nvfp4_output(out, output_size)

        if bias is not None:
            out = out + bias
        return out.view(*qa.orig_shape[:-1], output_size)


class FlashInferCutlassNvFp4LinearKernel(NvFp4LinearKernel):
    """NVFP4 GEMM via FlashInfer's CUTLASS wrapper."""

    def input_quant_key(self) -> QuantKey | None:
        """This kernel supports dynamic quantization of the input. By
        convention, pre-quantized blockscales must use the swizzled layout."""
        return kNvfp4Dynamic

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
            cutlass_fp4_supported,
        )

        if (
            cutlass_fp4_supported()
            and current_platform.has_device_capability(100)
            and has_flashinfer()
        ) or _flashinfer_supports_below_sm100("cutlass", compute_capability):
            return True, None
        return False, "FlashInfer + >=sm_100 required"

    @classmethod
    def can_implement(cls, config: NvFp4LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        replace_parameter(
            layer,
            "weight_scale",
            swizzle_blockscale(layer.weight_scale.data),
        )
        padded_weight, _ = pad_nvfp4_weight_for_cutlass(layer.weight.data)
        replace_parameter(layer, "weight", padded_weight)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output_size = layer.output_size_per_partition
        qa = self.prepare_input(layer, x)

        out = flashinfer_scaled_fp4_mm(
            qa.data,
            layer.weight,
            qa.scale,
            layer.weight_scale,
            layer.alpha,
            qa.orig_dtype,
            backend="cutlass",
        )

        out = slice_nvfp4_output(out, output_size)

        if bias is not None:
            out = out + bias
        return out.view(*qa.orig_shape[:-1], output_size)


class FlashInferSm89NvFp4LinearKernel(FlashInferCutlassNvFp4LinearKernel):
    """NVFP4 GEMM on SM89 via FlashInfer's dense kernels that quantize the
    activation themselves: FP16 (and BF16 under a 4over6 recipe) in the dense
    prep, whose FP16 GEMM sums each k128 in FP16; BF16 to W4A8, the activation
    as FP8 E4M3 under its NVFP4 block scales in the GEMM's prologue. The
    activation recipe is FlashInfer's FLASHINFER_NVFP4_4OVER6* environment, read
    once at load. Layers of a shape these kernels do not take run the CUTLASS
    wrapper."""

    def input_quant_key(self) -> QuantKey | None:
        return None

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if compute_capability is None:
            if not current_platform.is_cuda():
                return False, "FlashInfer SM89 NVFP4 GEMM requires CUDA"
            capability = current_platform.get_device_capability()
            if capability is None:
                return False, "CUDA compute capability is unavailable"
            compute_capability = capability.to_int()
        if compute_capability != 89:
            return False, "FlashInfer SM89 NVFP4 GEMM requires sm_89"
        if not has_flashinfer_sm89_fp4_dense():
            return False, "FlashInfer SM89 NVFP4 dense GEMMs are unavailable"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from flashinfer.quantization.nvfp4_quantization_utils import (
            current_nvfp4_4over6_config,
            nvfp4_4over6_code,
            nvfp4_e4m3_max,
        )

        n, k = layer.weight.shape[0], 2 * layer.weight.shape[1]
        dtype = getattr(layer, "params_dtype", torch.get_default_dtype())
        nvfp4_4over6_config = current_nvfp4_4over6_config()
        # W4A8 runs the NVFP4 activation as FP8, which strict mode forbids.
        if (
            dtype == torch.bfloat16
            and nvfp4_4over6_config is None
            and not envs.VLLM_STRICT_QUANT_SCHEME
            and n % 128 == 0
            and k % 64 == 0
        ):
            from flashinfer.gemm.fp4_dense_sm89 import sm89_prepare_fp4_weights

            weight = sm89_prepare_fp4_weights(
                layer.weight.data.t(), swizzle_blockscale(layer.weight_scale.data)
            )
            replace_parameter(layer, "weight", weight.w)
            replace_parameter(layer, "weight_scale", weight.w_sf)
            # W4A8 encodes with 448 * 448 / amax (element max 448, not 6).
            replace_parameter(
                layer,
                "input_global_scale_inv",
                layer.input_global_scale_inv.data * (448.0 / 6.0),
            )
            replace_parameter(layer, "alpha", layer.alpha.data * (6.0 / 448.0))
            logger.warning_once(
                "FlashInfer SM89 NVFP4 GEMM runs BF16 NVFP4 activations as FP8 "
                "(W4A8). Set VLLM_STRICT_QUANT_SCHEME=1 to keep them NVFP4."
            )
            layer.flashinfer_sm89_gemm = "quantize_a_fp8"
            layer.flashinfer_sm89_nk = (n, k)
            return

        super().process_weights_after_loading(layer)
        if dtype not in (torch.float16, torch.bfloat16) or n % 32 or k % 32:
            logger.warning_once(
                "FlashInfer SM89 NVFP4 GEMM does not take %s [N=%d, K=%d] "
                "layers; they run the CUTLASS wrapper.",
                dtype,
                n,
                k,
            )
            layer.flashinfer_sm89_gemm = "cutlass"
            return
        # The recipe's global scale is e4m3_max * 6 / amax; the checkpoint's
        # assumes 448.
        e4m3_max = nvfp4_e4m3_max(nvfp4_4over6_config)
        if e4m3_max != 448.0:
            replace_parameter(
                layer,
                "input_global_scale_inv",
                layer.input_global_scale_inv.data * (e4m3_max / 448.0),
            )
            replace_parameter(layer, "alpha", layer.alpha.data * (448.0 / e4m3_max))
        layer.flashinfer_sm89_gemm = "quantize_a"
        layer.flashinfer_nvfp4_4over6_code = nvfp4_4over6_code(nvfp4_4over6_config)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        gemm = layer.flashinfer_sm89_gemm
        if gemm == "cutlass":
            return super().apply_weights(layer, x, bias)
        assert isinstance(x, torch.Tensor)

        from vllm.utils.flashinfer import (
            flashinfer_sm8x_mm_fp4_quantize_a,
            flashinfer_sm89_mm_fp4_quantize_a_fp8,
        )

        output_size = layer.output_size_per_partition
        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        if gemm == "quantize_a_fp8":
            out = flashinfer_sm89_mm_fp4_quantize_a_fp8(
                x_2d,
                layer.input_global_scale_inv,
                layer.weight,
                layer.weight_scale,
                layer.alpha,
                *layer.flashinfer_sm89_nk,
            )
        else:
            out = flashinfer_sm8x_mm_fp4_quantize_a(
                x_2d,
                layer.input_global_scale_inv,
                layer.weight.t(),
                layer.weight_scale,
                layer.alpha,
                layer.flashinfer_nvfp4_4over6_code,
            )
        out = slice_nvfp4_output(out, output_size)
        if bias is not None:
            out = out + bias
        return out.view(*x.shape[:-1], output_size)


class FlashInferTrtllmNvFp4LinearKernel(NvFp4LinearKernel):
    """NVFP4 GEMM via FlashInfer's TensorRT-LLM wrapper."""

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        # FlashInfer's TRT-LLM FP4 GEMM only supports the SM100 family.
        if not (
            current_platform.is_cuda()
            and (
                current_platform.is_device_capability_family(100)
                or _flashinfer_supports_below_sm100("trtllm", compute_capability)
            )
        ):
            return False, "FlashInfer TRT-LLM NVFP4 GEMM requires CUDA sm_10x"
        if has_flashinfer():
            return True, None
        return False, "FlashInfer required"

    @classmethod
    def can_implement(cls, config: NvFp4LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from flashinfer import shuffle_matrix_a, shuffle_matrix_sf_a

        weight = layer.weight.data
        weight_scale = layer.weight_scale.data
        epilogue_tile_m = 128

        replace_parameter(
            layer,
            "weight",
            shuffle_matrix_a(weight.view(torch.uint8), epilogue_tile_m),
        )
        replace_parameter(
            layer,
            "weight_scale",
            shuffle_matrix_sf_a(weight_scale.view(torch.uint8), epilogue_tile_m)
            .reshape(weight_scale.shape)
            .view(torch.float8_e4m3fn),
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output_size = layer.output_size_per_partition
        output_dtype = x.dtype
        output_shape = [*x.shape[:-1], output_size]

        x_fp4, x_blockscale = scaled_fp4_quant(
            x,
            layer.input_global_scale_inv,
            is_sf_swizzled_layout=True,
            backend="flashinfer-trtllm",
        )

        out = flashinfer_scaled_fp4_mm(
            x_fp4,
            layer.weight,
            x_blockscale,
            layer.weight_scale,
            layer.alpha,
            output_dtype,
            backend="trtllm",
        )

        out = slice_nvfp4_output(out, output_size)

        if bias is not None:
            out = out + bias
        return out.view(*output_shape)


class FlashInferCudnnNvFp4LinearKernel(NvFp4LinearKernel):
    """NVFP4 GEMM via FlashInfer's cuDNN wrapper."""

    def input_quant_key(self) -> QuantKey:
        return kNvfp4Dynamic

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not (
            current_platform.is_cuda()
            and (
                current_platform.has_device_capability(100)
                or _flashinfer_supports_below_sm100("cudnn", compute_capability)
            )
        ):
            return False, "NVFP4 activation quantization requires CUDA sm_100+"
        if has_flashinfer():
            return True, None
        return False, "FlashInfer required"

    @classmethod
    def can_implement(cls, config: NvFp4LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # cuDNN uses the same swizzled + padded layout as CUTLASS
        replace_parameter(
            layer,
            "weight_scale",
            swizzle_blockscale(layer.weight_scale.data),
        )
        padded_weight, _ = pad_nvfp4_weight_for_cutlass(layer.weight.data)
        replace_parameter(layer, "weight", padded_weight)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output_size = layer.output_size_per_partition
        qa = self.prepare_input(layer, x)

        out = flashinfer_scaled_fp4_mm(
            qa.data,
            layer.weight,
            qa.scale,
            layer.weight_scale,
            layer.alpha,
            qa.orig_dtype,
            backend="cudnn",
        )

        out = slice_nvfp4_output(out, output_size)

        if bias is not None:
            out = out + bias
        return out.view(*qa.orig_shape[:-1], output_size)


class FlashInferB12xNvFp4LinearKernel(NvFp4LinearKernel):
    """NVFP4 GEMM via FlashInfer's b12x CuTe DSL warp-level MMA kernel (SM12x)."""

    def input_quant_key(self) -> QuantKey:
        return kNvfp4Dynamic

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
            and has_flashinfer_b12x_gemm()
        ):
            return True, None
        return (
            False,
            (
                "FlashInfer b12x requires CUDA sm_12x and FlashInfer "
                "with Sm120BlockScaledDenseGemmKernel"
            ),
        )

    @classmethod
    def can_implement(cls, config: NvFp4LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        replace_parameter(
            layer, "weight_scale", swizzle_blockscale(layer.weight_scale.data)
        )
        padded_weight, _ = pad_nvfp4_weight_for_cutlass(layer.weight.data)
        replace_parameter(layer, "weight", padded_weight)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output_size = layer.output_size_per_partition
        qa = self.prepare_input(layer, x)

        out = flashinfer_scaled_fp4_mm(
            qa.data,
            layer.weight,
            qa.scale,
            layer.weight_scale,
            layer.alpha,
            qa.orig_dtype,
            backend="b12x",
        )

        out = slice_nvfp4_output(out, output_size)

        if bias is not None:
            out = out + bias
        return out.view(*qa.orig_shape[:-1], output_size)
