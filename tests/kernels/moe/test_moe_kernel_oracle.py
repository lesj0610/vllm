# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the oracle helpers shared by every MoE backend: the
`MoEKernelOracle` selection helpers and `make_moe_kernel`.

Backend policy (platform gates, env vars, activation preferences) and the
explicit-backend mapping of INT8/MXFP4/MXFP8/b12x-NVFP4/AITER-unquantized are
covered in the per-oracle tests; only the uncovered cases are exercised here.
No MoE kernel is launched and nothing is platform specific: kernel probing and
prepare/finalize construction are stubbed out.
"""

from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from tests.kernels.moe.utils import make_dummy_moe_config
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import KernelConfig, VllmConfig
from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import (
    CutlassExpertsW4A8Fp8,
)
from vllm.model_executor.layers.fused_moe.experts.fused_batched_moe import (
    BatchedTritonExperts,
)
from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    HummingGroupedExperts,
)
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
from vllm.model_executor.layers.fused_moe.experts.nvfp4_emulation_moe import (
    Nvfp4QuantizationEmulationTritonExperts,
)
from vllm.model_executor.layers.fused_moe.experts.rdna3_int4_int8_moe import (
    Rdna3Int4Int8Experts,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
    TritonExperts,
    TritonWNA16Experts,
)
from vllm.model_executor.layers.fused_moe.oracle import base as oracle_base
from vllm.model_executor.layers.fused_moe.oracle import fp8 as fp8_oracle
from vllm.model_executor.layers.fused_moe.oracle import int_wna16 as int_wna16_oracle
from vllm.model_executor.layers.fused_moe.oracle import mxfp4 as mxfp4_oracle
from vllm.model_executor.layers.fused_moe.oracle import nvfp4 as nvfp4_oracle
from vllm.model_executor.layers.fused_moe.oracle.base import make_moe_kernel
from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
    Fp8MoeBackend,
    Fp8MoEKernelOracle,
    convert_to_fp8_moe_kernel_format,
    make_fp8_moe_kernel,
    map_fp8_backend,
    resolve_fp8_moe_weight_block_shape,
    select_fp8_moe_backend,
)
from vllm.model_executor.layers.fused_moe.oracle.int8 import (
    Int8MoeBackend,
    Int8MoEKernelOracle,
    make_int8_moe_kernel,
)
from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import (
    WNA16MoEBackend,
    WNA16MoEKernelOracle,
    map_wna16_backend,
    select_wna16_moe_backend,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    Mxfp4MoEKernelOracle,
    backend_to_kernel_cls,
    convert_weight_to_mxfp4_moe_kernel_format,
    make_mxfp4_moe_kernel,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp8 import (
    _BACKEND_NAME_MAP,
    Mxfp8MoEKernelOracle,
    select_mxfp8_moe_backend,
)
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
    NvFp4MoeBackend,
    NvFp4MoEKernelOracle,
    make_nvfp4_moe_kernel,
    map_nvfp4_backend,
    select_nvfp4_moe_backend,
)
from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
    UnquantizedMoeBackend,
    UnquantizedMoEKernelOracle,
    make_unquantized_moe_kernel,
    map_unquantized_backend,
    select_unquantized_moe_backend,
)
from vllm.model_executor.layers.fused_moe.oracle.w4a8 import (
    W4A8MoeBackend,
    make_w4a8_moe_kernel,
)
from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import (
    W4A8Int8MoeBackend,
    W4A8Int8MoEKernelOracle,
    map_w4a8_int8_backend,
    select_w4a8_int8_moe_backend,
)
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptFp8Config,
    ModelOptFp8MoEMethod,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockSym,
    kFp8StaticTensorSym,
    kInt4Static,
    kInt8Dynamic32Sym,
    kInt8DynamicTokenSym,
    kMxfp4Dynamic,
    kMxfp4Static,
    kMxfp8Dynamic,
    kNvfp4Dynamic,
    kNvfp4DynamicToken,
    kNvfp4Static,
)
from vllm.platforms import current_platform
from vllm.utils.argparse_utils import FlexibleArgumentParser

# oracle -> (select call, backend mapper, explicit runner backend, name used in
# the "moe_backend=... is not supported for <name> MoE" error).
SELECT_CASES = {
    "fp8": (
        lambda cfg: select_fp8_moe_backend(cfg, None, None),
        map_fp8_backend,
        "triton",
        "FP8",
    ),
    "unquantized": (
        select_unquantized_moe_backend,
        map_unquantized_backend,
        "triton",
        "unquantized",
    ),
    "nvfp4": (
        lambda cfg: select_nvfp4_moe_backend(cfg, None, None),
        map_nvfp4_backend,
        "marlin",
        "NvFP4",
    ),
    "int_wna16": (
        lambda cfg: select_wna16_moe_backend(cfg, kInt4Static, object(), False, False),
        map_wna16_backend,
        "triton",
        "WNA16",
    ),
    "mxfp8": (
        select_mxfp8_moe_backend,
        _BACKEND_NAME_MAP.__getitem__,
        "marlin",
        "MXFP8",
    ),
    "w4a8_int8": (
        lambda cfg: select_w4a8_int8_moe_backend(cfg, None, None),
        map_w4a8_int8_backend,
        "cpu",
        "W4A8 Int8",
    ),
}

ASSEMBLY_QUANT_CONFIGS = {
    # MARLIN/W4A16 builds: `make_nvfp4_moe_kernel` reads this to force A16.
    "nvfp4_marlin": SimpleNamespace(is_block_quantized=True, use_nvfp4_w4a16=True),
    "nvfp4_marlin_a16": SimpleNamespace(is_block_quantized=True, use_nvfp4_w4a16=True),
}

# oracle -> (make_*_moe_kernel call, experts class, expected prepare/finalize
# extras, expected experts kwargs, optional experts log template).
ASSEMBLY_CASES = {
    "fp8": (
        lambda quant_config, moe_config, experts_cls: make_fp8_moe_kernel(
            quant_config, moe_config, experts_cls, Fp8MoeBackend.FLASHINFER_CUTLASS
        ),
        TritonExperts,
        {"input_dtype": torch.bfloat16},
        {},
        None,
    ),
    "int8": (
        lambda quant_config, moe_config, experts_cls: make_int8_moe_kernel(
            Int8MoeBackend.TRITON, quant_config, moe_config, experts_cls
        ),
        TritonExperts,
        {},
        {},
        None,
    ),
    "mxfp4": (
        lambda quant_config, moe_config, experts_cls: make_mxfp4_moe_kernel(
            quant_config,
            moe_config,
            experts_cls,
            Mxfp4MoeBackend.CUTLASS_MXFP4_MXFP4,
        ),
        TritonExperts,
        {},
        {},
        "Using %s",
    ),
    "nvfp4": (
        lambda quant_config, moe_config, experts_cls: make_nvfp4_moe_kernel(
            quant_config,
            moe_config,
            experts_cls,
            NvFp4MoeBackend.FLASHINFER_TRTLLM,
            per_token_activation=True,
        ),
        TritonExperts,
        {"input_dtype": torch.bfloat16},
        {"per_token_activation": True},
        None,
    ),
    # MARLIN consumes A16, so `per_token_activation` must be dropped rather
    # than forwarded: MarlinExperts takes no such kwarg and the W4A16 quant
    # config already selects the A16 path.
    "nvfp4_marlin": (
        lambda quant_config, moe_config, experts_cls: make_nvfp4_moe_kernel(
            quant_config,
            moe_config,
            experts_cls,
            NvFp4MoeBackend.MARLIN,
            per_token_activation=True,
        ),
        MarlinExperts,
        {"input_dtype": None},
        {},
        None,
    ),
    # Same MARLIN build on the default (per_token_activation=False) path, where
    # forwarding the flag is an outright TypeError from MarlinExperts.
    "nvfp4_marlin_a16": (
        lambda quant_config, moe_config, experts_cls: make_nvfp4_moe_kernel(
            quant_config,
            moe_config,
            experts_cls,
            NvFp4MoeBackend.MARLIN,
        ),
        MarlinExperts,
        {"input_dtype": None},
        {},
        None,
    ),
    "unquantized": (
        lambda quant_config, moe_config, experts_cls: make_unquantized_moe_kernel(
            quant_config, moe_config, UnquantizedMoeBackend.TRITON, experts_cls
        ),
        TritonExperts,
        {},
        {},
        "Using %s MoE backend",
    ),
    "w4a8": (
        lambda quant_config, moe_config, experts_cls: make_w4a8_moe_kernel(
            W4A8MoeBackend.CUTLASS,
            quant_config,
            moe_config,
            experts_cls,
            torch.zeros(1),
            torch.zeros(1),
            128,
        ),
        CutlassExpertsW4A8Fp8,
        {},
        {"group_size": 128},
        None,
    ),
}


@pytest.mark.parametrize(
    ("supported", "reason", "available_backends", "expected_log", "expected_error"),
    [
        pytest.param(
            0,
            None,
            [Int8MoeBackend.TRITON, Int8MoeBackend.HUMMING],
            "Using TRITON Int8 MoE backend out of potential backends: "
            "['TRITON', 'HUMMING'].",
            None,
            id="first-supported-lists-candidates",
        ),
        pytest.param(
            1,
            "not for this deployment",
            None,
            "Using TRITON Int8 MoE backend.",
            None,
            id="second-supported",
        ),
        pytest.param(
            None,
            "rejected by the kernel",
            None,
            None,
            "since rejected by the kernel",
            id="unsupported-with-reason",
        ),
        pytest.param(
            None,
            None,
            None,
            None,
            "does not support the deployment configuration.",
            id="unsupported-without-reason",
        ),
    ],
)
def test_return_or_raise(
    supported, reason, available_backends, expected_log, expected_error, monkeypatch
):
    """Picks the first supported kernel class (logging the unified message) or
    raises `ValueError` with the last rejection reason."""
    logger = Mock()
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.oracle.base.logger", logger
    )
    kernel_classes = [TritonExperts, BatchedTritonExperts]
    for index, kernel_class in enumerate(kernel_classes):
        monkeypatch.setattr(
            kernel_class,
            "is_supported_config",
            staticmethod(
                lambda *_, supported_here=index == supported, why=reason: (
                    supported_here,
                    why,
                )
            ),
        )
    oracle = Int8MoEKernelOracle(make_dummy_moe_config(), None, None)

    if expected_error is not None:
        with pytest.raises(ValueError, match=expected_error):
            oracle.return_or_raise(
                Int8MoeBackend.TRITON, available_backends, kernel_classes
            )
        assert not any(
            logged.args[0].startswith("Using")
            for logged in logger.debug_once.call_args_list
        )
        return

    backend, kernel_class = oracle.return_or_raise(
        Int8MoeBackend.TRITON, available_backends, kernel_classes
    )
    assert backend is Int8MoeBackend.TRITON
    assert kernel_class is kernel_classes[supported]
    assert logger.debug_once.call_args_list[-1] == call(expected_log)


# oracle class -> a backend it maps to kernel classes for.
TRY_BACKEND_CASES = [
    pytest.param(Fp8MoEKernelOracle, Fp8MoeBackend.TRITON, id="fp8"),
    pytest.param(Int8MoEKernelOracle, Int8MoeBackend.TRITON, id="int8"),
    pytest.param(WNA16MoEKernelOracle, WNA16MoEBackend.TRITON, id="int_wna16"),
    pytest.param(Mxfp4MoEKernelOracle, Mxfp4MoeBackend.MARLIN, id="mxfp4"),
    pytest.param(NvFp4MoEKernelOracle, NvFp4MoeBackend.MARLIN, id="nvfp4"),
    pytest.param(
        UnquantizedMoEKernelOracle, UnquantizedMoeBackend.TRITON, id="unquantized"
    ),
    pytest.param(W4A8Int8MoEKernelOracle, W4A8Int8MoeBackend.CPU_INT4, id="w4a8_int8"),
    pytest.param(Mxfp8MoEKernelOracle, Fp8MoeBackend.MARLIN, id="mxfp8"),
]


@pytest.mark.parametrize(("oracle_class", "backend"), TRY_BACKEND_CASES)
def test_try_backend(oracle_class, backend, monkeypatch):
    """Each oracle class carries its own backend -> kernel-class mapping, and
    `try_backend` probes exactly that list: first supported wins and the reason
    of every rejection is returned, with an optional caller-supplied list
    (mxfp4's LoRA-aware candidates)."""
    oracle = oracle_class(make_dummy_moe_config())
    candidates = oracle.backend_to_kernel_cls(backend)
    assert candidates
    assert all(issubclass(candidate, mk.FusedMoEExperts) for candidate in candidates)

    for candidate in candidates:
        rejection = f"{candidate.__name__} rejected"
        monkeypatch.setattr(
            candidate,
            "is_supported_config",
            staticmethod(lambda *_, why=rejection: (False, why)),
        )
    assert oracle.try_backend(backend) == (
        None,
        [(candidate, f"{candidate.__name__} rejected") for candidate in candidates],
    )

    monkeypatch.setattr(
        candidates[-1], "is_supported_config", staticmethod(lambda *_: (True, None))
    )
    assert oracle.try_backend(backend) == (
        candidates[-1],
        [
            (candidate, f"{candidate.__name__} rejected")
            for candidate in candidates[:-1]
        ],
    )

    monkeypatch.setattr(
        TritonExperts, "is_supported_config", staticmethod(lambda *_: (True, None))
    )
    assert oracle.try_backend(backend, [TritonExperts]) == (TritonExperts, [])


def test_activation_format_is_derived_from_config() -> None:
    """`activation_format` predicts the prepare/finalize layout and is derived
    from the MoE config rather than stored on the oracle."""
    moe_config = make_dummy_moe_config()
    assert moe_config.activation_format == mk.FusedMoEActivationFormat.Standard

    # An explicitly requested batched_triton backend runs a batched P/F even
    # without a batched parallel config; this is what upgrades TRITON to
    # BATCHED_TRITON in select_unquantized_moe_backend.
    moe_config.moe_backend = "batched_triton"
    assert moe_config.activation_format == mk.FusedMoEActivationFormat.BatchedExperts


@pytest.mark.parametrize("unknown", [False, True], ids=["explicit", "unknown"])
@pytest.mark.parametrize("oracle", SELECT_CASES)
def test_explicit_moe_backend(oracle, unknown, monkeypatch):
    """`--moe-backend=<name>` reaches the shared selection helper with the
    mapped backend, or raises for an unknown name."""
    select, map_backend, runner_backend, oracle_name = SELECT_CASES[oracle]
    if oracle == "w4a8_int8":
        # The W4A8 INT8 oracle only exposes backends on CPU.
        monkeypatch.setattr(current_platform, "is_cpu", lambda: True)
    moe_config = make_dummy_moe_config()
    moe_config.moe_backend = "not-a-backend" if unknown else runner_backend

    if unknown:
        with pytest.raises(ValueError, match=f"not supported for {oracle_name} MoE"):
            select(moe_config)
        return

    expected_backend = map_backend(runner_backend)
    try:
        selected_backend, selected_experts_class = select(moe_config)
    except ValueError as error:
        # Unsupported on this platform: the mapped backend must be the rejected
        # one, i.e. the override was not silently dropped or remapped.
        assert f"'{expected_backend.value}'" in str(error)
    else:
        assert selected_backend is expected_backend
        assert selected_experts_class is not None


@pytest.mark.parametrize(
    ("use_aiter", "use_aiter_moe", "aiter_supported", "expected"),
    [
        pytest.param("1", None, False, Fp8MoeBackend.TRITON, id="global-falls-back"),
        pytest.param("1", None, True, Fp8MoeBackend.AITER, id="global-prefers-aiter"),
        pytest.param("1", "1", False, None, id="explicit-moe-raises"),
        pytest.param("1", "0", True, Fp8MoeBackend.TRITON, id="moe-disabled"),
        pytest.param("0", None, True, Fp8MoeBackend.TRITON, id="global-disabled"),
    ],
)
@pytest.mark.usefixtures("default_vllm_config")
def test_fp8_aiter_env_selection(
    use_aiter, use_aiter_moe, aiter_supported, expected, monkeypatch
):
    """`VLLM_ROCM_USE_AITER=1` alone only prefers AITER FP8 MoE and falls back
    when it cannot serve the layer; an explicit `VLLM_ROCM_USE_AITER_MOE=1`
    still raises, and either flag set to 0 removes AITER."""
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", use_aiter)
    if use_aiter_moe is None:
        monkeypatch.delenv("VLLM_ROCM_USE_AITER_MOE", raising=False)
    else:
        monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", use_aiter_moe)
    monkeypatch.setattr(rocm_aiter_ops, "is_rdna_aiter_enabled", lambda: False)
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.oracle.fp8._get_priority_backends",
        lambda *_: [Fp8MoeBackend.AITER, Fp8MoeBackend.TRITON],
    )
    oracle = Fp8MoEKernelOracle(make_dummy_moe_config())
    for backend, supported in [
        (Fp8MoeBackend.AITER, aiter_supported),
        (Fp8MoeBackend.TRITON, True),
    ]:
        for kernel_class in oracle.backend_to_kernel_cls(backend):
            monkeypatch.setattr(
                kernel_class,
                "is_supported_config",
                staticmethod(lambda *_, ok=supported: (ok, None if ok else "no")),
            )

    def select():
        return select_fp8_moe_backend(
            make_dummy_moe_config(), None, None, allow_vllm_cutlass=True
        )

    if expected is None:
        with pytest.raises(ValueError, match="AITER"):
            select()
        return
    assert select()[0] is expected


def _oot_experts(weight_key) -> type[TritonExperts]:
    """Experts for one weight key, storing w2 (scales) transposed (doubled)."""

    class OOTExperts(TritonExperts):
        @staticmethod
        def is_supported_config(cls, moe_config, key, act_key, act_format):
            return key == weight_key, f"supports only {weight_key}"

        @staticmethod
        def _supports_quant_scheme(key, act_key):
            return key == weight_key

        @staticmethod
        def prepare_fp8_weights(layer, w13, w2, w13_scale, w2_scale, a13, a2):
            return w13, w2.transpose(1, 2), w13_scale, w2_scale * 2

    return OOTExperts


@pytest.fixture
def oot_backends(monkeypatch):
    """Register `int4`, `foo` and `bar` backends, without in-tree FP8 kernels."""
    backends = {
        "oot_int4": _oot_experts(kInt4Static),
        "foo": _oot_experts(kFp8Static128BlockSym),
        "bar": _oot_experts(kFp8Static128BlockSym),
    }
    monkeypatch.setattr(current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(current_platform, "get_moe_backends", lambda: backends)
    monkeypatch.setattr(fp8_oracle, "backend_to_kernel_cls", lambda backend: [])
    return backends


def _select_fp8(moe_backend, weight_key=kFp8Static128BlockSym):
    config = make_dummy_moe_config()
    config.moe_backend = moe_backend
    return select_fp8_moe_backend(config, weight_key, kFp8Dynamic128Sym)


@pytest.mark.parametrize(
    ("moe_backend", "expected"), [("auto", "foo"), ("foo", "foo"), ("bar", "bar")]
)
@pytest.mark.usefixtures("default_vllm_config")
def test_fp8_selects_oot_backend(moe_backend, expected, oot_backends):
    """`auto` takes the platform's first supported backend; a name forces one."""
    backend, experts_cls = _select_fp8(moe_backend)
    assert backend is Fp8MoeBackend.OOT
    assert experts_cls is oot_backends[expected]


@pytest.mark.usefixtures("default_vllm_config")
def test_fp8_rejects_unsupported_oot_backend(oot_backends):
    with pytest.raises(ValueError, match="'oot_int4' does not support"):
        _select_fp8("oot_int4")
    with pytest.raises(ValueError, match="Expected one of .*'foo', 'bar'"):
        _select_fp8("baz")


@pytest.mark.usefixtures("default_vllm_config")
def test_fp8_without_supported_oot_backend(oot_backends):
    """Selection falls back, but the reasons are visible without debug logs,
    since the layer may be left without a kernel."""
    with patch.object(oracle_base.logger, "warning_once") as warning:
        assert _select_fp8("auto", kFp8StaticTensorSym) == (Fp8MoeBackend.NONE, None)
    message, *args = warning.call_args.args
    assert "supports only" in message % tuple(args)

    oot_backends.clear()
    assert _select_fp8("auto") == (Fp8MoeBackend.NONE, None)


def test_fp8_oot_backend_resolves_weight_block_shape(oot_backends):
    """Block-FP8 layers map an explicit backend before selecting it."""
    config = make_dummy_moe_config(hidden_dim=128, intermediate_size=128)
    config.moe_backend = "foo"
    assert resolve_fp8_moe_weight_block_shape(
        config, [128, 128], kFp8Dynamic128Sym, is_checkpoint_fp8_serialized=True
    ) == ([128, 128], None)


@pytest.mark.usefixtures("default_vllm_config")
def test_fp8_oot_backend_converts_weights(oot_backends):
    """The FP8 oracle applies the selected experts' conversion."""
    _, experts_cls = _select_fp8("foo")
    w13, w2 = torch.empty(2, 16, 4), torch.empty(2, 4, 8)
    scale = torch.ones(2)
    new_w13, new_w2, new_w13_scale, new_w2_scale = convert_to_fp8_moe_kernel_format(
        experts_cls, torch.nn.Module(), w13, w2, scale, scale, None, None
    )
    assert new_w13 is w13
    assert new_w2.shape == (2, 8, 4)
    assert new_w13_scale is scale
    torch.testing.assert_close(new_w2_scale, scale * 2, rtol=0, atol=0)


@pytest.mark.usefixtures("default_vllm_config", "dist_init")
def test_modelopt_fp8_converts_oot_weights(oot_backends):
    """Quant methods must hand their selected experts to the oracle."""
    oot_backends["baz"] = _oot_experts(kFp8StaticTensorSym)
    method = ModelOptFp8MoEMethod(
        ModelOptFp8Config("FP8", True, None, []), make_dummy_moe_config()
    )
    layer = torch.nn.Module()
    layer._expert_routing_tables = lambda: None
    method.create_weights(
        layer, 1, 4, 8, torch.bfloat16, weight_loader=lambda *args, **kwargs: None
    )
    # Not `process_weights_after_loading`: its requantization needs a CUDA op.
    method._setup_kernel(
        layer,
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale.max(dim=1).values,
        layer.w2_weight_scale,
        layer.w13_input_scale,
        layer.w2_input_scale,
    )
    assert layer.w2_weight.shape == (1, 8, 4)


def test_oot_backend_names_are_accepted_by_config(oot_backends):
    """Registered names pass the CLI and configs; unknown ones still fail."""
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    assert parser.parse_args(["--moe-backend", "foo"]).moe_backend == "foo"
    assert KernelConfig(moe_backend="bar").moe_backend == "bar"
    with pytest.raises(ValueError, match="Unknown moe_backend='baz'"):
        KernelConfig(moe_backend="baz")

    # `EngineArgs` assigns the field, which skips the field validator.
    config = VllmConfig()
    config.kernel_config.moe_backend = "baz"
    with pytest.raises(ValueError, match="Unknown moe_backend='baz'"):
        config.kernel_config.set_platform_defaults(config)


_FORMAT = mk.FusedMoEActivationFormat


@pytest.mark.parametrize(
    ("experts_format", "pf_format", "accepted"),
    [
        (_FORMAT.Standard, _FORMAT.Standard, True),
        (_FORMAT.BatchedExperts, _FORMAT.BatchedExperts, True),
        # A padding-aware experts class consumes the unpadded layout; the
        # reverse is not valid, so the check must be one-directional.
        (_FORMAT.PaddedStandard, _FORMAT.Standard, True),
        (_FORMAT.Standard, _FORMAT.PaddedStandard, False),
        (_FORMAT.Standard, _FORMAT.BatchedExperts, False),
        (_FORMAT.BatchedExperts, _FORMAT.Standard, False),
    ],
    ids=[
        "standard-standard",
        "batched-batched",
        "padded-experts-standard-pf",
        "standard-experts-padded-pf",
        "standard-experts-batched-pf",
        "batched-experts-standard-pf",
    ],
)
def test_make_moe_kernel_activation_format_superset(
    experts_format: mk.FusedMoEActivationFormat,
    pf_format: mk.FusedMoEActivationFormat,
    accepted: bool,
    monkeypatch,
) -> None:
    """The experts' format must be a superset of the prepare/finalize's rather
    than equal to it, so `PaddedStandard` experts pair with a `Standard`
    prepare/finalize but not the other way round."""
    sentinel = object()
    prepare_finalize = SimpleNamespace(
        activation_format=pf_format,
        max_num_tokens_per_rank=lambda: 64,
        num_dispatchers=lambda: 3,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.oracle.base.maybe_make_prepare_finalize",
        lambda **kwargs: prepare_finalize,
    )
    monkeypatch.setattr(mk, "FusedMoEKernel", lambda pf, experts: sentinel)
    monkeypatch.setattr(TritonExperts, "__init__", lambda self, **kwargs: None)
    monkeypatch.setattr(
        TritonExperts, "activation_format", staticmethod(lambda: experts_format)
    )

    def assemble():
        return make_moe_kernel(
            SimpleNamespace(is_block_quantized=True),
            make_dummy_moe_config(),
            TritonExperts,
        )

    if accepted:
        assert assemble() is sentinel
        return

    with pytest.raises(ValueError, match="expects .* activations"):
        assemble()


@pytest.mark.parametrize("batched", [False, True], ids=["standard", "batched"])
@pytest.mark.parametrize("mismatched", [False, True], ids=["matching", "mismatched"])
@pytest.mark.parametrize("oracle", ASSEMBLY_CASES)
def test_make_moe_kernel_assembly(oracle, mismatched, batched, monkeypatch):
    """All oracles assemble prepare/finalize + experts through the shared
    helper: same contract, per-oracle extras preserved."""
    (
        make_kernel,
        experts_cls,
        expected_prepare_finalize_kwargs,
        expected_experts_kwargs,
        experts_log,
    ) = ASSEMBLY_CASES[oracle]
    quant_config = ASSEMBLY_QUANT_CONFIGS.get(
        oracle, SimpleNamespace(is_block_quantized=True)
    )
    moe_config = make_dummy_moe_config()
    prepare_finalize_kwargs: dict = {}
    experts_kwargs: dict = {}
    sentinel = object()
    logger = Mock()
    prepare_finalize = SimpleNamespace(
        activation_format=(
            mk.FusedMoEActivationFormat.BatchedExperts
            if batched
            else mk.FusedMoEActivationFormat.Standard
        ),
        max_num_tokens_per_rank=lambda: 64,
        num_dispatchers=lambda: 3,
    )

    def fake_prepare_finalize(**kwargs):
        prepare_finalize_kwargs.update(kwargs)
        return prepare_finalize

    def record_experts_init(self, **kwargs):
        experts_kwargs.update(kwargs)

    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.oracle.base.maybe_make_prepare_finalize",
        fake_prepare_finalize,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.oracle.base.logger", logger
    )
    monkeypatch.setattr(
        mk, "FusedMoEKernel", lambda prepare_finalize, experts: sentinel
    )
    monkeypatch.setattr(experts_cls, "__init__", record_experts_init)
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.oracle.mxfp4."
        "_validate_mxfp4_experts_config",
        lambda *args, **kwargs: None,
    )
    experts_format = (
        mk.FusedMoEActivationFormat.Standard
        if batched
        else mk.FusedMoEActivationFormat.BatchedExperts
    )
    if not mismatched:
        experts_format = prepare_finalize.activation_format
    monkeypatch.setattr(
        experts_cls, "activation_format", staticmethod(lambda: experts_format)
    )

    if mismatched:
        with pytest.raises(ValueError, match="expects .* activations"):
            make_kernel(quant_config, moe_config, experts_cls)
        return

    assert make_kernel(quant_config, moe_config, experts_cls) is sentinel

    assert prepare_finalize_kwargs["moe"] is moe_config
    assert prepare_finalize_kwargs["quant_config"] is quant_config
    assert prepare_finalize_kwargs["routing_tables"] is None
    assert prepare_finalize_kwargs["allow_new_interface"] is True
    assert prepare_finalize_kwargs["use_monolithic"] is False
    assert prepare_finalize_kwargs.get("input_dtype") == (
        expected_prepare_finalize_kwargs.get("input_dtype")
    )

    actual_experts_kwargs = {
        key: value
        for key, value in experts_kwargs.items()
        if key
        not in ("moe_config", "quant_config", "max_num_tokens", "num_dispatchers")
    }
    if oracle == "w4a8":
        # The stride tensors are opaque here; only their presence matters.
        assert isinstance(actual_experts_kwargs.pop("b_strides1"), torch.Tensor)
        assert isinstance(actual_experts_kwargs.pop("b_strides2"), torch.Tensor)
    assert actual_experts_kwargs == expected_experts_kwargs
    assert experts_kwargs.get("max_num_tokens") == (64 if batched else None)
    assert experts_kwargs.get("num_dispatchers") == (3 if batched else None)

    assert logger.info_once.call_args_list == [call("Using %s", "SimpleNamespace")]
    assert logger.debug_once.call_args_list == (
        [call(experts_log, experts_cls.__name__)] if experts_log is not None else []
    )


def test_make_kernel_delegates() -> None:
    """`UnquantizedMoEKernelOracle.make_kernel` delegates to the module fn."""
    quant_config = object()
    moe_config = object()
    sentinel_kernel = object()
    with patch(
        "vllm.model_executor.layers.fused_moe.oracle.unquantized."
        "make_unquantized_moe_kernel",
        return_value=sentinel_kernel,
    ) as mocked:
        built_kernel = UnquantizedMoEKernelOracle(make_dummy_moe_config()).make_kernel(
            quant_config,
            moe_config,
            UnquantizedMoeBackend.TRITON,
            TritonExperts,
        )

    mocked.assert_called_once_with(
        quant_config,
        moe_config,
        UnquantizedMoeBackend.TRITON,
        TritonExperts,
        None,  # routing_tables default
    )
    assert built_kernel is sentinel_kernel


@pytest.mark.parametrize(
    ("strict", "expected"),
    [(False, NvFp4MoeBackend.MARLIN), (True, NvFp4MoeBackend.EMULATION)],
)
def test_strict_quant_scheme_skips_activation_fallbacks(monkeypatch, strict, expected):
    """Marlin runs NVFP4 W4A4 layers as W4A16. VLLM_STRICT_QUANT_SCHEME keeps the
    backend priority order but skips such fallbacks; emulation honors W4A4."""
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", str(int(strict)))
    kernels = {
        NvFp4MoeBackend.MARLIN: MarlinExperts,
        NvFp4MoeBackend.EMULATION: Nvfp4QuantizationEmulationTritonExperts,
    }
    for k_cls in kernels.values():
        monkeypatch.setattr(
            k_cls, "_supports_current_device", staticmethod(lambda: True)
        )
    monkeypatch.setattr(
        nvfp4_oracle,
        "backend_to_kernel_cls",
        lambda backend: [kernels[backend]] if backend in kernels else [],
    )

    backend, experts_cls = select_nvfp4_moe_backend(
        make_dummy_moe_config(hidden_dim=256, intermediate_size=256),
        weight_key=kNvfp4Static,
        activation_key=kNvfp4Dynamic,
    )
    assert (backend, experts_cls) == (expected, kernels[expected])


@pytest.mark.parametrize("strict", [False, True])
def test_fp8_marlin_moe_runs_w8a8_as_w8a16_unless_strict(monkeypatch, strict):
    """Marlin only runs unquantized activations, so the FP8 oracle must resolve
    W8A8 layers to W8A16 for it rather than lose the Marlin fallback."""
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", str(int(strict)))
    monkeypatch.setattr(
        MarlinExperts, "_supports_current_device", staticmethod(lambda: True)
    )
    config = make_dummy_moe_config(hidden_dim=256, intermediate_size=256)
    config.moe_backend = "marlin"

    if strict:
        with pytest.raises(ValueError, match="VLLM_STRICT_QUANT_SCHEME"):
            select_fp8_moe_backend(config, kFp8Static128BlockSym, kFp8Dynamic128Sym)
    else:
        assert select_fp8_moe_backend(
            config, kFp8Static128BlockSym, kFp8Dynamic128Sym
        ) == (Fp8MoeBackend.MARLIN, MarlinExperts)


@pytest.mark.parametrize("strict", [False, True])
def test_mxfp4_marlin_moe_runs_w4a4_as_w4a16_unless_strict(monkeypatch, strict):
    """The MXFP4 oracle probes each backend with its own activation key, so it
    must drop its BF16 fallback candidates itself under strict mode."""
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", str(int(strict)))
    monkeypatch.setattr(
        MarlinExperts, "_supports_current_device", staticmethod(lambda: True)
    )
    monkeypatch.setattr(mxfp4_oracle, "_user_moe_activation_override", lambda: None)
    monkeypatch.setattr(
        mxfp4_oracle, "_user_moe_activation_override_is_set", lambda: False
    )
    config = make_dummy_moe_config(hidden_dim=256, intermediate_size=256)
    config.moe_backend = "marlin"

    if strict:
        with pytest.raises(ValueError, match="VLLM_STRICT_QUANT_SCHEME"):
            mxfp4_oracle.select_mxfp4_moe_backend(config, kMxfp4Dynamic)
    else:
        assert mxfp4_oracle.select_mxfp4_moe_backend(config, kMxfp4Dynamic) == (
            Mxfp4MoeBackend.MARLIN,
            MarlinExperts,
        )


def test_rdna3_int4_int8_experts_check_the_activation_key():
    """The int8-activation experts serve only a kInt8Dynamic32Sym request,
    unlike their weight-only Triton WNA16 parent."""
    assert Rdna3Int4Int8Experts._supports_quant_scheme(kInt4Static, kInt8Dynamic32Sym)
    for key in (None, kInt8DynamicTokenSym, kFp8DynamicTokenSym):
        executed = Rdna3Int4Int8Experts.executed_activation_key(kInt4Static, key)
        assert not Rdna3Int4Int8Experts._supports_quant_scheme(kInt4Static, executed)
    assert TritonWNA16Experts.executed_activation_key(kInt4Static, None) is None


@pytest.mark.parametrize(
    ("activation", "moe_backend", "int8_kernel_built", "strict", "expected"),
    [
        pytest.param(None, "auto", True, False, "TRITON", id="default-stays-16-bit"),
        pytest.param(
            "int8_per_group_32", "auto", True, False, "RDNA3_INT4_INT8", id="int8"
        ),
        pytest.param(
            "int8_per_group_32", "auto", False, False, "TRITON", id="int8-fallback"
        ),
        pytest.param(
            "int8_per_group_32",
            "auto",
            False,
            True,
            NotImplementedError,
            id="int8-fallback-strict",
        ),
        pytest.param("fp8_per_token", "auto", True, False, "TRITON", id="fp8"),
        pytest.param(
            None, "rdna3_int4_int8", True, False, "RDNA3_INT4_INT8", id="explicit"
        ),
        pytest.param(
            "fp8_per_token",
            "rdna3_int4_int8",
            True,
            False,
            ValueError,
            id="explicit-other-activation",
        ),
        pytest.param(
            "int8_per_group_32", "triton", True, False, "TRITON", id="explicit-16-bit"
        ),
        pytest.param(
            "int8_per_group_32",
            "triton",
            True,
            True,
            ValueError,
            id="explicit-16-bit-strict",
        ),
    ],
)
def test_wna16_dispatches_on_moe_activation(
    monkeypatch, activation, moe_backend, int8_kernel_built, strict, expected
):
    """`--quantization-config.moe.activation int8_per_group_32` selects the
    RDNA3 int4 x int8 backend; without a request it is never auto-selected, and
    a request no backend runs falls back to 16-bit activations unless
    VLLM_STRICT_QUANT_SCHEME forbids it."""
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", str(int(strict)))
    moe_args = None if activation is None else QuantSpec(activation=activation)
    monkeypatch.setattr(
        int_wna16_oracle,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(
            model_config=SimpleNamespace(
                quantization_config=QuantizationConfigArgs(moe=moe_args)
            )
        ),
    )
    monkeypatch.setattr(
        int_wna16_oracle,
        "_get_priority_backends",
        lambda: [WNA16MoEBackend.RDNA3_INT4_INT8, WNA16MoEBackend.TRITON],
    )

    def is_supported_config(cls, moe_config, weight_key, activation_key, fmt):
        if cls is Rdna3Int4Int8Experts and not int8_kernel_built:
            return False, "kernel not built"
        executed = cls.executed_activation_key(weight_key, activation_key)
        if not cls._supports_quant_scheme(weight_key, executed):
            return False, f"quantization scheme {weight_key}x{executed}"
        return True, None

    for kernel_cls in (TritonWNA16Experts, Rdna3Int4Int8Experts):
        monkeypatch.setattr(
            kernel_cls, "is_supported_config", staticmethod(is_supported_config)
        )
    config = make_dummy_moe_config(hidden_dim=256, intermediate_size=256)
    config.moe_backend = moe_backend

    def select():
        return select_wna16_moe_backend(config, kInt4Static, object(), False, False)

    if not isinstance(expected, str):
        with pytest.raises(expected):
            select()
        return
    backend, experts_cls = select()
    assert backend is WNA16MoEBackend[expected]
    assert experts_cls is int_wna16_oracle.backend_to_kernel_cls(backend)[0]


def test_humming_moe_executed_activation_follows_conversion(monkeypatch):
    """Humming runs the input schema its weights are converted with: the W4A8
    oracle converts for FP8 activations, the FP8 oracle for unquantized ones."""
    monkeypatch.delenv("VLLM_HUMMING_INPUT_QUANT_CONFIG", raising=False)
    executed = HummingGroupedExperts.executed_activation_key
    assert executed(kInt4Static, kFp8DynamicTokenSym) == kFp8DynamicTokenSym
    assert executed(kFp8Static128BlockSym, kFp8Dynamic128Sym) is None


_EXPERTS = "vllm.model_executor.layers.fused_moe.experts."


def _stub_flashinfer_sm80_moe(
    monkeypatch,
    capability,
    nvfp4_sm80,
    mxfp4_sm80,
    sm90_nvfp4=True,
):
    """Run on `capability` with every FlashInfer symbol the backends need present
    but for the NVFP4 and MXFP4 SM80 MoE that `nvfp4_sm80` and `mxfp4_sm80`
    say its install provides, and SM90's native NVFP4 x NVFP4 tuples, `sm90_nvfp4`
    (all or none of them if a bool, else the query `has_flashinfer_nvfp4_moe_sm90`
    to run)."""
    p = current_platform
    monkeypatch.setattr(p, "is_cuda", lambda: True)
    monkeypatch.setattr(p, "has_device_capability", lambda c: capability >= c)
    monkeypatch.setattr(p, "is_device_capability", lambda c: capability == c)
    monkeypatch.setattr(
        p, "is_device_capability_family", lambda f: capability // 10 == f // 10
    )
    for target, present in (
        ("trtllm_nvfp4_moe.has_flashinfer_trtllm_fused_moe", True),
        ("trtllm_mxfp4_moe.has_flashinfer", True),
        ("flashinfer_cutedsl_moe.has_flashinfer_cutedsl_moe_nvfp4", True),
        ("flashinfer_cutlass_moe.has_flashinfer_cutlass_fused_moe", True),
        ("trtllm_nvfp4_moe.has_flashinfer_nvfp4_sm80_moe", nvfp4_sm80),
        ("flashinfer_cutedsl_moe.has_flashinfer_nvfp4_sm80_moe", nvfp4_sm80),
        ("flashinfer_cutlass_moe.has_flashinfer_nvfp4_sm80_moe", nvfp4_sm80),
        ("trtllm_mxfp4_moe.has_flashinfer_mxfp4_sm80_moe", mxfp4_sm80),
        ("flashinfer_cutlass_moe.has_flashinfer_mxfp4_sm80_moe", mxfp4_sm80),
    ):
        monkeypatch.setattr(_EXPERTS + target, lambda present=present: present)
    query = sm90_nvfp4 if callable(sm90_nvfp4) else lambda *a, **k: sm90_nvfp4
    for module in (
        "trtllm_nvfp4_moe",
        "flashinfer_cutlass_moe",
        "flashinfer_cutedsl_moe",
    ):
        monkeypatch.setattr(_EXPERTS + module + ".has_flashinfer_nvfp4_moe_sm90", query)
    monkeypatch.setattr(
        MarlinExperts, "_supports_current_device", staticmethod(lambda: True)
    )


def _sm90_driver_supports(entry, *, per_token, activation_type, w4a8=False):
    """The tuples of FlashInfer's SM90 driver (`sm90_fp4_moe_supports`) that the
    NVFP4 gates query: NVFP4 x NVFP4 per entry (CUTLASS: per-tensor scales only,
    TRT-LLM's per-token ones SwiGLU, ReLU2 and SwiGLU-step). Its `w4a8` (MXFP4 x
    MXFP8, which these gates never ask for; before it, `w4a16`) is what vLLM tells
    the driver by; it has no W4A16 tuple."""
    from flashinfer.fused_moe.core import ActivationType as A

    assert not w4a8
    act = A(activation_type)
    if entry == "cutlass":
        return not per_token and act not in (A.InvalidType, A.ClampedRelu2)
    if entry == "trtllm":
        if per_token:
            return act in (A.Swiglu, A.Relu2, A.SwigluStep)
        return act in (A.Swiglu, A.Geglu, A.Relu2, A.SwigluStep, A.Identity, A.Situ)
    return entry == "cute_dsl" and act in (A.Swiglu, A.GegluTanh, A.Relu2)


@pytest.fixture
def sm90_driver(monkeypatch):
    """Install a FlashInfer SM90 driver query (`None`: no driver) for vLLM's SM90
    queries, whose cached answers are dropped on both sides of the test."""
    pytest.importorskip("flashinfer")
    from vllm.utils import flashinfer as vllm_fi

    queries = (vllm_fi.has_flashinfer_nvfp4_moe_sm90,)

    def install(supports):
        driver = SimpleNamespace(
            **({} if supports is None else {"sm90_fp4_moe_supports": supports})
        )
        monkeypatch.setattr(vllm_fi, "has_flashinfer_moe", lambda: True)
        monkeypatch.setattr(vllm_fi, "_get_submodule", lambda name: driver)
        for query in queries:
            query.cache_clear()
        return vllm_fi

    yield install
    for query in queries:
        query.cache_clear()


@pytest.mark.parametrize("sm90_nvfp4", [False, True])
@pytest.mark.parametrize("mxfp4_sm80", [False, True])
@pytest.mark.parametrize("nvfp4_sm80", [False, True])
@pytest.mark.parametrize("capability", [80, 89, 90, 100])
def test_flashinfer_fp4_moe_backends_need_sm80_kernels_below_sm100(
    monkeypatch, capability, nvfp4_sm80, mxfp4_sm80, sm90_nvfp4
):
    """Below SM90 FlashInfer runs its NVFP4 and MXFP4 MoE backends on SM80 kernels,
    which its install may lack: they are then unsupported, so that auto falls
    through and an explicit request errors. SM100 keeps its native kernels and needs
    none; SM90's NVFP4 x NVFP4 runs on its wgmma kernels (SM100's weights) or not at
    all, whatever SM80 kernels the install has. SM90 has no NVFP4 W4A16 and no TRT-LLM
    MXFP4. SM90's MXFP4 x MXFP8 CUTLASS backend is unsupported: its wgmma kernels
    take no biases, which its models have."""
    from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_moe import (
        FlashInferCuteDSLExperts,
    )
    from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe import (
        FlashInferExperts,
    )
    from vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe import (
        TrtLlmMxfp4ExpertsBase,
    )
    from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import (
        TrtLlmNvFp4ExpertsBase,
    )

    _stub_flashinfer_sm80_moe(
        monkeypatch, capability, nvfp4_sm80, mxfp4_sm80, sm90_nvfp4
    )
    below = capability < 100
    nvfp4_ok = {90: sm90_nvfp4, 100: True}.get(capability, nvfp4_sm80)
    mxfp4_ok = mxfp4_sm80 or not below
    trtllm_mxfp4_ok = False if capability == 90 else mxfp4_ok
    mxfp4_mxfp8_ok = False if capability == 90 else mxfp4_ok

    assert bool(TrtLlmNvFp4ExpertsBase._supports_current_device()) is nvfp4_ok
    assert bool(FlashInferCuteDSLExperts._supports_current_device()) is nvfp4_ok
    assert bool(TrtLlmMxfp4ExpertsBase._supports_current_device()) is trtllm_mxfp4_ok

    supports = FlashInferExperts._supports_quant_scheme
    assert supports(kNvfp4Static, kNvfp4Dynamic) is nvfp4_ok
    assert supports(kMxfp4Static, kMxfp8Dynamic) is mxfp4_mxfp8_ok
    assert supports(kNvfp4Static, None) is (capability < 90 and nvfp4_sm80)
    w4a16_ok = mxfp4_sm80 or capability >= 90  # SM90 is CUTLASS's own
    assert supports(kMxfp4Static, None) is (below and w4a16_ok)


@pytest.mark.parametrize("sm90_nvfp4", [False, True])
@pytest.mark.parametrize("sm80_moe", [False, True])
@pytest.mark.parametrize("capability", [80, 90])
def test_nvfp4_auto_selects_flashinfer_only_with_its_kernels(
    monkeypatch, capability, sm80_moe, sm90_nvfp4
):
    """Auto keeps FlashInfer ahead of the other backends below SM100, but only
    when FlashInfer provides the kernels it runs on (SM90's wgmma ones, SM80's
    below); an explicit request for it errors without them."""
    _stub_flashinfer_sm80_moe(
        monkeypatch, capability, sm80_moe, False, sm90_nvfp4=sm90_nvfp4
    )
    sm80_moe = sm90_nvfp4 if capability == 90 else sm80_moe
    config = make_dummy_moe_config(hidden_dim=256, intermediate_size=256)

    backend, _ = select_nvfp4_moe_backend(config, kNvfp4Static, kNvfp4Dynamic)
    if sm80_moe:
        assert backend == NvFp4MoeBackend.FLASHINFER_TRTLLM
    else:
        assert not backend.name.startswith("FLASHINFER")

    if not sm80_moe:
        for name in ("flashinfer_trtllm", "flashinfer_cutlass", "flashinfer_cutedsl"):
            config.moe_backend = name
            with pytest.raises(ValueError):
                select_nvfp4_moe_backend(config, kNvfp4Static, kNvfp4Dynamic)


@pytest.mark.parametrize("four_over_six", [False, True])
@pytest.mark.parametrize("capability", [89, 90, 100])
def test_nvfp4_static_trtllm_skipped_under_env_4over6(
    monkeypatch, capability, four_over_six
):
    """Below SM90 the TRTLLM and CuTe DSL SM80 kernels apply FlashInfer's 4over6
    environment to per-token activations only, so with it set auto passes over
    them for static ones to CUTLASS, which honors it, and an explicit request
    errors; SM90's wgmma kernels take it as SM100's do."""
    _stub_flashinfer_sm80_moe(monkeypatch, capability, True, False)
    for module in ("trtllm_nvfp4_moe", "flashinfer_cutedsl_moe"):
        monkeypatch.setattr(
            _EXPERTS + module + ".flashinfer_nvfp4_4over6_from_env",
            lambda: four_over_six,
        )
    config = make_dummy_moe_config(hidden_dim=256, intermediate_size=256)
    skipped = four_over_six and capability < 90

    backend, _ = select_nvfp4_moe_backend(config, kNvfp4Static, kNvfp4Dynamic)
    assert backend == (
        NvFp4MoeBackend.FLASHINFER_CUTLASS
        if skipped
        else NvFp4MoeBackend.FLASHINFER_TRTLLM
    )
    backend, _ = select_nvfp4_moe_backend(config, kNvfp4Static, kNvfp4DynamicToken)
    assert backend == NvFp4MoeBackend.FLASHINFER_TRTLLM

    for name in ("flashinfer_trtllm", "flashinfer_cutedsl"):
        config.moe_backend = name
        if skipped:
            with pytest.raises(ValueError, match="FLASHINFER_NVFP4_4OVER6"):
                select_nvfp4_moe_backend(config, kNvfp4Static, kNvfp4Dynamic)
        else:
            backend, _ = select_nvfp4_moe_backend(config, kNvfp4Static, kNvfp4Dynamic)
            assert backend.name == name.upper()


@pytest.mark.parametrize("sm80_moe", [False, True])
@pytest.mark.parametrize("capability", [80, 90])
def test_mxfp4_auto_selects_flashinfer_only_with_sm80_kernels(
    monkeypatch, capability, sm80_moe
):
    """As for NVFP4: gpt-oss auto and explicit requests need FlashInfer's MXFP4
    SM80 kernels below SM100, but for SM90's CUTLASS W4A16. FlashInfer has no SM90
    TRT-LLM MXFP4: an explicit request for it errors there."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import RoutingMethodType

    _stub_flashinfer_sm80_moe(monkeypatch, capability, False, sm80_moe)
    monkeypatch.setattr(mxfp4_oracle, "_user_moe_activation_override", lambda: None)
    monkeypatch.setattr(
        mxfp4_oracle, "_user_moe_activation_override_is_set", lambda: False
    )
    config = make_dummy_moe_config(
        num_experts=8,
        experts_per_token=4,
        hidden_dim=2880,
        intermediate_size=2880,
        activation=MoEActivation.SWIGLUOAI,
    )
    config.routing_method = RoutingMethodType.Renormalize

    if capability == 80:
        backend, _ = mxfp4_oracle.select_mxfp4_moe_backend(config, None)
        if sm80_moe:
            assert backend == Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_BF16
        else:
            assert not backend.name.startswith("FLASHINFER")

    config.moe_backend = "flashinfer_trtllm"
    if capability < 90 and sm80_moe:
        backend, _ = mxfp4_oracle.select_mxfp4_moe_backend(config, None)
        assert backend == Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_BF16
    else:
        with pytest.raises(ValueError):
            mxfp4_oracle.select_mxfp4_moe_backend(config, None)

    config.moe_backend = "flashinfer_cutlass"
    if sm80_moe or capability == 90:
        backend, _ = mxfp4_oracle.select_mxfp4_moe_backend(config, None)
        assert backend == Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_BF16
    else:
        with pytest.raises(ValueError):
            mxfp4_oracle.select_mxfp4_moe_backend(config, None)


@pytest.mark.parametrize("capability", [80, 89, 90, 100])
def test_trtllm_mxfp4_has_no_sm90_path(monkeypatch, capability):
    """FlashInfer has no SM90 TRT-LLM MXFP4 path, whatever kernels its install has:
    the SM80 kernels and SM100 keep their activations and schemes."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe import (
        TrtLlmMxfp4ExpertsBase,
        TrtLlmMxfp4ExpertsMonolithic,
    )

    _stub_flashinfer_sm80_moe(monkeypatch, capability, True, True)
    monkeypatch.setattr(
        _EXPERTS + "trtllm_mxfp4_moe.has_flashinfer_situ_activation", lambda: True
    )
    assert bool(TrtLlmMxfp4ExpertsBase._supports_current_device()) is (capability != 90)
    if capability == 90:
        return

    supports_activation = TrtLlmMxfp4ExpertsBase._supports_activation
    assert supports_activation(MoEActivation.SILU)
    assert supports_activation(MoEActivation.SWIGLUOAI)
    assert supports_activation(MoEActivation.RELU2_NO_MUL)
    assert supports_activation(MoEActivation.SITU)
    assert TrtLlmMxfp4ExpertsBase._supports_no_act_and_mul()
    supports_scheme = TrtLlmMxfp4ExpertsMonolithic._supports_quant_scheme
    assert supports_scheme(kMxfp4Static, None)
    assert supports_scheme(kMxfp4Static, kMxfp8Dynamic)


def test_flashinfer_nvfp4_moe_sm90_query_tolerates_older_drivers(monkeypatch):
    """FlashInfer's SM90 driver has not always run SM100's weights: one that takes
    neither `w4a16` nor `w4a8` (MXFP4 x MXFP8), the markers of the drivers that do,
    runs SM90's weights packed. The query then says no, as it does without the
    driver. A driver that takes `w4a16` only (before `w4a8`) runs the NVFP4 x NVFP4
    tuples on SM100's weights, which the query keeps answering."""
    pytest.importorskip("flashinfer")
    from vllm.utils import flashinfer as vllm_fi

    def without_w4a8_with_4over6(entry, *, per_token, nvfp4_4over6, activation_type):
        return True

    def without_w4a8(entry, *, per_token, activation_type):
        return True

    def with_w4a16(entry, *, per_token, activation_type, w4a16=False):
        return True

    def with_w4a8(entry, *, per_token, activation_type, w4a8=False):
        return True

    monkeypatch.setattr(vllm_fi, "has_flashinfer_moe", lambda: True)
    for supports, expected in (
        (None, False),
        (without_w4a8_with_4over6, False),
        (without_w4a8, False),
        (with_w4a16, True),
        (with_w4a8, True),
    ):
        driver = SimpleNamespace(
            **({} if supports is None else {"sm90_fp4_moe_supports": supports})
        )
        monkeypatch.setattr(vllm_fi, "_get_submodule", lambda name, d=driver: d)
        vllm_fi.has_flashinfer_nvfp4_moe_sm90.cache_clear()
        try:
            assert vllm_fi.has_flashinfer_nvfp4_moe_sm90("cutlass") is expected
        finally:
            vllm_fi.has_flashinfer_nvfp4_moe_sm90.cache_clear()


def test_flashinfer_nvfp4_moe_sm90_query(sm90_driver):
    """The NVFP4 query says no without FlashInfer's SM90 driver or when it takes
    neither `w4a16` nor `w4a8` (it then runs SM90's weights packed), and else answers
    per NVFP4 x NVFP4 tuple. FlashInfer has no SM90 W4A16 or TRT-LLM MXFP4: the query
    takes no `w4a16`, and vLLM has no MXFP4 query."""
    from flashinfer.fused_moe.core import ActivationType as A

    def without_w4a8(entry, *, per_token, activation_type):
        return True

    for supports in (None, without_w4a8):
        query = sm90_driver(supports).has_flashinfer_nvfp4_moe_sm90
        assert not query("trtllm")
        assert not query("cute_dsl", A.Swiglu)

    vllm_fi = sm90_driver(_sm90_driver_supports)
    query = vllm_fi.has_flashinfer_nvfp4_moe_sm90
    assert query("trtllm") and query("cutlass") and query("cute_dsl")
    assert query("trtllm", A.Geglu) and not query("trtllm", A.Geglu, per_token=True)
    assert query("trtllm", A.Swiglu, per_token=True)
    assert query("cutlass", A.Geglu) and not query("cutlass", A.Swiglu, per_token=True)
    assert query("cute_dsl", A.GegluTanh) and not query("cute_dsl", A.Geglu)
    assert query("cute_dsl", A.Swiglu, per_token=True)
    assert not query("cute_dsl", A.Situ)
    with pytest.raises(TypeError):
        query("cute_dsl", A.Swiglu, w4a16=True)
    assert not hasattr(vllm_fi, "has_flashinfer_fp4_moe_sm90")

    asked = []

    def records(entry, *, per_token, activation_type, w4a8=False):
        asked.append(w4a8)
        return True

    vllm_fi = sm90_driver(records)
    assert vllm_fi.has_flashinfer_nvfp4_moe_sm90("trtllm")
    assert vllm_fi.has_flashinfer_nvfp4_moe_sm90("cute_dsl", per_token=True)
    assert asked == [False, False]

    asked.clear()

    def records_w4a16(entry, *, per_token, activation_type, w4a16=False):
        asked.append(w4a16)
        return True

    vllm_fi = sm90_driver(records_w4a16)
    assert vllm_fi.has_flashinfer_nvfp4_moe_sm90("cutlass")
    assert vllm_fi.has_flashinfer_nvfp4_moe_sm90("cute_dsl", per_token=True)
    assert asked == [False, False]


@pytest.mark.parametrize("capability", [80, 89, 90])
def test_nvfp4_w4a16_has_no_flashinfer_sm90_path(monkeypatch, capability):
    """Below SM90 FlashInfer's CUTLASS and CuTe DSL backends run NVFP4 x BF16 on
    packed weights; SM90 has no such path and they say so, whatever NVFP4 x NVFP4
    tuples its driver lists (here all), which they keep running."""
    from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_moe import (
        FlashInferCuteDSLExperts,
    )
    from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe import (
        FlashInferExperts,
    )

    _stub_flashinfer_sm80_moe(monkeypatch, capability, True, True)
    config = make_dummy_moe_config(hidden_dim=256, intermediate_size=256)
    standard = mk.FusedMoEActivationFormat.Standard
    for experts in (FlashInferExperts, FlashInferCuteDSLExperts):
        supported, reason = experts.is_supported_config(
            experts, config, kNvfp4Static, None, standard
        )
        if capability == 90:
            assert not supported
            assert reason is not None and "no SM90 W4A16 path" in reason
        else:
            assert supported, reason
        supported, reason = experts.is_supported_config(
            experts, config, kNvfp4Static, kNvfp4Dynamic, standard
        )
        assert supported, reason


@pytest.mark.parametrize(
    "backend, activation, activation_key, native",
    [
        ("flashinfer_trtllm", "SILU", kNvfp4Dynamic, True),
        ("flashinfer_trtllm", "SILU", kNvfp4DynamicToken, True),
        ("flashinfer_trtllm", "GELU", kNvfp4Dynamic, True),
        ("flashinfer_trtllm", "GELU", kNvfp4DynamicToken, False),
        ("flashinfer_trtllm", "RELU2_NO_MUL", kNvfp4DynamicToken, True),
        ("flashinfer_trtllm", "SILU", None, False),
        ("flashinfer_cutlass", "SILU", kNvfp4Dynamic, True),
        ("flashinfer_cutlass", "GELU_TANH", kNvfp4Dynamic, True),
        ("flashinfer_cutlass", "SILU", None, False),
        ("flashinfer_cutedsl", "SILU", kNvfp4Dynamic, True),
        ("flashinfer_cutedsl", "SILU", kNvfp4DynamicToken, True),
        ("flashinfer_cutedsl", "RELU2_NO_MUL", kNvfp4Dynamic, True),
        ("flashinfer_cutedsl", "SITU", kNvfp4Dynamic, False),
        ("flashinfer_cutedsl", "SILU", None, False),
        ("flashinfer_cutedsl", "SITU", None, False),
    ],
    ids=lambda v: v if isinstance(v, str | bool) else None,
)
def test_nvfp4_sm90_runs_native_tuples_only(
    monkeypatch, sm90_driver, backend, activation, activation_key, native
):
    """SM90 runs the NVFP4 x NVFP4 tuples FlashInfer's driver lists on its wgmma
    kernels (SM100's weights), and passes over the rest, W4A16 (None) included: with
    no SM80 kernels in the install, a listed tuple still selects and an unlisted one
    errors when requested."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    vllm_fi = sm90_driver(_sm90_driver_supports)
    _stub_flashinfer_sm80_moe(
        monkeypatch,
        90,
        False,
        False,
        sm90_nvfp4=vllm_fi.has_flashinfer_nvfp4_moe_sm90,
    )
    config = make_dummy_moe_config(
        hidden_dim=256, intermediate_size=256, activation=MoEActivation[activation]
    )
    config.moe_backend = backend
    if native:
        selected, _ = select_nvfp4_moe_backend(config, kNvfp4Static, activation_key)
        assert selected.name == backend.upper()
    else:
        with pytest.raises(ValueError):
            select_nvfp4_moe_backend(config, kNvfp4Static, activation_key)


@pytest.mark.parametrize("capability", [80, 89, 90, 100])
def test_nvfp4_runs_on_sm80_kernels_below_sm90(monkeypatch, capability):
    """FlashInfer's NVFP4 backends run on packed weights below SM90 only: SM90 and
    above keep SM100's weights, whose experts then release nothing and whose
    direct reload stays allowed."""
    monkeypatch.setattr(
        current_platform, "has_device_capability", lambda c: capability >= c
    )
    flashinfer_backends = {
        NvFp4MoeBackend.FLASHINFER_TRTLLM,
        NvFp4MoeBackend.FLASHINFER_CUTLASS,
        NvFp4MoeBackend.FLASHINFER_CUTEDSL,
    }
    for backend in NvFp4MoeBackend:
        assert nvfp4_oracle.runs_on_sm80_kernels(backend) is (
            capability < 90 and backend in flashinfer_backends
        )


@pytest.mark.parametrize("capability", [80, 89, 90, 100])
def test_mxfp4_runs_on_sm80_kernels_below_sm90(monkeypatch, capability):
    """FlashInfer's MXFP4 backends run on packed weights below SM90 only: SM90 and
    above keep SM100's weights. The CUTLASS experts' packed weights hold the
    checkpoint's too, so they release them, which direct reload cannot allow;
    TRT-LLM's are views of them."""
    monkeypatch.setattr(
        current_platform, "has_device_capability", lambda c: capability >= c
    )
    cutlass = {
        Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_BF16,
        Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_MXFP8,
    }
    for backend in Mxfp4MoeBackend:
        packed = capability < 90 and (
            backend in cutlass or backend in mxfp4_oracle.TRTLLM_BACKENDS
        )
        assert mxfp4_oracle._runs_on_sm80_kernels(backend) is packed
        assert mxfp4_oracle.releases_checkpoint_weights(backend) is (
            packed and backend in cutlass
        )


def test_hpc_clamp_rejected_during_backend_selection():
    """Exclude HPC before selection so automatic mode can use another kernel."""
    from vllm.model_executor.layers.fused_moe.hpc_moe import HPCExperts

    config = make_dummy_moe_config(hidden_dim=128, intermediate_size=128)
    config.swiglu_limit = 10.0
    supported, reason = HPCExperts.is_supported_config(
        HPCExperts,
        config,
        kFp8Static128BlockSym,
        kFp8Dynamic128Sym,
        HPCExperts.activation_format(),
    )
    assert not supported
    assert reason is not None and "SwiGLU clamp" in reason


@pytest.mark.parametrize("in_dtype", [torch.bfloat16, torch.float16])
def test_aiter_unquantized_clamp_requires_bf16(in_dtype):
    """AITER drops (or rejects) the clamp for unquantized fp16, so selection
    must exclude it there and leave bf16 to its other checks."""
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        AiterUnquantizedExperts,
    )

    config = make_dummy_moe_config(
        hidden_dim=128, intermediate_size=128, in_dtype=in_dtype
    )
    config.swiglu_limit = 10.0
    supported, reason = AiterUnquantizedExperts.is_supported_config(
        AiterUnquantizedExperts,
        config,
        None,
        None,
        AiterUnquantizedExperts.activation_format(),
    )
    clamp_rejected = not supported and "SwiGLU clamp" in (reason or "")
    assert clamp_rejected == (in_dtype == torch.float16)


def test_fp8_weights_without_prepare_hook_are_unchanged():
    """`prepare_fp8_weights` is optional: experts without it keep the loaded
    weights."""
    assert not hasattr(TritonExperts, "prepare_fp8_weights")
    weights = (
        torch.empty(2, 16, 4),
        torch.empty(2, 4, 8),
        torch.ones(2),
        torch.ones(2),
    )
    converted = convert_to_fp8_moe_kernel_format(
        TritonExperts, torch.nn.Module(), *weights, None, None
    )
    assert all(a is b for a, b in zip(converted, weights, strict=True))


# These consume the checkpoint layout as is.
_MXFP4_PASSTHROUGH_BACKENDS = (Mxfp4MoeBackend.XPU, Mxfp4MoeBackend.EMULATION)
# Still converted by `convert_gpt_oss_weight_to_mxfp4_moe_kernel_format`.
_MXFP4_GPT_OSS_CONVERTED_BACKENDS = (
    Mxfp4MoeBackend.AITER_MXFP4_MXFP4,
    Mxfp4MoeBackend.AITER_TRITON_MXFP4_MXFP4,
    Mxfp4MoeBackend.AITER_MXFP4_FP8,
)


@pytest.mark.parametrize(
    "backend",
    [
        b
        for b in Mxfp4MoeBackend
        if b != Mxfp4MoeBackend.NONE and b not in _MXFP4_GPT_OSS_CONVERTED_BACKENDS
    ],
    ids=lambda b: b.name,
)
def test_mxfp4_experts_define_prepare_hook(backend):
    """Weight conversion asserts `prepare_mxfp4_weights` at load time, which CPU
    CI never reaches for GPU backends, so check every experts class here."""
    for experts_cls in backend_to_kernel_cls(backend):
        assert hasattr(experts_cls, "prepare_mxfp4_weights"), experts_cls.__name__


@pytest.mark.parametrize("backend", _MXFP4_PASSTHROUGH_BACKENDS, ids=lambda b: b.name)
def test_mxfp4_passthrough_experts_keep_checkpoint_weights(backend):
    weights = (
        torch.empty(2, 16, 4, dtype=torch.uint8),
        torch.empty(2, 8, 4, dtype=torch.uint8),
        torch.empty(2, 16, 1, dtype=torch.uint8),
        torch.empty(2, 8, 1, dtype=torch.uint8),
        torch.zeros(2, 16),
        torch.zeros(2, 8),
    )
    for experts_cls in backend_to_kernel_cls(backend):
        converted = convert_weight_to_mxfp4_moe_kernel_format(
            backend, experts_cls, torch.nn.Module(), *weights
        )
        assert all(a is b for a, b in zip(converted, weights, strict=True))


@pytest.mark.parametrize("capability", [89, 90, 100], ids=["sm89", "sm90", "sm100"])
@pytest.mark.parametrize("in_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "backend",
    [NvFp4MoeBackend.FLASHINFER_TRTLLM, NvFp4MoeBackend.FLASHINFER_CUTLASS],
    ids=lambda b: b.name,
)
def test_nvfp4_static_sm80_dispatch_unquantized(
    backend, in_dtype, capability, monkeypatch
):
    """Below SM90 the SM80 kernels quantize the static NVFP4 input themselves, so
    all2all must carry it 16-bit, by the same test the experts use; SM90's wgmma
    kernels take it quantized, as SM100's."""
    monkeypatch.setattr(
        current_platform, "has_device_capability", lambda c: capability >= c
    )
    captured: dict = {}

    def fake_make_moe_kernel(*args, prepare_finalize_kwargs, **kwargs):
        captured.update(prepare_finalize_kwargs)

    monkeypatch.setattr(nvfp4_oracle, "make_moe_kernel", fake_make_moe_kernel)
    moe_config = make_dummy_moe_config(in_dtype=in_dtype)
    quant_config = SimpleNamespace(quant_dtype="nvfp4", use_nvfp4_w4a16=False)
    for experts_cls in nvfp4_oracle.backend_to_kernel_cls(backend):
        make_nvfp4_moe_kernel(quant_config, moe_config, experts_cls, backend)
        unquantized = capability < 90 and (
            backend == NvFp4MoeBackend.FLASHINFER_CUTLASS or in_dtype == torch.bfloat16
        )
        assert captured["input_dtype"] == (in_dtype if unquantized else None)
