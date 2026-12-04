# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""TorchAO INT8 dynamic-activation/INT8-weight format for GPU inference.

This is the GPU counterpart of the HiFloat8 format: it uses the same format registry and
``quantization.torchao`` entry point, but selects TorchAO's inference-only
``Int8DynamicActivationInt8WeightConfig``. Activations are quantized per token at runtime and
weights are stored as INT8 with per-output-channel scales. It has no backward implementation, so
it must be used for forward-only (frozen-weight) workloads.
"""

from deepspeed.runtime.config import DeepSpeedConfigError
from deepspeed.runtime.quantization.torchao_formats import TorchAOFormat, register_torchao_format

NAME = "int8_dynamic"

DEFAULT_RECIPE = {
    "enabled": False,
    "module_name_patterns": (),
    "min_numel": 0,
    "expected_module_count": None,
}


def parse_recipe(config):
    if not isinstance(config, dict):
        raise DeepSpeedConfigError(f"'{NAME}' must be an object, got {type(config).__name__}")

    unknown = sorted(set(config) - set(DEFAULT_RECIPE))
    if unknown:
        raise DeepSpeedConfigError(f"Unknown '{NAME}' fields: {unknown}")

    result = dict(DEFAULT_RECIPE)
    result.update(config)
    if not isinstance(result["enabled"], bool):
        raise DeepSpeedConfigError(f"'{NAME}.enabled' must be a boolean")
    patterns = result["module_name_patterns"]
    if not isinstance(patterns,
                      (list, tuple)) or not all(isinstance(pattern, str) and pattern for pattern in patterns):
        raise DeepSpeedConfigError(f"'{NAME}.module_name_patterns' must be a list of non-empty strings")
    if result["enabled"] and not patterns:
        raise DeepSpeedConfigError(f"'{NAME}' requires module_name_patterns when enabled")
    min_numel = result["min_numel"]
    if isinstance(min_numel, bool) or not isinstance(min_numel, int) or min_numel < 0:
        raise DeepSpeedConfigError(f"'{NAME}.min_numel' must be a non-negative integer")
    expected_count = result["expected_module_count"]
    if expected_count is not None and (isinstance(expected_count, bool) or not isinstance(expected_count, int)
                                       or expected_count <= 0):
        raise DeepSpeedConfigError(f"'{NAME}.expected_module_count' must be a positive integer or null")
    result["module_name_patterns"] = tuple(patterns)
    return result


def build_recipe(policy, has_linear, has_experts, device):
    if has_experts:
        raise RuntimeError(f"{NAME} has no TorchAO handler for DeepSpeed GroupedExperts")
    from torchao.quantization import Int8DynamicActivationInt8WeightConfig
    return Int8DynamicActivationInt8WeightConfig()


FORMAT = register_torchao_format(
    TorchAOFormat(name=NAME,
                  build_recipe=build_recipe,
                  parse_recipe=parse_recipe,
                  supports_experts=False,
                  requires_bf16=False,
                  max_zero_stage=3,
                  supports_pipeline=False,
                  supports_autotp=False,
                  supports_custom_mpu=False,
                  supports_explicit_moe=False))
