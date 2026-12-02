# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""HiFloat8 recipe: DeepSpeed's config schema for it and the Ascend TorchAO config it builds."""

import re

from deepspeed.runtime.config import DeepSpeedConfigError
from deepspeed.runtime.quantization.torchao_formats import TorchAOFormat, register_torchao_format

NAME = "hifloat8"

# Configs and checkpoints written against the HiFloat8-only entry point read these engine attributes.
LEGACY_MODULE_ATTRIBUTES = (("hifloat8_converted_module_names", "hifloat8_grouped_module_names"), )

DEFAULT_RECIPE = {
    "enabled": False,
    "backend": "torchao",
    "module_name_patterns": (),
    "min_numel": 0,
    "expected_module_count": None,
    "config": None,
    "module_configs": None,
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
        raise DeepSpeedConfigError("'hifloat8.enabled' must be a boolean")
    if result["backend"] == "torchao_npu":
        result["backend"] = "torchao"
    if result["backend"] != "torchao":
        raise DeepSpeedConfigError("'hifloat8.backend' must be 'torchao'; the legacy torch_npu helper was removed")
    policy = result["config"]
    if policy is not None:
        if not isinstance(policy, dict):
            raise DeepSpeedConfigError("'hifloat8.config' must be an object or null")
    module_configs = result["module_configs"]
    if module_configs is not None:
        if not isinstance(module_configs, dict):
            raise DeepSpeedConfigError("'hifloat8.module_configs' must be an object or null")
        for selector, recipe in module_configs.items():
            if not isinstance(selector, str):
                raise DeepSpeedConfigError("'hifloat8.module_configs' keys must be module names or re: patterns")
            if recipe is not None and not isinstance(recipe, dict):
                raise DeepSpeedConfigError(f"HiFloat8 recipe for {selector!r} must be an object or null")
            if selector.startswith("re:"):
                try:
                    re.compile(selector[3:])
                except re.error as error:
                    raise DeepSpeedConfigError(
                        f"Invalid HiFloat8 module_configs regex {selector!r}: {error}") from error
    patterns = result["module_name_patterns"]
    if not isinstance(patterns,
                      (list, tuple)) or not all(isinstance(pattern, str) and pattern for pattern in patterns):
        raise DeepSpeedConfigError("'hifloat8.module_name_patterns' must be a list of non-empty strings")
    if result["enabled"] and not patterns and not module_configs:
        raise DeepSpeedConfigError("HiFloat8 requires module_name_patterns or module_configs when enabled")
    min_numel = result["min_numel"]
    if isinstance(min_numel, bool) or not isinstance(min_numel, int) or min_numel < 0:
        raise DeepSpeedConfigError("'hifloat8.min_numel' must be a non-negative integer")
    expected_count = result["expected_module_count"]
    if expected_count is not None and (isinstance(expected_count, bool) or not isinstance(expected_count, int)
                                       or expected_count <= 0):
        raise DeepSpeedConfigError("'hifloat8.expected_module_count' must be a positive integer or null")
    result["module_name_patterns"] = tuple(patterns)
    return result


def build_recipe(policy, has_linear, has_experts, device):
    """Ask the device for the AO config class; only Ascend exports HiFloat8 today."""
    import torch

    from deepspeed.accelerator import get_accelerator

    accelerator = get_accelerator()
    config_class = accelerator.get_training_quantization_config(NAME)
    if config_class is None or torch.device(device).type != accelerator.device_name():
        raise RuntimeError(f"No {NAME} training backend for {device}")
    # Preserve the ranges earlier DeepSpeed JSON files relied on; AO's own defaults differ.
    ranges = {"input_dst_type_max": 15, "weight_dst_type_max": 15, "grad_dst_type_max": 224}
    ranges.update(policy or {})
    return config_class.from_dict({
        "linear": ranges if has_linear else None,
        "grouped": ranges if has_experts else None
    })


FORMAT = register_torchao_format(
    TorchAOFormat(name=NAME,
                  build_recipe=build_recipe,
                  parse_recipe=parse_recipe,
                  supports_experts=True,
                  requires_bf16=True,
                  max_zero_stage=2,
                  supports_pipeline=False,
                  supports_autotp=False,
                  supports_custom_mpu=False,
                  supports_explicit_moe=False,
                  legacy_module_attributes=LEGACY_MODULE_ATTRIBUTES))
