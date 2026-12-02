# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""INT8 recipe for TorchAO quantization-aware training (fake quantization, any device)."""

from deepspeed.runtime.config import DeepSpeedConfigError
from deepspeed.runtime.quantization.torchao_formats import TorchAOFormat, register_torchao_format

NAME = "int8"

DEFAULT_RECIPE = {
    "enabled": False,
    "module_name_patterns": (),
    "min_numel": 0,
    "expected_module_count": None,
    "granularity": "per_channel",
    "group_size": None,
    "is_symmetric": True,
    "step": "prepare",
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
    min_numel = result["min_numel"]
    if isinstance(min_numel, bool) or not isinstance(min_numel, int) or min_numel < 0:
        raise DeepSpeedConfigError(f"'{NAME}.min_numel' must be a non-negative integer")
    expected_count = result["expected_module_count"]
    if expected_count is not None and (isinstance(expected_count, bool) or not isinstance(expected_count, int)
                                       or expected_count <= 0):
        raise DeepSpeedConfigError(f"'{NAME}.expected_module_count' must be a positive integer or null")
    if result["granularity"] not in ("per_token", "per_channel", "per_group"):
        raise DeepSpeedConfigError(f"'{NAME}.granularity' must be 'per_token', 'per_channel' or 'per_group'")
    group_size = result["group_size"]
    if group_size is not None and (isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0):
        raise DeepSpeedConfigError(f"'{NAME}.group_size' must be a positive integer or null")
    if result["granularity"] == "per_group" and group_size is None:
        raise DeepSpeedConfigError(f"'{NAME}.group_size' is required when granularity is 'per_group'")
    if result["granularity"] != "per_group" and group_size is not None:
        raise DeepSpeedConfigError(f"'{NAME}.group_size' only applies to granularity 'per_group'")
    if not isinstance(result["is_symmetric"], bool):
        raise DeepSpeedConfigError(f"'{NAME}.is_symmetric' must be a boolean")
    if result["step"] != "prepare":
        raise DeepSpeedConfigError(f"'{NAME}.step' must be 'prepare' for training")
    result["module_name_patterns"] = tuple(patterns)
    return result


POLICY_KEYS = ("granularity", "group_size", "is_symmetric", "step")


def policy_from_recipe(recipe):
    """INT8 keeps its policy flat in the format section instead of a nested ``config``."""
    return {key: recipe[key] for key in POLICY_KEYS if key in recipe}


def build_recipe(policy, has_linear, has_experts, device):
    import torch
    from torchao.quantization.qat import IntxFakeQuantizeConfig, QATConfig

    if has_experts and not has_linear:
        raise RuntimeError("int8 QAT has no TorchAO handler for DeepSpeed GroupedExperts; "
                           "select nn.Linear modules or use a format that supports experts")
    recipe = policy or {}
    group_size = recipe.get("group_size")
    weight = IntxFakeQuantizeConfig(torch.int8,
                                    granularity=recipe.get("granularity", "per_channel"),
                                    group_size=group_size,
                                    is_symmetric=recipe.get("is_symmetric", True))
    return QATConfig(weight_config=weight, step=recipe.get("step", "prepare"))


FORMAT = register_torchao_format(
    TorchAOFormat(name=NAME,
                  build_recipe=build_recipe,
                  parse_recipe=parse_recipe,
                  policy_from_recipe=policy_from_recipe,
                  supports_experts=False,
                  requires_bf16=False,
                  max_zero_stage=3,
                  supports_pipeline=False,
                  supports_autotp=False,
                  supports_custom_mpu=False,
                  supports_explicit_moe=False))
