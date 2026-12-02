# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""Registry of TorchAO training formats that DeepSpeed can drive.

A format owns two things: how one format's JSON recipe is validated, and how that recipe turns
into a TorchAO config object. DeepSpeed keeps module selection, AutoEP routing and the conversion
lifecycle, so adding a format is a registration instead of another branch in the converter, the
config schema or the engine. Built-in formats live in ``deepspeed.runtime.quantization.formats``,
one module per format, and register themselves when that package is imported.
"""

from dataclasses import dataclass
from typing import Any, Callable


def _identity_recipe(config: dict) -> dict:
    return dict(config or {})


def _config_policy(recipe: dict) -> dict:
    """Default policy location: the ``config`` sub-dict of the format section."""
    return dict(recipe.get("config") or {})


@dataclass(frozen=True)
class TorchAOFormat:
    """One TorchAO training format and the engine options it supports.

    ``parse_recipe`` receives the raw ``torchao.<format>`` dict and returns the normalized one.
    ``policy_from_recipe`` extracts the quantization policy from a normalized recipe, so formats
    that keep their policy outside a ``config`` sub-dict need no branch in module selection.
    ``build_recipe`` receives ``(policy, has_linear, has_experts, device)`` and returns the
    TorchAO config object for one group of selected modules.
    ``legacy_module_attributes`` lists ``(linear, grouped)`` engine attributes that configs and
    checkpoints written against a format-specific entry point still read.
    """

    name: str
    build_recipe: Callable[[dict, bool, bool, Any], Any]
    parse_recipe: Callable[[dict], dict] = _identity_recipe
    policy_from_recipe: Callable[[dict], dict] = _config_policy
    supports_experts: bool = False
    requires_bf16: bool = True
    max_zero_stage: int = 2
    supports_pipeline: bool = False
    supports_autotp: bool = False
    supports_custom_mpu: bool = False
    supports_explicit_moe: bool = False
    legacy_module_attributes: tuple[tuple[str, str], ...] = ()


_FORMATS: dict[str, TorchAOFormat] = {}


def register_torchao_format(spec: TorchAOFormat) -> TorchAOFormat:
    _FORMATS[spec.name] = spec
    return spec


def registered_torchao_formats() -> tuple[str, ...]:
    return tuple(_FORMATS)


def get_torchao_format(name: str) -> TorchAOFormat:
    try:
        return _FORMATS[name]
    except KeyError:
        raise RuntimeError(f"Unknown TorchAO training format {name!r}; registered formats are "
                           f"{sorted(_FORMATS)}") from None


# Importing the package discovers the built-in formats; it stays a single line so a new format is
# a new module there, never an edit here. Keep it last: those modules import this one back.
from . import formats  # noqa: E402,F401
