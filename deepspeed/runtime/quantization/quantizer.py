# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""Internal training quantizer selection and conversion lifecycle."""

from abc import ABC, abstractmethod

from deepspeed.runtime.quantization.torchao_formats import get_torchao_format


class TrainingQuantizer(ABC):
    """An adapter for an opt-in training quantization backend."""

    convert_after_device_placement: bool

    def __init__(self, config):
        self.config = config

    @abstractmethod
    def validate_environment(self, engine, model):
        """Reject incompatible training options before mutating the model."""

    @abstractmethod
    def convert(self, engine, model):
        """Apply backend conversion after AutoEP and before optimizer setup."""


class SubchannelQuantizer(TrainingQuantizer):
    # The existing converter installs module overrides before device placement.
    convert_after_device_placement = False

    def validate_environment(self, engine, model):
        if engine.pipeline_parallelism:
            raise ValueError("quantization.subchannel does not support PipelineModule yet.")
        if engine.autotp_size() > 1:
            raise ValueError("quantization.subchannel does not support AutoTP yet: the tensor-parallel layers "
                             "replace nn.Linear and would run unquantized.")

    def convert(self, engine, model):
        from .subchannel import convert_to_subchannel_quantization

        convert_to_subchannel_quantization(model, self.config)


class TorchAOQuantizer(TrainingQuantizer):
    """Drive whichever TorchAO format the config selects.

    Everything specific to one format lives in its registry entry
    (``deepspeed.runtime.quantization.torchao_formats``): the engine checks the declared
    capabilities here and hands the module selection to the shared converter.
    """

    # AO selects and converts BF16 modules on their target device.
    convert_after_device_placement = True

    def validate_environment(self, engine, model):
        from deepspeed.moe.layer import MoE

        format_name = self.config.enabled_format
        spec = get_torchao_format(format_name)

        if spec.requires_bf16 and not engine.bfloat16_enabled():
            raise RuntimeError(f"{format_name} training requires BF16 model parameters")
        if engine.pipeline_parallelism and not spec.supports_pipeline:
            raise RuntimeError(f"{format_name} training has not been validated with DeepSpeed PipelineModule")
        if engine.autotp_size() > 1 and not spec.supports_autotp:
            raise RuntimeError(f"{format_name} training has not been validated with DeepSpeed AutoTP")
        if engine.mpu is not None and not spec.supports_custom_mpu:
            raise RuntimeError(f"{format_name} training has not been validated with a custom model-parallel unit")
        if not spec.supports_explicit_moe and any(isinstance(module, MoE) for module in model.modules()):
            raise RuntimeError(f"{format_name} experts require AutoEP, not the explicit DeepSpeed MoE layer")
        if engine.zero_optimization_stage() > spec.max_zero_stage:
            raise RuntimeError(f"{format_name} supports DeepSpeed ZeRO stages 0 to {spec.max_zero_stage} only")

    def convert(self, engine, model):
        from deepspeed.runtime.torchao import configure_torchao

        format_name = self.config.enabled_format
        spec = get_torchao_format(format_name)
        linears, experts = configure_torchao(model, format_name, self.config.recipe(), engine.device)
        engine.trainable_quantized_module_names = linears
        engine.trainable_quantized_grouped_module_names = experts
        # Legacy names: configs and checkpoints written against a format-specific entry point.
        for linear_attribute, grouped_attribute in spec.legacy_module_attributes:
            setattr(engine, linear_attribute, linears)
            setattr(engine, grouped_attribute, experts)


_QUANTIZERS = {
    "torchao": TorchAOQuantizer,
    "subchannel": SubchannelQuantizer,
}


def create_training_quantizer(config):
    for name, quantizer in _QUANTIZERS.items():
        backend_config = getattr(config, name)
        if backend_config.enabled:
            return quantizer(backend_config)
    return None
