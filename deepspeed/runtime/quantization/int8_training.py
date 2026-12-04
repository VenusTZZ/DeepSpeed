# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""TorchAO INT8 linear training module.

This is the training counterpart of ``Int8DynamicActivationInt8WeightConfig``. It keeps the
BF16 weight parameter and implements the three GEMMs of a Linear with TorchAO's row-wise INT8
quantizer and INT8 matmul kernel:

* forward: INT8 activations x INT8 weight;
* dx: INT8 output gradient x INT8 weight-transpose;
* dw: INT8 transposed input x INT8 transposed output gradient.

The weight is prequantized and cached while it is frozen, which is the LoRA/base-weight case.
When the weight is trainable, all three paths run on the current weight. The arithmetic is
approximate INT8 training, not an exact BF16 backward.
"""

from dataclasses import dataclass

import torch
from torch import nn

from torchao.core.config import AOBaseConfig
from torchao.kernel import int_scaled_matmul
from torchao.prototype.quantized_training.int8 import quantize_int8_rowwise
from torchao.quantization.transform_module import register_quantize_module_handler


def _flat(x):
    return x.reshape(-1, x.shape[-1])


def _quantize_weight_for_forward(weight):
    return quantize_int8_rowwise(weight)


def _quantize_weight_for_dx(weight):
    return quantize_int8_rowwise(weight.t().contiguous())


class _Int8FrozenLinear(torch.autograd.Function):
    """Forward + dx for a frozen weight; no dw is needed."""

    @staticmethod
    def forward(ctx, x, wq_f, ws_f, wq_dx, ws_dx, bias):
        xq, xs = quantize_int8_rowwise(x)
        y = int_scaled_matmul(xq, wq_f.t(), xs.reshape(-1, 1).float()) * ws_f[None, :]
        y = y.to(x.dtype)
        if bias is not None:
            y = y + bias
        ctx.save_for_backward(wq_dx, ws_dx)
        ctx.has_bias = bias is not None
        return y

    @staticmethod
    def backward(ctx, grad):
        wq_dx, ws_dx = ctx.saved_tensors
        gq, gs = quantize_int8_rowwise(grad)
        dx = int_scaled_matmul(gq, wq_dx.t().contiguous(), gs.reshape(-1, 1).float()) * ws_dx[None, :]
        grad_bias = grad.sum(0) if ctx.has_bias else None
        return dx.to(grad.dtype), None, None, None, None, grad_bias


class _Int8TrainableLinear(torch.autograd.Function):
    """Forward + dx + dw for a trainable weight."""

    @staticmethod
    def forward(ctx, x, weight, bias):
        xq, xs = quantize_int8_rowwise(x)
        wq_f, ws_f = _quantize_weight_for_forward(weight)
        wq_dx, ws_dx = _quantize_weight_for_dx(weight)
        y = int_scaled_matmul(xq, wq_f.t(), xs.reshape(-1, 1).float()) * ws_f[None, :]
        y = y.to(x.dtype)
        if bias is not None:
            y = y + bias
        ctx.save_for_backward(x, xq, wq_dx, ws_dx)
        ctx.has_bias = bias is not None
        return y

    @staticmethod
    def backward(ctx, grad):
        x, xq, wq_dx, ws_dx = ctx.saved_tensors
        gq, gs = quantize_int8_rowwise(grad)
        dx = int_scaled_matmul(gq, wq_dx.t().contiguous(), gs.reshape(-1, 1).float()) * ws_dx[None, :]

        xTq, xsT = quantize_int8_rowwise(x.t())
        gTq, gsT = quantize_int8_rowwise(grad.t())
        dw = int_scaled_matmul(xTq, gTq.t(), xsT.reshape(-1, 1).float())
        dw = (dw * gsT[None, :]).t()

        grad_bias = grad.sum(0) if ctx.has_bias else None
        return dx.to(grad.dtype), dw.to(grad.dtype), grad_bias


@dataclass
class Int8TrainingConfig(AOBaseConfig):
    """Marker config consumed by the TorchAO transform below."""


class Int8TrainingLinear(nn.Linear):
    """An nn.Linear whose GEMMs use TorchAO row-wise INT8."""

    def _ensure_frozen_cache(self):
        weight = self.weight
        cache = getattr(self, "_int8_cache", None)
        if cache is not None and cache[0] is weight and cache[1] == weight.device:
            return cache
        wq_f, ws_f = _quantize_weight_for_forward(weight.detach())
        wq_dx, ws_dx = _quantize_weight_for_dx(weight.detach())
        cache = (weight, weight.device, wq_f, ws_f, wq_dx, ws_dx)
        self._int8_cache = cache
        return cache

    def forward(self, input):
        shape = input.shape[:-1]
        x = _flat(input)
        if self.weight.requires_grad:
            y = _Int8TrainableLinear.apply(x, self.weight, self.bias)
        else:
            _, _, wq_f, ws_f, wq_dx, ws_dx = self._ensure_frozen_cache()
            y = _Int8FrozenLinear.apply(x, wq_f, ws_f, wq_dx, ws_dx, self.bias)
        return y.reshape(*shape, self.out_features)


@register_quantize_module_handler(Int8TrainingConfig)
def _int8_training_transform(module, config):
    module.__class__ = Int8TrainingLinear
    return module
