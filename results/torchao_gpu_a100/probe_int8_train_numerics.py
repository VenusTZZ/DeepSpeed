"""Numerical check for the TorchAO int8_training forward/dx/dw path.

Compares the custom INT8 Linear against a BF16 reference on a small shape where
dx and dw are both exercised. Run from the repository root.
"""

import json

import torch

from deepspeed.runtime.quantization.int8_training import (_Int8FrozenLinear, _Int8TrainableLinear,
                                                          _quantize_weight_for_dx, _quantize_weight_for_forward)


def rel(actual, expected):
    return float((actual.double() - expected).norm() / expected.norm())


def main():
    torch.manual_seed(0)
    M, K, N = 8, 16, 32
    dtype = torch.bfloat16
    w = torch.randn(N, K, device="cuda", dtype=dtype)
    x = torch.randn(M, K, device="cuda", dtype=dtype, requires_grad=True)
    grad = torch.randn(M, N, device="cuda", dtype=dtype)

    xr = x.detach().clone().requires_grad_()
    wr = w.detach().clone().requires_grad_()
    yr = xr @ wr.t()
    yr.backward(grad)

    wq_f, ws_f = _quantize_weight_for_forward(w)
    wq_dx, ws_dx = _quantize_weight_for_dx(w)
    xf = x.detach().clone().requires_grad_()
    yf = _Int8FrozenLinear.apply(xf, wq_f, ws_f, wq_dx, ws_dx, None)
    yf.backward(grad)

    xt = x.detach().clone().requires_grad_()
    wt = w.detach().clone().requires_grad_()
    yt = _Int8TrainableLinear.apply(xt, wt, None)
    yt.backward(grad)

    result = {
        "frozen": {
            "output_rel": rel(yf, yr.double()),
            "dx_rel": rel(xf.grad, xr.grad.double()),
        },
        "trainable": {
            "output_rel": rel(yt, yr.double()),
            "dx_rel": rel(xt.grad, xr.grad.double()),
            "dw_rel": rel(wt.grad, wr.grad.double()),
        },
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
