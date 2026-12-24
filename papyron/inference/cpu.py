"""Limit the temporary im2col workspace of the native CPU Conv3d kernel."""

import torch
from torch.nn import functional as F


def slab_forward(layer, x, *, workspace_bytes=64 * 1024**2):
    kernel = layer.kernel_size[0]
    stride = layer.stride[0]
    padding = layer.padding[0]
    depth = (x.shape[2] + 2 * padding - kernel) // stride + 1
    # Size the slab by the approximate number of input-column elements.
    column_bytes = (
        x.element_size()
        * x.shape[1]
        * x.shape[3]
        * x.shape[4]
        * layer.weight[0, 0].numel()
    )
    step = max(1, workspace_bytes // column_bytes)
    if step >= depth:
        return layer._conv_forward(x, layer.weight, layer.bias)
    output = None
    for start in range(0, depth, step):
        stop = min(depth, start + step)
        lo = start * stride - padding
        hi = (stop - 1) * stride - padding + kernel
        slab = x[:, :, max(lo, 0) : min(hi, x.shape[2])]
        if lo < 0 or hi > x.shape[2]:
            slab = F.pad(slab, (0, 0, 0, 0, max(-lo, 0), max(hi - x.shape[2], 0)))
        y = F.conv3d(
            slab,
            layer.weight,
            layer.bias,
            layer.stride,
            (0, *layer.padding[1:]),
            layer.dilation,
            layer.groups,
        )
        if output is None:
            output = x.new_empty((x.shape[0], y.shape[1], depth, *y.shape[3:]))
        output[:, :, start:stop] = y
    return output


def bound_workspace(network):
    from types import MethodType

    for layer in network.modules():
        if (
            isinstance(layer, torch.nn.Conv3d)
            and layer.dilation == (1, 1, 1)
            and layer.padding_mode == "zeros"
            and layer.kernel_size != (1, 1, 1)
        ):
            layer.forward = MethodType(slab_forward, layer)
