# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Channels-last depthwise conv2d with fused bias and per-sample length masking.

Each output position reads a KERNEL_H x KERNEL_W window. With taps (kh, kw):

    in_y = y * STRIDE_H - PAD_H + kh
    in_x = x * STRIDE_W - PAD_W + kw

    out[n, y, x, c] = bias[c] + sum over (kh, kw) of  weight[c, kh, kw] * input[n, in_y, in_x, c]

Input and output are NHWC. ``weight`` keeps nn.Conv2d's own ``(channels, 1, KERNEL_H, KERNEL_W)``
layout which the kernels index as ``(channels, taps)`` with ``tap = kh * KERNEL_W + kw``.

Kernel size, stride and padding are compile-time constants, and the start and end edges pad
independently, so this covers any depthwise geometry ``nn.Conv2d`` expresses.

A program computes POSITION_BLOCK windows at once, CHANNEL_BLOCK channels wide. A *position* is
the output pixel a window produces, its (batch, y, x) flattened onto one axis as
``batch * height * width + y * width + x``; the tile is [POSITION_BLOCK, CHANNEL_BLOCK], windows
down the rows and channels across the columns.

The loop runs over taps, not over windows. At each tap every window in the tile picks up one
term:

    acc += weight[tap] * the input pixel each window reads through that tap

``weight[tap]`` is a single value per channel, shared by all POSITION_BLOCK windows; the pixel it
multiplies differs per window, because the windows sit STRIDE_H and STRIDE_W apart. The tile holds
finished outputs once every tap has been applied.

Windows overlap whenever KERNEL_H exceeds STRIDE_H, so pixels read for one window are reread by
its neighbour, and keeping a block of windows in flight turns those rereads into cache hits.
Channels being contiguous in NHWC makes each row of the tile a single wide load.

The bias is added to the tile before the store, and ``in_lengths``/``out_lengths`` enter the load
and store masks that already bound the reads.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from nemo.collections.asr.parts.triton._vtc import autotune_reverse


def _forward_configs():
    return [
        triton.Config({"POSITION_BLOCK": positions, "CHANNEL_BLOCK": channels}, num_warps=warps)
        for positions in (2, 4, 8)
        for channels in (128, 256)
        for warps in (2, 4)
    ]


@triton.jit
def _decode_position(position, extent_y, extent_x):
    """Split a flat position back into (batch, y, x)."""
    per_image = extent_y * extent_x
    return position // per_image, (position % per_image) // extent_x, position % extent_x


@triton.jit
def _load_tap(weight_ptr, channel, channel_mask, tap: tl.constexpr, TAPS: tl.constexpr):
    """weight is (channels, KERNEL_H * KERNEL_W), channel-major as nn.Conv2d stores it."""
    return tl.load(weight_ptr + channel * TAPS + tap, mask=channel_mask, other=0.0).to(tl.float32)


@triton.jit
def _load_input_at_tap(
    input_ptr,
    batch,
    out_y,
    out_x,
    channel,
    position_mask,
    channel_mask,
    in_height,
    in_width,
    channels,
    valid_height,
    kh: tl.constexpr,
    kw: tl.constexpr,
    STRIDE_H: tl.constexpr,
    STRIDE_W: tl.constexpr,
    PAD_H: tl.constexpr,
    PAD_W: tl.constexpr,
):
    """The input each output position reads through tap (kh, kw); zero at out of bounds and past
    ``valid_height``."""
    in_y = out_y * STRIDE_H - PAD_H + kh
    in_x = out_x * STRIDE_W - PAD_W + kw
    valid = (in_y >= 0) & (in_y < in_height) & (in_y < valid_height) & (in_x >= 0) & (in_x < in_width) & position_mask
    offset = batch * (in_height * in_width * channels) + in_y * (in_width * channels) + in_x * channels
    return tl.load(
        input_ptr + offset[:, None] + channel[None, :], mask=valid[:, None] & channel_mask[None, :], other=0.0
    ).to(tl.float32)


@triton.autotune(configs=_forward_configs(), key=["channels", "in_width"])
@triton.jit
def _forward_kernel(
    input_ptr,
    weight_ptr,
    bias_ptr,
    output_ptr,
    in_length_ptr,
    out_length_ptr,
    channels,
    in_height,
    in_width,
    out_height,
    out_width,
    num_output_positions,
    KERNEL_H: tl.constexpr,
    KERNEL_W: tl.constexpr,
    STRIDE_H: tl.constexpr,
    STRIDE_W: tl.constexpr,
    PAD_H: tl.constexpr,
    PAD_W: tl.constexpr,
    TAPS: tl.constexpr,
    POSITION_BLOCK: tl.constexpr,
    CHANNEL_BLOCK: tl.constexpr,
):
    position = tl.program_id(0) * POSITION_BLOCK + tl.arange(0, POSITION_BLOCK)
    channel = tl.program_id(1) * CHANNEL_BLOCK + tl.arange(0, CHANNEL_BLOCK)
    position_mask = position < num_output_positions
    channel_mask = channel < channels

    batch, out_y, out_x = _decode_position(position, out_height, out_width)
    valid_in_height = tl.load(in_length_ptr + batch, mask=position_mask, other=0)
    valid_out_height = tl.load(out_length_ptr + batch, mask=position_mask, other=0)

    total = tl.load(bias_ptr + channel, mask=channel_mask, other=0.0).to(tl.float32)[None, :] + tl.zeros(
        [POSITION_BLOCK, CHANNEL_BLOCK], tl.float32
    )
    for kh in tl.static_range(KERNEL_H):
        for kw in tl.static_range(KERNEL_W):
            total += _load_tap(weight_ptr, channel, channel_mask, kh * KERNEL_W + kw, TAPS) * _load_input_at_tap(
                input_ptr,
                batch,
                out_y,
                out_x,
                channel,
                position_mask,
                channel_mask,
                in_height,
                in_width,
                channels,
                valid_in_height,
                kh,
                kw,
                STRIDE_H,
                STRIDE_W,
                PAD_H,
                PAD_W,
            )

    # zeros are stored past each sample's valid height
    total = tl.where((out_y < valid_out_height)[:, None], total, 0.0)
    tl.store(
        output_ptr + (position * channels)[:, None] + channel[None, :],
        total.to(output_ptr.dtype.element_ty),
        mask=position_mask[:, None] & channel_mask[None, :],
    )


_backward_kernel = autotune_reverse(_forward_kernel, ("input_ptr", "weight_ptr", "bias_ptr"))


class _DepthwiseConv2d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, weight, bias, in_lengths, out_lengths, geometry, autocast_dtype):
        (
            batch_size,
            channels,
            in_height,
            in_width,
            out_height,
            out_width,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
        ) = geometry
        dtype = features.dtype if autocast_dtype is None else autocast_dtype
        features_cast = features.contiguous().to(dtype)
        weight_cast, bias_cast = weight.to(dtype), bias.to(dtype)
        num_output_positions = batch_size * out_height * out_width
        output = torch.empty((batch_size, out_height, out_width, channels), device=features.device, dtype=dtype)

        def grid(meta):
            return (
                triton.cdiv(num_output_positions, meta["POSITION_BLOCK"]),
                triton.cdiv(channels, meta["CHANNEL_BLOCK"]),
            )

        # Triton launches in the current CUDA context, not on the tensors' device: pin it for the launch
        with torch.cuda.device(features.device):
            _forward_kernel[grid](
                features_cast,
                weight_cast,
                bias_cast,
                output,
                in_lengths,
                out_lengths,
                channels,
                in_height,
                in_width,
                out_height,
                out_width,
                num_output_positions,
                KERNEL_H=kernel_h,
                KERNEL_W=kernel_w,
                STRIDE_H=stride_h,
                STRIDE_W=stride_w,
                PAD_H=pad_h,
                PAD_W=pad_w,
                TAPS=kernel_h * kernel_w,
            )
        # Cloned because callers own the lengths and edit them in place; backward needs the originals.
        ctx.save_for_backward(features_cast, weight_cast, bias_cast, in_lengths.clone(), out_lengths.clone())
        ctx.geometry = geometry
        ctx.param_dtypes = (weight.dtype, bias.dtype)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        features, weight, bias, in_lengths, out_lengths = ctx.saved_tensors
        (
            batch_size,
            channels,
            in_height,
            in_width,
            out_height,
            out_width,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
        ) = ctx.geometry
        # The primal widens its loads to FP32. Widen the already rounded inputs here
        # to accumulate overlapping input windows and shared parameters in FP32.
        grad_input = torch.zeros_like(features, dtype=torch.float32)
        grad_weight = torch.zeros_like(weight, dtype=torch.float32)
        grad_bias = torch.zeros_like(bias, dtype=torch.float32)
        num_output_positions = batch_size * out_height * out_width

        def grid(meta):
            return (
                triton.cdiv(num_output_positions, meta["POSITION_BLOCK"]),
                triton.cdiv(channels, meta["CHANNEL_BLOCK"]),
            )

        if grad_output.numel():
            with torch.cuda.device(features.device):
                _backward_kernel[grid](
                    # Padding can produce output rows even with zero input frames. The
                    # input and its shadow then stay masked, but the bias is still active.
                    input_ptr=features.float() if features.numel() else grad_input.new_empty(1),
                    weight_ptr=weight.float(),
                    bias_ptr=bias.float(),
                    output_ptr=grad_output.contiguous(),
                    in_length_ptr=in_lengths,
                    out_length_ptr=out_lengths,
                    channels=channels,
                    in_height=in_height,
                    in_width=in_width,
                    out_height=out_height,
                    out_width=out_width,
                    num_output_positions=num_output_positions,
                    KERNEL_H=kernel_h,
                    KERNEL_W=kernel_w,
                    STRIDE_H=stride_h,
                    STRIDE_W=stride_w,
                    PAD_H=pad_h,
                    PAD_W=pad_w,
                    TAPS=kernel_h * kernel_w,
                    grad_input_ptr=grad_input if grad_input.numel() else grad_input.new_zeros(1),
                    grad_weight_ptr=grad_weight,
                    grad_bias_ptr=grad_bias,
                )

        weight_dtype, bias_dtype = ctx.param_dtypes
        return (
            grad_input.to(features.dtype),
            grad_weight.to(weight_dtype),
            grad_bias.to(bias_dtype),
            None,  # in_lengths
            None,  # out_lengths
            None,  # geometry
            None,  # autocast_dtype
        )


def dw_conv2d(
    features: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    stride: int | tuple[int, int],
    pad_start: int | tuple[int, int],
    pad_end: int | tuple[int, int],
    in_lengths: torch.Tensor,
    out_lengths: torch.Tensor,
) -> torch.Tensor:
    """Channels-last depthwise conv2d with the bias and the length masking fused in.

    ``in_lengths``/``out_lengths`` fold into the load and store masks that already exist for
    bounds. Height is the masked axis.

    Args:
        features: ``(batch, in_height, in_width, channels)``, channels-last.
        weight: ``(channels, 1, kernel_h, kernel_w)``.
        bias: ``(channels,)``.
        stride: int or ``(stride_h, stride_w)``.
        pad_start: int or ``(pad_h, pad_w)``, padding at the start of each axis.
        pad_end: int or ``(pad_h, pad_w)``, padding at the end.
        in_lengths: ``(batch,)`` integer valid input heights.
        out_lengths: ``(batch,)`` integer valid output heights.

    Returns:
        ``(batch, out_height, out_width, channels)``.

    Raises:
        RuntimeError: if the inputs are not on a CUDA device.
    """
    if not features.is_cuda:
        raise RuntimeError("The depthwise convolution kernel requires CUDA tensors")
    batch_size, in_height, in_width, channels = features.shape
    kernel_h, kernel_w = weight.shape[2], weight.shape[3]
    stride_h, stride_w = (stride, stride) if isinstance(stride, int) else stride
    pad_h, pad_w = (pad_start, pad_start) if isinstance(pad_start, int) else pad_start
    end_h, end_w = (pad_end, pad_end) if isinstance(pad_end, int) else pad_end
    out_height = (in_height + pad_h + end_h - kernel_h) // stride_h + 1
    out_width = (in_width + pad_w + end_w - kernel_w) // stride_w + 1
    geometry = (
        batch_size,
        channels,
        in_height,
        in_width,
        out_height,
        out_width,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
    )
    # Autocast only rewrites aten ops, never a Triton launch, so the cast is done by hand.
    autocast_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else None
    with torch.autocast("cuda", enabled=False):
        return _DepthwiseConv2d.apply(features, weight, bias, in_lengths, out_lengths, geometry, autocast_dtype)
