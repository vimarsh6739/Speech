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

"""CTC loss over sequence-packed log probabilities.

The log probabilities of a packed batch are one token-flat ``(T_total, D)`` buffer,
utterance ``b`` at the rows ``[cu_seqlens[b], cu_seqlens[b + 1])``.
The forward and reverse read that buffer and write the gradient in the same layout,
so the loss needs neither the padded ``(B, T, D)`` copy that ``torch.nn.functional.ctc_loss`` takes
nor its padded gradient.

One program per utterance walks the utterance's frames.
The forward program runs the alpha recursion over the extended label sequence
``blank, l_1, blank, l_2, ..., l_U, blank`` (``S = 2 U + 1`` states, one lane per state)
and stores every alpha row into ``(T_total, S_max)``, as the padded kernel stores its ``(B, T, S)`` alphas.
VTC differentiates the alpha program in combined reverse mode. Each
frame contributes its log partition function when replaying in logit
coordinates. This recovers the logit gradient expected by the padded
CTC operator, including the classes absent from the label sequence.
The reverse does not need the global alpha rows.

The design follows RETURNN's packed full-sum loss
(``ctc_loss_packed`` and ``FastBaumWelchPackedOp`` in ``returnn/torch/util/native_op.py`` and ``returnn/native_op.py``
of https://github.com/rwth-i6/returnn):
the scores are addressed in the token-flat buffer through per-sequence start offsets,
the posteriors are scattered back into a buffer of the same layout,
the gradient is ``exp(log_probs) - posterior`` masked per frame,
the shapes are static (no host synchronization in the kernels, so a CUDA graph can capture them),
and the state count follows the longest target of the batch rather than the width of the targets buffer,
so an over-allocated buffer costs nothing (RETURNN's content-sized FSA edge layout).
The CTC topology is built into the recursion instead of a generic FSA edge list.
Each program walks the frames of its own utterance instead of frame-wise kernels over all edges of the batch.
"""

import torch
import triton
import triton.language as tl
from torch import Tensor

__all__ = ["PACKED_CTC_LOSS_DTYPES", "packed_ctc_loss"]

# the dtypes the kernels read; the recursion runs in float32 either way
PACKED_CTC_LOSS_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def packed_ctc_loss(
    log_probs: Tensor,
    cu_seqlens: Tensor,
    lengths: Tensor,
    targets: Tensor,
    target_lengths: Tensor,
    *,
    blank: int,
    zero_infinity: bool = False,
    bounded: bool = False,
) -> Tensor:
    """CTC loss per utterance over token-flat log probabilities.

    Same semantics as ``torch.nn.functional.ctc_loss`` with ``reduction="none"``:
    the loss of an utterance that cannot be aligned is ``inf``,
    or zero with ``zero_infinity``, which also zeroes its gradient,
    and the gradient is the one with respect to the logits of a ``log_softmax``.
    The label scatter of the backward uses atomic adds,
    so the summation order of repeated labels varies between runs,
    as it does in the padded CUDA kernel.

    Args:
        log_probs: log probabilities of all utterances concatenated along time, shape ``(T_total, D)``
            with the blank among the ``D`` classes; float32, bfloat16 or float16, computed in float32.
        cu_seqlens: cumulative frame counts, shape ``(B + 1,)``, integer.
        lengths: frames per utterance, shape ``(B,)``, integer.
        targets: padded target ids, shape ``(B, U)``, integer.
        target_lengths: target ids per utterance, shape ``(B,)``, integer, between 0 and ``U``
            (checked outside a CUDA graph capture, where no host read is possible).
        blank: index of the blank class.
        zero_infinity: replace an infinite loss and its gradient by zero.
        bounded: capacity mode: ``log_probs`` holds slack rows after the utterances and ``targets`` is
            padded to the target capacity; the host checks are skipped and the width sizes the states.

    Returns:
        The loss per utterance, shape ``(B,)``, float32.
    """
    if log_probs.ndim != 2:
        raise ValueError(f"log_probs must have shape (T_total, D), got {tuple(log_probs.shape)}.")
    if not log_probs.is_cuda:
        raise RuntimeError("The packed CTC loss kernel requires CUDA tensors.")
    if log_probs.dtype not in PACKED_CTC_LOSS_DTYPES:
        raise TypeError(f"log_probs must be float32, bfloat16 or float16, got {log_probs.dtype}.")
    batch_size = lengths.numel()
    if cu_seqlens.shape != (batch_size + 1,):
        raise ValueError(f"cu_seqlens must have shape ({batch_size + 1},), got {tuple(cu_seqlens.shape)}.")
    if targets.ndim != 2 or targets.shape[0] != batch_size:
        raise ValueError(f"targets must have shape ({batch_size}, U), got {tuple(targets.shape)}.")
    if target_lengths.shape != (batch_size,):
        raise ValueError(f"target_lengths must have shape ({batch_size},), got {tuple(target_lengths.shape)}.")
    if not 0 <= blank < log_probs.shape[1]:
        raise ValueError(f"blank must be a class index below {log_probs.shape[1]}, got {blank}.")
    # The host checks of the padded kernel (no negative length, none beyond the targets width),
    # and the longest target sizes the states, so that an over-allocated targets buffer costs nothing.
    # A graph capture cannot sync: there the width stands in, and the sampler guarantees the bounds.
    longest = targets.shape[1]
    if batch_size and not bounded and not torch.cuda.is_current_stream_capturing():
        shortest, longest = (int(bound) for bound in torch.aminmax(target_lengths))
        if shortest < 0:
            raise ValueError(f"target_lengths must not be negative, got {shortest}.")
        if longest > targets.shape[1]:
            raise ValueError(f"target_lengths must not exceed the targets width {targets.shape[1]}, got {longest}.")
    return _PackedCTCLoss.apply(
        log_probs.contiguous(),
        cu_seqlens.contiguous(),
        lengths.contiguous(),
        targets.contiguous(),
        target_lengths.contiguous(),
        blank,
        zero_infinity,
        2 * longest + 1,
    )


class _PackedCTCLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, log_probs, cu_seqlens, lengths, targets, target_lengths, blank, zero_infinity, num_states_max):
        batch_size, target_width = targets.shape
        alpha = torch.empty((log_probs.shape[0], num_states_max), device=log_probs.device, dtype=torch.float32)
        loss = torch.empty((batch_size,), device=log_probs.device, dtype=torch.float32)
        if batch_size:
            _alpha_kernel[(batch_size,)](
                log_probs,
                cu_seqlens,
                lengths,
                targets,
                target_lengths,
                alpha,
                loss,
                log_probs.shape[1],
                target_width,
                num_states_max,
                blank,
                BLOCK_S=_state_block(num_states_max),
                FRAME_BOUND=triton.next_power_of_2(max(log_probs.shape[0], 1)),
                num_warps=_num_warps(num_states_max),
            )
        ctx.save_for_backward(log_probs, cu_seqlens, lengths, targets, target_lengths, loss)
        ctx.blank = blank
        ctx.zero_infinity = zero_infinity
        ctx.num_states_max = num_states_max
        if zero_infinity:
            return torch.where(torch.isposinf(loss), 0.0, loss)
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        log_probs, cu_seqlens, lengths, targets, target_lengths, loss = ctx.saved_tensors
        batch_size, target_width = targets.shape
        num_states_max = ctx.num_states_max
        # zeros, not empty: a frame outside every utterance (a gapped layout) has no gradient
        grad = torch.zeros(log_probs.shape, device=log_probs.device, dtype=torch.float32)
        if batch_size and log_probs.numel():
            import vtc

            # Match the FP32 recursion and gradient accumulation for reduced-precision storage.
            logits = log_probs.float()
            if not targets.numel():
                # No label can be read. Give VTC a distinct storage range for this unused pointer.
                targets = targets.new_empty(1)
            seed = grad_output.contiguous().float()
            if ctx.zero_infinity:
                seed = torch.where(torch.isposinf(loss), 0.0, seed)
            reverse = vtc.autodiff(
                _alpha_kernel,
                fast_math=True,
                strong_zero=True,
                zeroed_grad_args=("log_probs_ptr",),
            )
            block_d = min(1024, triton.next_power_of_2(log_probs.shape[1]))
            reverse[(batch_size,)](
                vtc.Duplicated(logits, grad),
                vtc.Const(cu_seqlens),
                vtc.Const(lengths),
                vtc.Const(targets),
                vtc.Const(target_lengths),
                None,
                vtc.DuplicatedNoNeed.from_seed(seed),
                log_probs.shape[1],
                target_width,
                num_states_max,
                ctx.blank,
                BLOCK_S=_state_block(num_states_max),
                FRAME_BOUND=triton.next_power_of_2(max(log_probs.shape[0], 1)),
                BLOCK_D=block_d,
                CLASS_BLOCKS=triton.cdiv(log_probs.shape[1], block_d),
                base_ptr=vtc.Const(log_probs),
                num_warps=_num_warps(num_states_max),
            )
        return grad.to(log_probs.dtype), None, None, None, None, None, None, None


def _state_block(num_states_max: int) -> int:
    return max(16, triton.next_power_of_2(num_states_max))


def _num_warps(num_states_max: int) -> int:
    return 4 if num_states_max <= 512 else 8


@triton.jit
def _logsumexp3(a, b, c):
    peak = tl.maximum(tl.maximum(a, b), c)
    finite_peak = tl.where(peak == float("-inf"), 0.0, peak)
    total = tl.exp(a - finite_peak) + tl.exp(b - finite_peak) + tl.exp(c - finite_peak)
    # log(0) is -inf. An impossible alignment has undefined derivatives unless its seed is masked.
    return finite_peak + tl.log(total)


@triton.jit
def _extended_labels(targets_ptr, b, target_width, state, valid, blank):
    """``l'_s``: the blank at even states, ``targets[b, (s - 1) // 2]`` at odd states; blank beyond the utterance."""
    is_label = valid & (state % 2 == 1)
    return tl.load(targets_ptr + b * target_width + (state - 1) // 2, mask=is_label, other=blank).to(tl.int32)


@triton.jit
def _frame_log_probs(log_probs_ptr, row, num_classes, label, valid):
    return tl.load(log_probs_ptr + row * num_classes + label, mask=valid, other=float("-inf")).to(tl.float32)


@triton.jit
def _alpha_kernel(
    log_probs_ptr,
    cu_seqlens_ptr,
    lengths_ptr,
    targets_ptr,
    target_lengths_ptr,
    alpha_ptr,
    loss_ptr,
    num_classes,
    target_width,
    num_states_max,
    blank,
    BLOCK_S: tl.constexpr,
    FRAME_BOUND: tl.constexpr,
    BLOCK_D: tl.constexpr = 1024,
    CLASS_BLOCKS: tl.constexpr = 1,
    base_ptr=None,
):
    b = tl.program_id(0)
    start = tl.load(cu_seqlens_ptr + b).to(tl.int64)
    num_frames = tl.minimum(tl.load(lengths_ptr + b).to(tl.int32), FRAME_BOUND)
    num_labels = tl.load(target_lengths_ptr + b).to(tl.int32)
    num_states = 2 * num_labels + 1
    state = tl.arange(0, BLOCK_S)
    valid = state < num_states
    label = _extended_labels(targets_ptr, b, target_width, state, valid, blank)
    # the skip over the blank between two different labels; a target id equal to the blank is a label like any other,
    # as in the padded kernel
    label_before = tl.gather(label, tl.maximum(state - 2, 0), 0)
    can_skip = valid & (state >= 2) & (state % 2 == 1) & (label != label_before)

    if num_frames <= 0:
        tl.store(loss_ptr + b, tl.where(num_labels == 0, 0.0, float("inf")))
        return

    # the paths start in the first blank or the first label
    # Add log transition weights, including log(0) for excluded starts and ends.
    initial = tl.where(valid & (state < 2), 0.0, float("-inf"))
    alpha = initial + _frame_log_probs(log_probs_ptr, start, num_classes, label, valid)
    if alpha_ptr is not None:
        tl.store(alpha_ptr + start * num_states_max + state, alpha, mask=valid)
    for t in range(1, num_frames):
        row = start + t
        stay = alpha
        advance = tl.where(state >= 1, tl.gather(alpha, tl.maximum(state - 1, 0), 0), float("-inf"))
        skip = tl.where(can_skip, tl.gather(alpha, tl.maximum(state - 2, 0), 0), float("-inf"))
        alpha = _logsumexp3(stay, advance, skip) + _frame_log_probs(log_probs_ptr, row, num_classes, label, valid)
        alpha = tl.where(valid, alpha, float("-inf"))
        if alpha_ptr is not None:
            tl.store(alpha_ptr + row * num_states_max + state, alpha, mask=valid)
    # the paths end in the last blank or the last label
    terminal = alpha + tl.where(valid & (state >= num_states - 2), 0.0, float("-inf"))
    peak = tl.max(terminal, 0)
    finite_peak = tl.where(peak == float("-inf"), 0.0, peak)
    loss = -(finite_peak + tl.log(tl.sum(tl.exp(terminal - finite_peak), 0)))
    if base_ptr is not None:
        # CTC accepts normalized log probabilities but differentiates w.r.t. logits.
        # For each frame, the NLL in logit coordinates includes log Z(x).
        # Center Z(x) = Z(base) + sum(exp(x) - exp(base)) about the supplied
        # distribution, with Z(base) = 1. This keeps the correction exactly
        # zero at x = base even for rounded BF16 log probabilities.
        # VTC differentiates through x and treats the base distribution as constant.
        for t in range(num_frames):
            row = start + t
            delta = 0.0
            for block in range(CLASS_BLOCKS):
                c = block * BLOCK_D + tl.arange(0, BLOCK_D)
                logits = _frame_log_probs(log_probs_ptr, row, num_classes, c, c < num_classes)
                base = _frame_log_probs(base_ptr, row, num_classes, c, c < num_classes)
                delta += tl.sum(tl.exp(logits) - tl.exp(base), 0)
            loss += tl.log(1.0 + delta)
    tl.store(loss_ptr + b, loss)
