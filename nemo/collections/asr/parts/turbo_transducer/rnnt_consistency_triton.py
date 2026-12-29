# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

import torch
import triton
import triton.language as tl

from nemo.collections.asr.parts.turbo_transducer.utils_triton import cuda_device_guard


@triton.jit
def _log_softmax(logits_ptr, offsets, mask, compute_dtype: tl.constexpr):
    logits = tl.load(logits_ptr + offsets, mask=mask, other=-float("inf")).to(compute_dtype)
    shifted = logits - tl.max(logits, axis=0)
    return shifted - tl.log(tl.sum(tl.exp(shifted), axis=0))


# Shape-dependent integer arguments are not specialized to avoid recompilation for each new batch shape
@triton.jit(do_not_specialize=["max_source_len", "max_target_len_plus_1"])
def _kl_div_fwd_kernel(
    teacher_logits_ptr,
    student_logits_ptr,
    mask_ptr,
    max_source_len: int,
    max_target_len_plus_1: int,
    num_labels: int,  # vocab size (with blank)
    kl_loss_out_ptr,
    BLOCK_SIZE: tl.constexpr,
    USE_FP64: tl.constexpr,
    SYMMETRIC: tl.constexpr,
    teacher_target_ptr=None,
    student_target_ptr=None,
):
    """
    Forward kernel for KL divergence loss.

    When SYMMETRIC=False: computes KL(P||Q) = sum(P * (log P - log Q))
    When SYMMETRIC=True: computes 0.5 * (KL(P||Q) + KL(Q||P)) = 0.5 * sum((P - Q) * (log P - log Q))

    Calculations are performed in float32 or float64 based on USE_FP64.
    """
    batch_i = tl.program_id(axis=0).to(tl.int64)
    source_i = tl.program_id(axis=1).to(tl.int64)
    target_i = tl.program_id(axis=2).to(tl.int64)

    idx_no_vocab = (batch_i * max_source_len + source_i) * max_target_len_plus_1 + target_i
    mask_value = tl.load(mask_ptr + idx_no_vocab)
    if not mask_value:
        return

    compute_dtype = tl.float64 if USE_FP64 else tl.float32

    # calculate offset in [B, T, U+1, V] tensor
    idx_vocab_start = idx_no_vocab * num_labels
    offsets = idx_vocab_start + tl.arange(0, BLOCK_SIZE)
    mask = tl.arange(0, BLOCK_SIZE) < num_labels
    teacher_log_softmax = _log_softmax(teacher_logits_ptr, offsets, mask, compute_dtype)
    student_log_softmax = _log_softmax(student_logits_ptr, offsets, mask, compute_dtype)
    teacher_softmax = tl.exp(teacher_log_softmax)

    if SYMMETRIC:
        # Each direction uses a detached target, as in kl_loss_torch. Only reverse needs the passive aliases.
        if teacher_target_ptr is not None:
            teacher_softmax = tl.exp(_log_softmax(teacher_target_ptr, offsets, mask, compute_dtype))
            student_softmax = tl.exp(_log_softmax(student_target_ptr, offsets, mask, compute_dtype))
        else:
            student_softmax = tl.exp(student_log_softmax)
        prob_diff = teacher_softmax - student_softmax
        log_prob_diff = teacher_log_softmax - student_log_softmax
        kl_per_vocab = prob_diff * log_prob_diff
        kl_loss_value = 0.5 * tl.sum(tl.where(mask, kl_per_vocab, 0.0), axis=0)
    else:
        # non-symmetric KL: sum(P * (log P - log Q))
        kl_per_vocab = teacher_softmax * (teacher_log_softmax - student_log_softmax)
        kl_loss_value = tl.sum(tl.where(mask, kl_per_vocab, 0.0), axis=0)

    tl.store(kl_loss_out_ptr + idx_no_vocab, kl_loss_value)


def _kl_div_backward(teacher, student, mask, seed, symmetric, *, gradients=None):
    """Accumulate into the joint logits gradient, or return fresh gradients for the standalone loss."""
    import vtc

    if gradients is None:
        d_teacher = torch.zeros_like(teacher) if symmetric else None
        d_student = torch.zeros_like(student)
        zeroed = ("teacher_logits_ptr", "student_logits_ptr") if symmetric else ("student_logits_ptr",)
    else:
        d_teacher, d_student = gradients
        zeroed = ()

    if not student.numel():
        return d_teacher, d_student
    reverse = vtc.autodiff(_kl_div_fwd_kernel, fast_math=True, zeroed_grad_args=zeroed)
    batch, time, labels, vocab = teacher.shape
    with cuda_device_guard(teacher):
        reverse[(batch, time, labels)](
            vtc.Duplicated(teacher, d_teacher) if symmetric else vtc.Const(teacher),
            vtc.Duplicated(student, d_student),
            vtc.Const(mask),
            time,
            labels,
            vocab,
            vtc.DuplicatedNoNeed.from_seed(seed.contiguous()),
            BLOCK_SIZE=triton.next_power_of_2(vocab),
            USE_FP64=teacher.dtype == torch.float64,
            SYMMETRIC=symmetric,
            teacher_target_ptr=vtc.Const(teacher) if symmetric else None,
            student_target_ptr=vtc.Const(student) if symmetric else None,
        )
    return d_teacher, d_student


class FusedKLDivTriton(torch.autograd.Function):
    """
    Function to calculate KL divergence for RNN-T, supporting torch.autograd.

    When symmetric=False: computes KL(P||Q), only student receives gradients by default.
    When symmetric=True: computes 0.5 * (KL(P||Q) + KL(Q||P)), both teacher and student receive gradients
    """

    @staticmethod
    def forward(
        ctx,
        teacher_logits: torch.Tensor,
        student_logits: torch.Tensor,
        mask: torch.Tensor,
        symmetric: bool = False,
    ):
        """
        Args:
            ctx: ctx object for storing the context
            teacher_logits: Joint tensor of size [B, T, U+1, D]
            student_logits: Joint tensor of size [B, T, U+1, D]
            mask: mask tensor [B, T, U+1]
            symmetric: if True, compute symmetric KL divergence

        Returns:
            loss of size [B, T, U+1]
        """
        if teacher_logits.shape != student_logits.shape:
            raise ValueError(
                f"Teacher and student logits must have the same shape, got {list(teacher_logits.shape)} "
                f"and {list(student_logits.shape)}"
            )
        # logits are huge, so we do not make them contiguous implicitly
        if not teacher_logits.is_contiguous() or not student_logits.is_contiguous():
            raise ValueError("Teacher and student logits must be contiguous")
        mask = mask.contiguous()
        use_fp64 = teacher_logits.dtype == torch.float64

        # loss is computed in float32 (or float64), keep the precision independent of the logits dtype
        kl_loss = torch.zeros(
            teacher_logits.shape[:-1],
            dtype=torch.float64 if use_fp64 else torch.float32,
            device=teacher_logits.device,
        )
        with cuda_device_guard(teacher_logits):
            _kl_div_fwd_kernel[(teacher_logits.shape[0], teacher_logits.shape[1], teacher_logits.shape[2])](
                teacher_logits_ptr=teacher_logits,
                student_logits_ptr=student_logits,
                mask_ptr=mask,
                max_source_len=teacher_logits.shape[1],
                max_target_len_plus_1=teacher_logits.shape[2],
                num_labels=teacher_logits.shape[3],
                kl_loss_out_ptr=kl_loss,
                BLOCK_SIZE=triton.next_power_of_2(teacher_logits.shape[-1]),
                USE_FP64=use_fp64,
                SYMMETRIC=symmetric,
            )
        ctx.save_for_backward(teacher_logits, student_logits, mask)

        ctx.symmetric = symmetric
        return kl_loss

    @staticmethod
    def backward(ctx, grad_kl_loss):
        """
        Backward calculation for KL divergence loss.

        Args:
            ctx: ctx object for storing the context
            grad_kl_loss: upstream gradient [B, T, U+1]

        Returns:
            Gradients for teacher_logits (None if not symmetric), student_logits, mask (None), symmetric (None)
        """
        teacher_logits, student_logits, mask = ctx.saved_tensors

        d_teacher, d_student = _kl_div_backward(teacher_logits, student_logits, mask, grad_kl_loss, ctx.symmetric)
        return d_teacher, d_student, None, None


def kl_loss_triton(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    mask: torch.Tensor,
    symmetrical: bool = False,
) -> torch.Tensor:
    """
    Memory-efficient implementation of kl-div loss for RNN-T in Triton

    Args:
        teacher_logits: Joint tensor of size [B, T, U+1, D]
        student_logits: Joint tensor of size [B, T, U+1, D]
        mask: mask tensor [B, T, U+1]
        symmetrical: if loss is symmetrical

    Returns:
        tensor of size [B, T, U+1] with consistency loss
    """
    if symmetrical:
        return FusedKLDivTriton.apply(teacher_logits, student_logits, mask, True)
    # Non-symmetric: only student receives gradients, teacher is detached.
    return FusedKLDivTriton.apply(teacher_logits.detach(), student_logits, mask, False)
