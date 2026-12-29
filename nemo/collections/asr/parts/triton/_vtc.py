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

"""Keep the primal Triton autotuning interface for a generated convolution reverse."""

from functools import cached_property

import torch
import triton


class _Reverse:
    """Expose raw tensors to the autotuner, then bind activities for each candidate."""

    def __init__(self, kernel, inputs):
        self.fn = kernel
        self.inputs = inputs
        self.arg_names = [*kernel.arg_names, *("grad_" + name for name in inputs)]

    @cached_property
    def reverse(self):
        import vtc

        return vtc.autodiff(self.fn, fast_math=True, zeroed_grad_args=self.inputs)

    def run(self, *, grid, warmup, **kwargs):
        import vtc

        for name in self.inputs:
            kwargs[name] = vtc.Duplicated(kwargs[name], kwargs.pop("grad_" + name))
        # The raw output argument is the cotangent. Its storage is borrowed across trials.
        kwargs["output_ptr"] = vtc.DuplicatedNoNeed.from_seed(kwargs["output_ptr"])
        for name, arg in kwargs.items():
            if isinstance(arg, torch.Tensor):
                kwargs[name] = vtc.Const(arg)
        return self.reverse.run(grid=grid, warmup=warmup, **kwargs)

    def warmup(self, *, grid, **kwargs):
        return self.run(grid=grid, warmup=True, **kwargs)


def autotune_reverse(forward, inputs):
    """Use the forward candidates and keys with an independent cache and fresh gradients on every trial."""
    return triton.autotune(
        configs=forward.configs,
        key=forward.keys,
        reset_to_zero=["grad_" + name for name in inputs],
    )(_Reverse(forward.fn, inputs))
