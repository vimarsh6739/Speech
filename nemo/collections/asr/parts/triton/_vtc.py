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

"""Keep the primal Triton autotuning interface for generated reverses."""

from functools import cached_property

import torch
import triton


class _Reverse:
    """Expose raw tensors to the autotuner, then bind activities for each candidate."""

    def __init__(self, kernel, inputs, outputs, strong_zero, specialize_grid):
        self.fn = kernel
        self.inputs = inputs
        self.outputs = outputs
        self.strong_zero = strong_zero
        # The zero promise specializes callable grids and matching runtime dimensions.
        # Dynamic lattice sizes must reuse a single kernel. Still zero every buffer below.
        self.zeroed = inputs if specialize_grid else ()
        self.do_not_specialize = kernel.do_not_specialize
        self.arg_names = [*kernel.arg_names, *("grad_" + name for name in inputs)]

    @cached_property
    def reverse(self):
        import vtc

        return vtc.autodiff(self.fn, fast_math=True, zeroed_grad_args=self.zeroed, strong_zero=self.strong_zero)

    def run(self, *, grid, warmup, **kwargs):
        import vtc

        for name in self.inputs:
            kwargs[name] = vtc.Duplicated(kwargs[name], kwargs.pop("grad_" + name))
        # Output arguments hold the cotangents. Their storage is borrowed across trials.
        for name in self.outputs:
            kwargs[name] = vtc.DuplicatedNoNeed.from_seed(kwargs[name])
        for name, arg in kwargs.items():
            if isinstance(arg, torch.Tensor):
                kwargs[name] = vtc.Const(arg)
        return self.reverse.run(grid=grid, warmup=warmup, **kwargs)

    def warmup(self, *, grid, **kwargs):
        return self.run(grid=grid, warmup=True, **kwargs)


def autotune_reverse(
    forward,
    inputs,
    outputs=("output_ptr",),
    *,
    strong_zero=False,
    specialize_grid=True,
    autotune=triton.autotune,
    configs=None,
    key=None,
):
    """Give each reverse an independent cache and fresh gradients on every trial."""
    return autotune(
        configs=forward.configs if configs is None else configs,
        key=forward.keys if key is None else key,
        reset_to_zero=["grad_" + name for name in inputs],
    )(_Reverse(forward.fn, inputs, outputs, strong_zero, specialize_grid))
