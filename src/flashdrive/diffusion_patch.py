# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Diffusion patch for FlashDrive's adaptive action caching.

The base Alpamayo ``FlowMatching`` diffusion only implements the ``"euler"``
integration method. FlashDrive's adaptive action caching reuses the predicted
velocity on configured ``cache_steps`` to skip expert forwards, which needs an
``"euler_with_cache"`` integration method. Rather than fork the model, we add
that method to the model's ``FlowMatching`` class at runtime (applied from
:func:`flashdrive.apply.apply_flashdrive`).
"""

import functools

import torch


def _euler_with_cache(
    self,
    noise: torch.Tensor,
    batch_size: int,
    step_fn,
    cache_steps: list[int],
    device: torch.device = torch.device("cpu"),
    return_all_steps: bool = False,
    inference_step: int | None = None,
):
    """Euler integration that reuses the cached velocity on ``cache_steps``."""
    x = noise
    time_steps = torch.linspace(
        0.0, 1.0, inference_step + 1, device=device, dtype=torch.bfloat16
    )
    n_dim = len(self.x_dims)
    if return_all_steps:
        all_steps = [x]

    for i in range(inference_step):
        dt = time_steps[i + 1] - time_steps[i]
        dt = dt.view(1, *[1] * n_dim).expand(batch_size, *[1] * n_dim)
        t_start = time_steps[i].view(1, *[1] * n_dim).expand(batch_size, *[1] * n_dim)
        if i in cache_steps:
            v = self._cached_velocity
        else:
            v = step_fn(x=x, t=t_start)
            if not hasattr(self, "_cached_velocity"):
                self._cached_velocity = torch.empty_like(v)
            self._cached_velocity.copy_(v)
        x = x + dt * v
        if return_all_steps:
            all_steps.append(x)
    if return_all_steps:
        return torch.stack(all_steps, dim=1), time_steps
    return x


def apply_diffusion_cache_patch(diffusion_cls) -> None:
    """Add ``euler_with_cache`` support to a ``FlowMatching`` class (idempotent)."""
    if getattr(diffusion_cls, "_flashdrive_cache_patched", False):
        return

    diffusion_cls._euler_with_cache = _euler_with_cache
    _orig_sample = diffusion_cls.sample

    @functools.wraps(_orig_sample)
    def sample(self, *args, **kwargs):
        int_method = kwargs.get("int_method") or getattr(self, "int_method", "euler")
        if int_method == "euler_with_cache":
            cache_steps = kwargs.get("cache_steps")
            assert cache_steps is not None, "cache_steps must be provided for euler_with_cache"
            device = kwargs.get("device", torch.device("cpu"))
            batch_size = kwargs.get("batch_size")
            noise = kwargs.get("noise")
            if noise is None:
                noise = torch.randn(
                    batch_size, *self.x_dims, device=device
                ) * kwargs.get("temperature", 1.0)
            return self._euler_with_cache(
                noise=noise,
                batch_size=batch_size,
                step_fn=kwargs.get("step_fn"),
                cache_steps=cache_steps,
                device=device,
                return_all_steps=kwargs.get("return_all_steps", False),
                inference_step=kwargs.get("inference_step") or self.num_inference_steps,
            )
        return _orig_sample(self, *args, **kwargs)

    diffusion_cls.sample = sample
    diffusion_cls._flashdrive_cache_patched = True
