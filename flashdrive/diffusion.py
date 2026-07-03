"""Diffusion patch for FlashDrive's adaptive action caching.

The base Alpamayo ``FlowMatching`` diffusion only implements the ``"euler"``
integration method. FlashDrive's adaptive action caching reuses the predicted
velocity on configured ``cache_steps`` to skip expert forwards, which needs an
``"euler_with_cache"`` integration method. Rather than fork the model, we add
that method to the model's ``FlowMatching`` class at runtime (applied from
:func:`flashdrive.apply_flashdrive`).
"""

import functools

import torch


def _euler_with_cache(
    self,
    noise: torch.Tensor,
    batch_size: int,
    step_fn,
    cache_steps: list[int],
    device: torch.device,
    inference_step: int,
) -> torch.Tensor:
    """Euler integration that reuses the cached velocity on ``cache_steps``."""
    x = noise
    time_steps = torch.linspace(0.0, 1.0, inference_step + 1, device=device, dtype=torch.bfloat16)
    n_dim = len(self.x_dims)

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
    return x


def apply_diffusion_cache_patch(diffusion_cls) -> None:
    """Add ``euler_with_cache`` support to a ``FlowMatching`` class (idempotent)."""
    if getattr(diffusion_cls, "_flashdrive_cache_patched", False):
        return

    diffusion_cls._euler_with_cache = _euler_with_cache
    _orig_sample = diffusion_cls.sample

    @functools.wraps(_orig_sample)
    def sample(self, *args, **kwargs):
        if kwargs.get("int_method") != "euler_with_cache":
            return _orig_sample(self, *args, **kwargs)
        return self._euler_with_cache(
            noise=kwargs["noise"],
            batch_size=kwargs["batch_size"],
            step_fn=kwargs["step_fn"],
            cache_steps=kwargs["cache_steps"],
            device=kwargs.get("device", torch.device("cpu")),
            inference_step=kwargs.get("inference_step") or self.num_inference_steps,
        )

    diffusion_cls.sample = sample
    diffusion_cls._flashdrive_cache_patched = True
