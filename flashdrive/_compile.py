"""torch.compile + cudagraph machinery for FlashDrive.

`TorchCompileMixin` is infrastructure, not a feature: its setup takes a mode,
not a checkpoint. It owns the buffer-backed compiled-primitive driver that every
hot-path forward runs through (``_encode`` / ``_action`` on the base, the DFlash
prefill / text-forward / draft steps). Compilation is lazy — one cudagraph per
primitive and input shape — under the mode fixed at load time by
:meth:`TorchCompileMixin.setup_torch_compile`.
"""

from typing import Any

import torch


class TorchCompileMixin:
    """Buffer-backed ``torch.compile`` + cudagraph dispatch for hot-path primitives."""

    _torch_compile: str | None = None

    def setup_torch_compile(self, mode: str | None) -> None:
        """Fix the ``torch.compile`` mode for the rollout's compiled primitives.

        ``mode`` is a ``torch.compile`` mode string (e.g. ``"max-autotune"``) or
        ``None`` to run everything eagerly. This is load-time configuration, not
        a per-call knob: primitives compile lazily on first use and cache their
        compiled form, so a later mode change would only affect primitives that
        have not run yet.
        """
        self._torch_compile = mode

    def _dispatch_compiled(self, fn, compiled_attr: str):
        """Run ``fn`` directly, or via a cached ``torch.compile`` + cudagraph step.

        Shared tail for every compiled primitive: when compilation is disabled
        (``_torch_compile is None``) it calls ``fn`` eagerly; otherwise it lazily
        compiles ``fn`` (after a warmup call), caches it under ``compiled_attr``,
        and dispatches it inside a fresh cudagraph step.
        """
        if self._torch_compile is None:
            return fn()
        if not hasattr(self, compiled_attr):
            fn()  # Warmup
            setattr(
                self, compiled_attr, torch.compile(fn, mode=self._torch_compile, fullgraph=True)
            )
        torch.compiler.cudagraph_mark_step_begin()
        return getattr(self, compiled_attr)()

    def _compiled_step(self, key: str, tensors: dict[str, Any], make_fn):
        """Generic driver for the buffer-backed compiled primitives.

        On first call (per ``key``) it allocates persistent input buffers shaped
        like ``tensors``, builds the closure once via ``make_fn(buffers)``, and
        caches both. Every call then copies the current inputs into those buffers
        and dispatches through :meth:`_dispatch_compiled`. Keying by ``key``
        gives one cudagraph per input shape.

        ``tensors`` values may be a Tensor, a list/tuple of Tensors (e.g. deepstack
        embeds), or ``None`` (an absent optional input); ``buffers`` mirrors that
        structure so the closure can index it by name.
        """
        fn_attr = f"_cstep_fn_{key}"
        buf_attr = f"_cstep_buf_{key}"
        compiled_attr = f"_cstep_compiled_{key}"

        if not hasattr(self, fn_attr):
            buffers: dict[str, Any] = {}
            for name, t in tensors.items():
                if t is None:
                    buffers[name] = None
                elif isinstance(t, (list, tuple)):
                    buffers[name] = [torch.empty_like(e) for e in t]
                else:
                    buffers[name] = torch.empty_like(t)
            setattr(self, buf_attr, buffers)
            setattr(self, fn_attr, make_fn(buffers))

        buffers = getattr(self, buf_attr)
        for name, t in tensors.items():
            if t is None:
                continue
            buf = buffers[name]
            if isinstance(buf, list):
                for b, e in zip(buf, t):
                    b.copy_(e)
            else:
                buf.copy_(t)

        return self._dispatch_compiled(getattr(self, fn_attr), compiled_attr)
