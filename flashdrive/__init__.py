"""Compose the FlashDrive feature patches onto a base Alpamayo model.

FlashDrive is applied as a runtime patch: the original Alpamayo model classes
(:class:`Alpamayo1`, :class:`Alpamayo1_5`) are left untouched, and
:func:`apply_flashdrive` synthesizes a subclass that mixes the feature patches
ahead of the original class in the MRO. Each feature lives in its own module:

* :class:`flashdrive._base.FlashDriveBaseMixin` — shared scaffold
* :class:`flashdrive.streaming.StreamingMixin` — streaming
* :class:`flashdrive.dflash.DFlashMixin` — speculative decoding
"""

import torch
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1 as Alpamayo1

from flashdrive._base import FlashDriveBaseMixin
from flashdrive.dflash import DFlashMixin
from flashdrive.diffusion import apply_diffusion_cache_patch
from flashdrive.streaming import StreamingMixin


class FlashDriveMixin(FlashDriveBaseMixin, StreamingMixin, DFlashMixin):
    """All FlashDrive feature patches composed into a single mixin.

    Method names are disjoint across the three feature mixins, so the
    composition order only affects ``__init__``-style helpers, all of which
    live on :class:`FlashDriveBaseMixin`.
    """


def apply_flashdrive(
    model,
    *,
    num_views=4,
    num_frames_per_view=4,
):
    """Apply FlashDrive optimizations to any ReasoningVLA model.

    Usage:
        model = AlpamayoR1.from_pretrained(...)
        model = apply_flashdrive(model)
        model.sample_trajectories_from_flashdrive(data)
    """
    if isinstance(model, Alpamayo1):
        model_version = "v1"
    elif isinstance(model, Alpamayo1_5):
        model_version = "v1p5"
    else:
        raise ValueError(f"Unsupported model version: {model.__class__.__name__}")

    original_cls = model.__class__
    patched_cls = type(
        f"FlashDrive{original_cls.__name__}",
        (FlashDriveMixin, original_cls),
        {},
    )
    model.__class__ = patched_cls
    model._init_flashdrive_state(
        model_version=model_version,
        num_views=num_views,
        num_frames_per_view=num_frames_per_view,
    )
    # Add euler_with_cache support to the model's diffusion (for action caching).
    if getattr(model, "diffusion", None) is not None:
        apply_diffusion_cache_patch(type(model.diffusion))

    # DFlash's multi-token block verify builds its mask via create_causal_mask,
    # whose result under flash_attention_2 vs sdpa is consumed differently by the two
    # VLM backbones. Empirically the Cosmos backbone (Alpamayo 1.5) needs the explicit
    # mask that sdpa produces (flash_attention_2 -> None -> non-causal block -> garbage),
    # while the Qwen3-VL backbone (Alpamayo 1 / R1) needs flash_attention_2 (sdpa's
    # explicit mask makes it emit an empty CoT). So force sdpa only for v1.5.
    if model_version == "v1p5":
        try:
            model.vlm.model.language_model.config._attn_implementation = "sdpa"
        except AttributeError:
            pass
    return model


def load_flashdrive_model(
    base_model_path: str,
    paro_path: str,
    dflash_path: str,
    *,
    model_cls,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
):
    """Load the fully-optimized FlashDrive model in one call.

    Builds the streaming FlashDrive stack on ``base_model_path``, swaps in the W4A8
    Marlin modules and loads the PARO weights from ``paro_path``, fuses the action
    expert's projections, and attaches the DFlash draft model from ``dflash_path``.
    """
    # Deferred: importing flashdrive.quantization JIT-builds the paroquant CUDA
    # kernel (needs nvcc), so `import flashdrive` stays lightweight without it.
    from flashdrive._patches import fuse_expert_projections, patch_for_torch_compile
    from flashdrive.dflash import setup_dflash_for_model
    from flashdrive.quantization import build_marlin_modules, load_marlin_state_dict

    model = model_cls.from_pretrained(base_model_path, dtype=dtype)
    model = apply_flashdrive(model)
    patch_for_torch_compile(model, mode="streaming")
    build_marlin_modules(model)
    model._patched_for_compile = True
    load_marlin_state_dict(model, paro_path)
    model = model.to(device).eval()

    fuse_expert_projections(model)
    setup_dflash_for_model(model, dflash_path)
    return model


__all__ = ["apply_flashdrive", "FlashDriveMixin", "load_flashdrive_model"]
