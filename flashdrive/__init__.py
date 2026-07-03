"""Compose the FlashDrive feature patches onto a base Alpamayo model.

FlashDrive is applied as a runtime patch: the original Alpamayo model classes
(:class:`AlpamayoR1`, :class:`Alpamayo1_5`) are left untouched, and
:func:`load_flashdrive_model` synthesizes a subclass that mixes the feature
patches ahead of the original class in the MRO. Each feature lives in its own
module:

* :class:`flashdrive._base.FlashDriveBaseMixin` — shared scaffold
* :class:`flashdrive.streaming.StreamingMixin` — streaming
* :class:`flashdrive.dflash.DFlashMixin` — speculative decoding
"""

from typing import NamedTuple

import torch
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1
from transformers import PretrainedConfig

from flashdrive._base import FlashDriveBaseMixin
from flashdrive._patches import fuse_expert_projections, patch_for_torch_compile
from flashdrive.dflash import DFlashMixin, setup_dflash_for_model
from flashdrive.diffusion import apply_diffusion_cache_patch
from flashdrive.streaming import StreamingMixin


class FlashDriveMixin(FlashDriveBaseMixin, StreamingMixin, DFlashMixin):
    """All FlashDrive feature patches composed into a single mixin.

    Method names are disjoint across the three feature mixins, so the
    composition order only affects ``__init__``-style helpers, all of which
    live on :class:`FlashDriveBaseMixin`.
    """


class _BackboneTraits(NamedTuple):
    """Where the supported Alpamayo backbones diverge.

    extended_vision_ranges: the Cosmos (Alpamayo 1.5) prompt places camera-name /
        frame-label text between vision blocks, so the streaming attention mask must
        extend each view's KV range back over those tokens. Qwen3-VL (Alpamayo 1 / R1)
        packs frames back-to-back and uses tight per-frame ranges.
    force_sdpa: DFlash's multi-token block verify builds its mask via
        ``create_causal_mask``, whose result under flash_attention_2 vs sdpa is
        consumed differently by the two backbones. Empirically Cosmos needs the
        explicit sdpa mask (flash_attention_2 -> None -> non-causal block -> garbage),
        while Qwen3-VL needs flash_attention_2 (sdpa's explicit mask makes it emit an
        empty CoT).
    """

    extended_vision_ranges: bool
    force_sdpa: bool


# One row per supported backbone; everything downstream branches on these traits,
# never on a version identity. Supporting a new Alpamayo release is one new row.
_BACKBONE_TRAITS = {
    AlpamayoR1: _BackboneTraits(extended_vision_ranges=False, force_sdpa=False),
    Alpamayo1_5: _BackboneTraits(extended_vision_ranges=True, force_sdpa=True),
}


def resolve_model_class(model_path: str) -> type:
    """Resolve the Alpamayo model class from a checkpoint's ``model_type``."""
    model_type = PretrainedConfig.get_config_dict(model_path)[0]["model_type"]
    model_classes = {cls.config_class.model_type: cls for cls in _BACKBONE_TRAITS}
    if model_type not in model_classes:
        raise ValueError(
            f"Unsupported model type {model_type!r}; supported: {sorted(model_classes)}."
        )
    return model_classes[model_type]


def load_flashdrive_model(base_model_path: str, device: str = "cuda"):
    """Load the fully-optimized FlashDrive model from its base checkpoint.

    The model class is resolved from the checkpoint's ``model_type``; the quantized
    and draft checkpoints are derived from the base by suffix (``-PARO`` /
    ``-DFlash``). Mixes the FlashDrive rollout onto the model, patches the backbone
    modules, quantizes the language model (W4A8), fuses the action expert's
    projections, and attaches the DFlash draft model.
    """
    # Deferred: importing flashdrive.quantization JIT-builds the paroquant CUDA
    # kernel (needs nvcc), so `import flashdrive` stays lightweight without it.
    from flashdrive.quantization import apply_paro_quantization

    model_cls = resolve_model_class(base_model_path)
    traits = _BACKBONE_TRAITS[model_cls]

    model = model_cls.from_pretrained(base_model_path, dtype=torch.bfloat16)
    model.__class__ = type(f"FlashDrive{model_cls.__name__}", (FlashDriveMixin, model_cls), {})
    model._init_flashdrive_state(extended_vision_ranges=traits.extended_vision_ranges)
    # The streaming rollout requires the patched Qwen3-VL forwards (streaming RoPE,
    # streaming_attention_mask), so patching precedes everything else.
    patch_for_torch_compile(model)
    # Add euler_with_cache support to the model's diffusion (for action caching).
    apply_diffusion_cache_patch(type(model.diffusion))
    if traits.force_sdpa:  # see _BackboneTraits.force_sdpa for the why
        model.vlm.model.language_model.config._attn_implementation = "sdpa"

    apply_paro_quantization(model, f"{base_model_path}-PARO")
    model = model.to(device).eval()

    fuse_expert_projections(model)
    setup_dflash_for_model(model, f"{base_model_path}-DFlash")
    return model


__all__ = ["load_flashdrive_model", "resolve_model_class"]
