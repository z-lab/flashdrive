"""Compose the FlashDrive feature patches onto a base Alpamayo model.

FlashDrive is applied as a runtime patch: the original Alpamayo model classes
(:class:`AlpamayoR1`, :class:`Alpamayo1_5`) are left untouched, and
:func:`load_flashdrive_model` synthesizes a subclass that mixes the feature
patches ahead of the original class in the MRO. Each piece lives in its own
module:

* :class:`flashdrive._base.FlashDriveBaseMixin` — shared scaffold
* :class:`flashdrive._compile.TorchCompileMixin` — torch.compile/cudagraph machinery
* :class:`flashdrive.streaming.StreamingMixin` — streaming
* :class:`flashdrive.dflash.DFlashMixin` — speculative decoding
* :class:`flashdrive.quantization.ParoQuantMixin` — W4A8 quantization
* :class:`flashdrive.fusion.ExpertFusionMixin` — expert projection fusion
"""

from typing import NamedTuple

import torch
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1
from transformers import PretrainedConfig

from flashdrive._base import FlashDriveBaseMixin
from flashdrive._compile import TorchCompileMixin
from flashdrive.dflash import DFlashMixin
from flashdrive.fusion import ExpertFusionMixin
from flashdrive.quantization import ParoQuantMixin
from flashdrive.streaming import StreamingMixin


class FlashDriveMixin(
    FlashDriveBaseMixin,
    TorchCompileMixin,
    StreamingMixin,
    DFlashMixin,
    ParoQuantMixin,
    ExpertFusionMixin,
):
    """All FlashDrive feature patches composed into a single mixin.

    Method names are disjoint across the feature mixins, so the composition
    order only affects ``__init__``-style helpers, all of which live on
    :class:`FlashDriveBaseMixin`.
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


def load_flashdrive_model(
    base_model_path: str,
    device: str = "cuda",
    torch_compile: str | None = "max-autotune",
):
    """Load the fully-optimized FlashDrive model from its base checkpoint.

    The model class is resolved from the checkpoint's ``model_type``; the quantized
    and draft checkpoints are derived from the base by suffix (``-PARO`` /
    ``-DFlash``). Mixes the FlashDrive rollout onto the model, patches the backbone
    modules, quantizes the language model (W4A8), fuses the action expert's
    projections, and attaches the DFlash draft model. ``torch_compile`` fixes the
    compile mode for the rollout's primitives (``None`` = eager, e.g. for probing).
    """
    model_cls = resolve_model_class(base_model_path)

    model = model_cls.from_pretrained(base_model_path, dtype=torch.bfloat16)
    model = model.to(device).eval()

    model.__class__ = type(f"FlashDrive{model_cls.__name__}", (FlashDriveMixin, model_cls), {})
    model._init_flashdrive(_BACKBONE_TRAITS[model_cls])
    model.setup_torch_compile(torch_compile)
    model.setup_paroquant(f"{base_model_path}-PARO")
    model.setup_expert_fusion()
    model.setup_dflash(f"{base_model_path}-DFlash")
    return model


__all__ = ["load_flashdrive_model", "resolve_model_class"]
