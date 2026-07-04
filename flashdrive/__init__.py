"""Compose the FlashDrive feature patches onto a base Alpamayo model.

FlashDrive never edits upstream code; it patches at runtime, one mechanism per
level:

* the model instance: :func:`from_pretrained` synthesizes a subclass
  mixing the feature mixins ahead of the original class in the MRO;
* backbone submodules: ``patch_backbone`` swaps each Qwen3-VL module's
  ``__class__`` to a registered drop-in subclass (:mod:`flashdrive._backbone`);
* the Conv3D patch-embed: replaced module-globally at import time, the one
  patch the stock baseline path needs too (:mod:`flashdrive._backbone`).

Each mixin lives in its own module:

* :class:`flashdrive._base.FlashDriveBaseMixin` — shared scaffold
* :class:`flashdrive._compile.TorchCompileMixin` — torch.compile/cudagraph machinery
* :class:`flashdrive.streaming.StreamingMixin` — streaming
* :class:`flashdrive.dflash.DFlashMixin` — speculative decoding
* :class:`flashdrive.quantization.ParoQuantMixin` — W4A8 quantization
* :class:`flashdrive.fusion.ExpertFusionMixin` — expert projection fusion
"""

import logging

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

# Library convention: attach a no-op handler so importing FlashDrive never emits
# logs unless the application configures logging itself.
logging.getLogger(__name__).addHandler(logging.NullHandler())


class FlashDriveMixin(
    FlashDriveBaseMixin,
    TorchCompileMixin,
    StreamingMixin,
    DFlashMixin,
    ParoQuantMixin,
    ExpertFusionMixin,
):
    """All FlashDrive feature patches composed into a single mixin.

    Method names are disjoint across the mixins, so composition order is
    irrelevant. Each mixin contributes one ``setup_*`` method;
    :func:`from_pretrained` applies them in dependency order
    (``setup_rollout`` first — it patches the backbone forwards the other
    setups build on).

    Isolation: mixins never call each other or touch each other's private
    state — the driver mediates. Shared state has one writer: the base owns
    ``_past_key_values``, ``prefill_seq_length``, ``max_cache_len``, and the
    prompt token ids; streaming publishes ``streaming_position_ids`` and
    ``streaming_cache_position``; dflash publishes ``dflash_block_size``.
    """


# The supported Alpamayo backbones, mapped to whether their streaming attention
# mask uses extended vision ranges: the Cosmos (Alpamayo 1.5) prompt places
# camera-name / frame-label text between vision blocks, so each view's KV range
# extends back over those tokens; Qwen3-VL (Alpamayo 1 / R1) packs frames
# back-to-back and uses tight per-frame ranges. Adding a backbone is one new row.
_EXTENDED_VISION_RANGES = {
    AlpamayoR1: False,
    Alpamayo1_5: True,
}


def resolve_model_class(model_path: str) -> type:
    """Resolve the Alpamayo model class from a checkpoint's ``model_type``."""
    model_type = PretrainedConfig.get_config_dict(model_path)[0]["model_type"]
    model_classes = {cls.config_class.model_type: cls for cls in _EXTENDED_VISION_RANGES}
    if model_type not in model_classes:
        raise ValueError(
            f"Unsupported model type {model_type!r}; supported: {sorted(model_classes)}."
        )
    return model_classes[model_type]


def _is_optimized(model_path: str) -> bool:
    """True for a z-lab (optimized FlashDrive) checkpoint, False for an upstream base.

    FlashDrive publishes its optimized checkpoints — and the ``-PARO`` / ``-DFlash``
    companions — under the ``z-lab`` org; the originals live under ``nvidia``.
    """
    return model_path.split("/", 1)[0].lower() == "z-lab"


def from_pretrained(
    model_path: str,
    device: str = "cuda",
    torch_compile: str | None = "max-autotune",
) -> torch.nn.Module:
    """Load an Alpamayo model from ``model_path`` — optimized FlashDrive or original.

    A ``z-lab`` checkpoint loads the full FlashDrive stack (streaming, DFlash
    speculative decoding, W4A8/PARO quantization, expert fusion, action caching, and
    ``torch.compile``); an upstream ``nvidia`` checkpoint loads the original model.
    Either way the model class and Alpamayo release (1 vs 1.5) are resolved from the
    checkpoint's config, and the model runs on sdpa (no flash-attn).

    For the optimized stack, the ``-PARO`` / ``-DFlash`` companion checkpoints are
    derived from the base path by suffix and fetched automatically. ``torch_compile``
    fixes the compile mode for the rollout's primitives (``None`` = eager, e.g. for
    probing); it is ignored for the original model.
    """
    # FlashDrive runs entirely on sdpa, so nothing needs flash-attn. The alpamayo
    # loader builds the VLM (and its sdpa-capable submodels) from the custom
    # ``attn_implementation``, while transformers' load gate reads the standard
    # ``_attn_implementation`` and requires ``_supports_sdpa`` — the wrapper advertises
    # flash-attn but not sdpa despite delegating to sdpa submodels.
    model_cls = resolve_model_class(model_path)
    model_cls._supports_sdpa = True
    config = model_cls.config_class.from_pretrained(model_path)
    config.attn_implementation = config._attn_implementation = "sdpa"
    model = model_cls.from_pretrained(model_path, config=config, dtype=torch.bfloat16)
    model = model.to(device).eval()
    if not _is_optimized(model_path):
        return model

    model.__class__ = type(f"FlashDrive{model_cls.__name__}", (FlashDriveMixin, model_cls), {})
    model.setup_rollout()
    model.setup_torch_compile(torch_compile)
    model.setup_streaming(extended_vision_ranges=_EXTENDED_VISION_RANGES[model_cls])
    model.setup_paroquant(f"{model_path}-PARO")
    model.setup_expert_fusion()
    model.setup_dflash(f"{model_path}-DFlash")
    return model


__all__ = ["FlashDriveMixin", "from_pretrained", "resolve_model_class"]
