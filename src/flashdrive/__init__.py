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

"""Compose the FlashDrive feature patches onto a base Alpamayo model.

FlashDrive is applied as a runtime patch: the original Alpamayo model classes
(:class:`Alpamayo1`, :class:`Alpamayo1_5`) are left untouched, and
:func:`apply_flashdrive` synthesizes a subclass that mixes the feature patches
ahead of the original class in the MRO. Each feature lives in its own module:

* :class:`flashdrive.base.FlashDriveBaseMixin` — shared scaffold
* :class:`flashdrive.streaming_patch.StreamingMixin` — streaming
* :class:`flashdrive.dflash_patch.DFlashMixin` — speculative decoding
"""

from flashdrive._base import FlashDriveBaseMixin
from flashdrive.streaming import StreamingMixin
from flashdrive.dflash import DFlashMixin
from flashdrive.diffusion import apply_diffusion_cache_patch
from flashdrive.quant_loader import load_paroquant_pretrained
from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1 as Alpamayo1
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5


class FlashDriveMixin(FlashDriveBaseMixin, StreamingMixin, DFlashMixin):
    """All FlashDrive feature patches composed into a single mixin.

    Method names are disjoint across the three feature mixins, so the
    composition order only affects ``__init__``-style helpers, all of which
    live on :class:`FlashDriveBaseMixin`.
    """


def apply_flashdrive(
    model, *,
    model_version: str = "v1",
    num_views=4,
    num_frames_per_view=4,
    num_image_tokens_per_frame=180,
):
    """Apply FlashDrive optimizations to any ReasoningVLA model.

    Usage:
        model = AlpamayoR1.from_pretrained(...)
        model = apply_flashdrive(model)
        model.sample_trajectories_from_flashdrive(data, streaming=True)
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
        num_image_tokens_per_frame=num_image_tokens_per_frame,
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


__all__ = ["apply_flashdrive", "FlashDriveMixin", "load_paroquant_pretrained"]
