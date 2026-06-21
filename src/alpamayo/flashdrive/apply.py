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

* :class:`alpamayo.flashdrive.base.FlashDriveBaseMixin` — shared scaffold
* :class:`alpamayo.flashdrive.streaming_patch.StreamingMixin` — streaming
* :class:`alpamayo.flashdrive.dflash_patch.DFlashMixin` — speculative decoding
* :mod:`alpamayo.flashdrive.paroquant_patch` — W4A8 quantization (model surgery)
"""

from alpamayo.flashdrive.base import FlashDriveBaseMixin
from alpamayo.flashdrive.streaming_patch import StreamingMixin
from alpamayo.flashdrive.dflash_patch import DFlashMixin
from alpamayo.models.alpamayo1 import Alpamayo1
from alpamayo.models.alpamayo1_5 import Alpamayo1_5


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
    return model
