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

"""Data-loading utilities for FlashDrive inference scripts.

These helpers are specific to FlashDrive's streaming inference pipeline (they
build the dataset interface and convert a 16-frame prefill window into the
4-frame streaming format) and are not part of the base Alpamayo ``helper``
module, so they live with the patch package.
"""

import torch


def create_avdi(cache_dir=None):
    """Create a PhysicalAIAVDatasetInterface."""
    import physical_ai_av
    return physical_ai_av.PhysicalAIAVDatasetInterface(cache_dir=cache_dir)


def convert_to_streaming_window(
    window: dict,
    vision_start_id: int,
    vision_end_id: int,
    num_views: int = 4,
    num_frames_per_view: int = 4,
) -> dict:
    """Convert an N-frame prefill window to streaming format (sets is_prefill=False).

    Keeps each view's last frame's ``[VS]...[VE]`` vision block plus everything after
    the final ``[VE]`` (traj tokens, user prompt), dropping earlier frames. Works for
    both Alpamayo 1 and 1.5 — v1.5 just has extra camera/frame-label tokens in the
    dropped gaps, which the kept-block selection naturally excludes.
    """
    tokenized = window["tokenized_data"]
    input_ids = tokenized["input_ids"][0]  # [seq_len]
    pixel_values = tokenized["pixel_values"]  # [total_patches, hidden]
    image_grid_thw = tokenized["image_grid_thw"]  # [num_frames, 3]

    vs_positions = (input_ids == vision_start_id).nonzero(as_tuple=True)[0].tolist()
    ve_positions = (input_ids == vision_end_id).nonzero(as_tuple=True)[0].tolist()
    num_frames = num_views * num_frames_per_view
    assert len(vs_positions) == num_frames and len(ve_positions) == num_frames

    # Last frame index per view (e.g. 3, 7, 11, 15 for 4 views x 4 frames).
    keep_indices = [
        view_idx * num_frames_per_view + (num_frames_per_view - 1)
        for view_idx in range(num_views)
    ]

    keep_mask = torch.zeros(input_ids.shape[0], dtype=torch.bool)
    for i in keep_indices:
        keep_mask[vs_positions[i] : ve_positions[i] + 1] = True
    keep_mask[ve_positions[-1] + 1 :] = True
    new_input_ids = input_ids[keep_mask].unsqueeze(0)

    patches_per_image = [int(image_grid_thw[i].prod()) for i in range(len(image_grid_thw))]
    patch_cumsum = [0]
    for p in patches_per_image:
        patch_cumsum.append(patch_cumsum[-1] + p)
    kept_pixel_values = torch.cat([
        pixel_values[patch_cumsum[i]:patch_cumsum[i + 1]] for i in keep_indices
    ])
    kept_grid = image_grid_thw[keep_indices]

    new_tokenized = {
        "input_ids": new_input_ids,
        "attention_mask": torch.ones_like(new_input_ids),
        "pixel_values": kept_pixel_values,
        "image_grid_thw": kept_grid,
    }

    return {
        "tokenized_data": new_tokenized,
        "ego_history_xyz": window["ego_history_xyz"],
        "ego_history_rot": window["ego_history_rot"],
        "ego_future_xyz": window["ego_future_xyz"],
        "ego_future_rot": window["ego_future_rot"],
        "is_prefill": False,
    }
