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

"""Streaming inference patch for FlashDrive.

`StreamingMixin` isolates everything specific to multi-frame streaming vision
inference: parsing per-view frame token ranges, the rolling KV-cache shift
across frames, streaming cache positions / attention masks, and the one-time
multi-frame first prefill. It is mixed onto the model alongside
:class:`alpamayo.flashdrive.base.FlashDriveBaseMixin`, whose `_rollout` driver
calls into these methods when ``streaming=True``.
"""

import torch

from alpamayo.flashdrive.streaming import (
    create_streaming_attention_mask_sdpa_v1,
    create_streaming_attention_mask_sdpa_v1p5,
)


class StreamingMixin:
    """FlashDrive streaming-inference behaviour (vision frame caching)."""

    def _retrieve_streaming_related_inputs(self, input_ids):
        """
        Returns vision and trajectory token ranges for streaming.

        Returns:
            vision_start_end_ids_ranges: Per-view list of frame ranges [num_views][num_frames_per_view]
            image_token_ids_ranges: Per-view list of image token ranges
            traj_and_text_ids_range: (start, end) tuple for trajectory and text tokens
        """
        vision_start_end_ids_ranges = [[] for _ in range(self.num_views)]
        image_token_ids_ranges = [[] for _ in range(self.num_views)]

        vision_start_token = "<|vision_start|>"
        vision_end_token = "<|vision_end|>"
        vision_start_token_id = self.tokenizer.encode(vision_start_token)[0]
        vision_end_token_id = self.tokenizer.encode(vision_end_token)[0]

        vision_start_token_mask = (input_ids == vision_start_token_id)
        vision_end_token_mask = (input_ids == vision_end_token_id)

        all_vision_start_token_ids = torch.where(vision_start_token_mask)[1]
        all_vision_end_token_ids = torch.where(vision_end_token_mask)[1]

        for frame_idx, (vision_start, vision_end) in enumerate(
            zip(all_vision_start_token_ids, all_vision_end_token_ids)
        ):
            view_idx = frame_idx // self.num_frames_per_view
            vision_start_end_ids_ranges[view_idx].append((vision_start.item(), vision_end.item() + 1))
            image_token_ids_ranges[view_idx].append((vision_start.item() + 1, vision_end.item()))

        last_vision_end_id = all_vision_end_token_ids[-1]
        traj_and_text_ids_range = (last_vision_end_id.item() + 1, self.prefill_seq_length)

        return vision_start_end_ids_ranges, image_token_ids_ranges, traj_and_text_ids_range

    def _update_past_key_values(self):
        """Shift KV cache: move frames 1-3 to positions 0-2."""
        for layer in self._past_key_values.layers:
            key_cache = layer.keys
            value_cache = layer.values

            for i in range(self.num_views):
                for k in range(self.num_frames_per_view - 1):
                    dst_start, dst_end = self.image_token_ids_ranges[i][k]
                    src_start, src_end = self.image_token_ids_ranges[i][k + 1]
                    dst_start -= 1
                    dst_end += 1
                    src_start -= 1
                    src_end += 1

                    key_cache[:, :, dst_start:dst_end, :].copy_(
                        key_cache[:, :, src_start:src_end, :].clone()
                    )
                    value_cache[:, :, dst_start:dst_end, :].copy_(
                        value_cache[:, :, src_start:src_end, :].clone()
                    )

    def _create_cache_position(self) -> torch.Tensor:
        if self.is_first_prefill:
            return torch.arange(0, self.prefill_seq_length)
        else:
            cache_position = []
            for i in range(self.num_views):
                start, end = self.vision_start_end_ids_ranges[i][-1]
                cache_position.append(torch.arange(start, end))
            cache_position.append(
                torch.arange(self.traj_and_text_ids_range[0], self.traj_and_text_ids_range[1])
            )
            return torch.cat(cache_position, dim=0)

    # Per-model-version streaming attention-mask builders.
    _STREAMING_MASK_BUILDERS = {
        "v1": create_streaming_attention_mask_sdpa_v1,
        "v1p5": create_streaming_attention_mask_sdpa_v1p5,
    }

    def _ensure_streaming_attention_mask(
        self,
        cache_position: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Build (and cache) the streaming attention mask for the active model version."""
        if self._cached_streaming_attention_mask is None:
            build_mask = self._STREAMING_MASK_BUILDERS[self.model_version]
            self._cached_streaming_attention_mask = build_mask(
                batch_size=1,
                cache_position=cache_position,
                kv_length=self.max_cache_len,
                vision_start_end_ids_ranges=self.vision_start_end_ids_ranges,
                traj_and_text_ids_range=self.traj_and_text_ids_range,
                valid_length=self.prefill_seq_length,
                device=device,
                dtype=dtype,
            )
        return self._cached_streaming_attention_mask

    def _first_prefill(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        device: torch.device,
    ):

        image_embeds, deepstack_image_embeds = self.vlm.model.visual(pixel_values, grid_thw=image_grid_thw)
        position_ids, rope_deltas = self.vlm.model.get_rope_index(
            input_ids, image_grid_thw, None, None
        )

        inputs_embeds = self.vlm.model.get_input_embeddings()(input_ids)
        image_mask = (input_ids == self.vlm.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        padding_length = self.max_cache_len - input_ids.shape[1]
        if padding_length > 0:
            last_pos = position_ids[:, :, -1:]
            padding_pos = last_pos + torch.arange(1, padding_length + 1, device=device)
            position_ids = torch.cat([position_ids, padding_pos], dim=-1)

        (
            vision_start_end_ids_ranges,
            image_token_ids_ranges,
            traj_and_text_ids_range
        ) = self._retrieve_streaming_related_inputs(input_ids[:1])
        cache_position = self._create_cache_position().to(device)

        self._cached_position_ids = position_ids
        self._cached_rope_deltas = rope_deltas
        self._cached_attention_mask = attention_mask
        self.vision_start_end_ids_ranges = vision_start_end_ids_ranges
        self.image_token_ids_ranges = image_token_ids_ranges
        self.traj_and_text_ids_range = traj_and_text_ids_range

        _ = self.vlm.model.language_model(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=self._past_key_values,
            cache_position=cache_position,
            visual_pos_masks=image_mask[..., 0],
            deepstack_visual_embeds=deepstack_image_embeds,
            streaming_attention_mask=None,
            use_cache=True,
        ).last_hidden_state[:, -1]

        if hasattr(self.vlm.model.visual, "_cached_pos_embeds"):
            delattr(self.vlm.model.visual, "_cached_pos_embeds")

        for block in self.vlm.model.visual.blocks:
            if hasattr(block.attn, "_num_chunks"):
                delattr(block.attn, "_num_chunks")

        if hasattr(self.vlm.model.language_model, "_cached_deepstack_indices"):
            delattr(self.vlm.model.language_model, "_cached_deepstack_indices")
