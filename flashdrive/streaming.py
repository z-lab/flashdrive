"""Streaming-VLM patch for FlashDrive.

`StreamingMixin` caches the KV of earlier frames across windows so each new window
only prefills its latest frames. `create_streaming_attention_mask_sdpa` builds the
block attention mask matching that cached layout, and `convert_to_streaming_window`
converts a full 16-frame window to the 4-frame streaming form used by windows 1+.
"""

import torch


def create_streaming_attention_mask_sdpa(
    batch_size: int,
    cache_position: torch.Tensor,
    kv_length: int,
    vision_start_end_ids_ranges: list[list[tuple[int, int]]],
    traj_and_text_ids_range: tuple[int, int],
    valid_length: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    *,
    extended: bool = False,
) -> torch.Tensor:
    """Create the 4D streaming-VLM attention mask for SDPA.

    Query structure: [V0_F3] + [V1_F3] + ... + [Traj+Text]
    KV structure:    [System] + per-view blocks + [Traj+Text]

    Each view's last frame (F3) attends to the system prompt, all earlier views,
    its own earlier frames, and causally within its own F3. Traj+Text attends to
    every view plus causally within itself.

    ``extended`` selects the per-view KV range:
    - False (v1, Qwen3-VL): tight ranges covering only the frame vision blocks.
    - True (v1.5, Cosmos): ranges extend back to the previous view's end, so the
      camera-name / frame-label tokens sitting in the gaps are attended too.

    Visual representation (■ = attend, □ = masked, ◣ = causal):

                  KV: | Sys | V0_block  | V1_block  | V2_block  | V3_block  | Traj+Text |
    Query:           |     | F0 F1 F2 F3| F0 F1 F2 F3| F0 F1 F2 F3| F0 F1 F2 F3|           |
    -----------------|-----|-----------|-----------|-----------|-----------|-----------|
    V0_F3            |  ■  |  ■  ■  ■ ◣ |  □  □  □  □|  □  □  □  □|  □  □  □  □|     □     |
    V3_F3            |  ■  |  ■  ■  ■  ■|  ■  ■  ■  ■|  ■  ■  ■  ■|  ■  ■  ■ ◣ |     □     |
    Traj+Text        |  ■  |  ■  ■  ■  ■|  ■  ■  ■  ■|  ■  ■  ■  ■|  ■  ■  ■  ■|     ◣     |
    """
    num_views = len(vision_start_end_ids_ranges)
    query_length = cache_position.shape[0]

    min_val = torch.finfo(dtype).min
    attention_mask = torch.full(
        (batch_size, 1, query_length, kv_length),
        min_val,
        dtype=dtype,
        device=device,
    )

    # Per-view KV ranges: extended pulls the start back to the prior view's end
    # (capturing camera/frame-label tokens); tight uses the view's own frames.
    view_ranges = []
    for view_idx in range(num_views):
        if extended:
            view_start = (
                vision_start_end_ids_ranges[0][0][0]
                if view_idx == 0
                else vision_start_end_ids_ranges[view_idx - 1][-1][1]
            )
        else:
            view_start = vision_start_end_ids_ranges[view_idx][0][0]
        view_end = vision_start_end_ids_ranges[view_idx][-1][1]
        view_ranges.append((view_start, view_end))

    system_end = view_ranges[0][0]

    q_offset = 0
    query_view_mapping = []
    for view_idx in range(num_views):
        last_frame_start, last_frame_end = vision_start_end_ids_ranges[view_idx][-1]
        frame_length = last_frame_end - last_frame_start
        query_view_mapping.append(
            (q_offset, q_offset + frame_length, view_idx, False, last_frame_start)
        )
        q_offset += frame_length

    traj_start_kv, traj_end_kv = traj_and_text_ids_range
    traj_length = traj_end_kv - traj_start_kv
    query_view_mapping.append((q_offset, q_offset + traj_length, num_views, True, traj_start_kv))

    for q_start, q_end, view_idx, is_traj_text, frame_start_kv in query_view_mapping:
        region_length = q_end - q_start
        attention_mask[:, :, q_start:q_end, :system_end] = 0

        if is_traj_text:
            for v_idx in range(num_views):
                v_start, v_end = view_ranges[v_idx]
                attention_mask[:, :, q_start:q_end, v_start:v_end] = 0
        else:
            for prev_idx in range(view_idx):
                prev_start, prev_end = view_ranges[prev_idx]
                attention_mask[:, :, q_start:q_end, prev_start:prev_end] = 0
            if extended:
                own_start = view_ranges[view_idx][0]
                attention_mask[:, :, q_start:q_end, own_start:frame_start_kv] = 0
            else:
                for frame_idx in range(len(vision_start_end_ids_ranges[view_idx]) - 1):
                    f_start, f_end = vision_start_end_ids_ranges[view_idx][frame_idx]
                    attention_mask[:, :, q_start:q_end, f_start:f_end] = 0

        # Causal within the query region's own F3 (or traj) block.
        q_indices = torch.arange(region_length, device=device).unsqueeze(1)
        kv_indices = torch.arange(region_length, device=device).unsqueeze(0)
        causal_mask = kv_indices <= q_indices
        attention_mask[:, :, q_start:q_end, frame_start_kv : frame_start_kv + region_length] = (
            torch.where(
                causal_mask.unsqueeze(0).unsqueeze(0),
                torch.tensor(0.0, dtype=dtype, device=device),
                torch.tensor(min_val, dtype=dtype, device=device),
            )
        )

    if valid_length < kv_length:
        attention_mask[:, :, :, valid_length:] = min_val

    return attention_mask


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
        view_idx * num_frames_per_view + (num_frames_per_view - 1) for view_idx in range(num_views)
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
    kept_pixel_values = torch.cat(
        [pixel_values[patch_cumsum[i] : patch_cumsum[i + 1]] for i in keep_indices]
    )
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


class StreamingMixin:
    """FlashDrive streaming-inference behaviour (vision frame caching)."""

    def _locate_vision_ranges(self, input_ids):
        """
        Returns vision and trajectory token ranges for streaming.

        Returns:
            vision_start_end_ids_ranges: Per-view list of frame ranges [num_views][num_frames_per_view]
            image_token_ids_ranges: Per-view list of image token ranges
            traj_and_text_ids_range: (start, end) tuple for trajectory and text tokens
        """
        vision_start_end_ids_ranges = [[] for _ in range(self.num_views)]
        image_token_ids_ranges = [[] for _ in range(self.num_views)]

        vision_start_token_id = self.tokenizer.encode("<|vision_start|>")[0]
        vision_end_token_id = self.tokenizer.encode("<|vision_end|>")[0]

        vision_start_token_mask = input_ids == vision_start_token_id
        vision_end_token_mask = input_ids == vision_end_token_id

        all_vision_start_token_ids = torch.where(vision_start_token_mask)[1]
        all_vision_end_token_ids = torch.where(vision_end_token_mask)[1]

        for frame_idx, (vision_start, vision_end) in enumerate(
            zip(all_vision_start_token_ids, all_vision_end_token_ids)
        ):
            view_idx = frame_idx // self.num_frames_per_view
            vision_start_end_ids_ranges[view_idx].append(
                (vision_start.item(), vision_end.item() + 1)
            )
            image_token_ids_ranges[view_idx].append((vision_start.item() + 1, vision_end.item()))

        last_vision_end_id = all_vision_end_token_ids[-1]
        traj_and_text_ids_range = (last_vision_end_id.item() + 1, self.prefill_seq_length)

        return vision_start_end_ids_ranges, image_token_ids_ranges, traj_and_text_ids_range

    def _shift_streaming_kv_cache(self):
        """Shift each view's KV cache: move frames 1..N-1 into slots 0..N-2."""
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

    def _ensure_streaming_attention_mask(
        self,
        cache_position: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Build (and cache) the streaming attention mask for the active model version."""
        if self._cached_streaming_attention_mask is None:
            # v1.5 (Cosmos) uses extended view ranges (camera/frame-label tokens);
            # v1 (Qwen3-VL) uses tight per-frame ranges.
            self._cached_streaming_attention_mask = create_streaming_attention_mask_sdpa(
                batch_size=1,
                cache_position=cache_position,
                kv_length=self.max_cache_len,
                vision_start_end_ids_ranges=self.vision_start_end_ids_ranges,
                traj_and_text_ids_range=self.traj_and_text_ids_range,
                valid_length=self.prefill_seq_length,
                device=device,
                dtype=dtype,
                extended=(self.model_version == "v1p5"),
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
        """Run the full first-window prefill: cache KV, the padded position table,
        and the per-view vision ranges that every later streaming window reuses."""
        image_embeds, deepstack_image_embeds = self.vlm.model.visual(
            pixel_values, grid_thw=image_grid_thw
        )
        position_ids, _ = self.vlm.model.get_rope_index(input_ids, image_grid_thw, None, None)

        inputs_embeds, image_mask = self._embed_tokens_with_images(input_ids, image_embeds)

        padding_length = self.max_cache_len - input_ids.shape[1]
        if padding_length > 0:
            last_pos = position_ids[:, :, -1:]
            padding_pos = last_pos + torch.arange(1, padding_length + 1, device=device)
            position_ids = torch.cat([position_ids, padding_pos], dim=-1)

        (vision_start_end_ids_ranges, image_token_ids_ranges, traj_and_text_ids_range) = (
            self._locate_vision_ranges(input_ids[:1])
        )
        cache_position = self._create_cache_position().to(device)

        self._cached_position_ids = position_ids
        self.vision_start_end_ids_ranges = vision_start_end_ids_ranges
        self.image_token_ids_ranges = image_token_ids_ranges
        self.traj_and_text_ids_range = traj_and_text_ids_range

        self.vlm.model.language_model(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=self._past_key_values,
            cache_position=cache_position,
            visual_pos_masks=image_mask[..., 0],
            deepstack_visual_embeds=deepstack_image_embeds,
            streaming_attention_mask=None,
            use_cache=True,
        )

        if hasattr(self.vlm.model.visual, "_cached_pos_embeds"):
            delattr(self.vlm.model.visual, "_cached_pos_embeds")

        for block in self.vlm.model.visual.blocks:
            if hasattr(block.attn, "_num_chunks"):
                delattr(block.attn, "_num_chunks")

        if hasattr(self.vlm.model.language_model, "_cached_deepstack_indices"):
            delattr(self.vlm.model.language_model, "_cached_deepstack_indices")
