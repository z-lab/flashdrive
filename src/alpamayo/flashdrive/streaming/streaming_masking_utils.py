import torch


def create_streaming_attention_mask_sdpa_v1(
    batch_size: int,
    cache_position: torch.Tensor,
    kv_length: int,
    vision_start_end_ids_ranges: list[list[tuple[int, int]]],
    traj_and_text_ids_range: tuple[int, int],
    valid_length: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Create 4D attention mask for streaming VLM using SDPA (v1).

    Query structure: [V0_F3] + [V1_F3] + [V2_F3] + [V3_F3] + [Traj+Text]
    KV structure: [System] + [V0_F0123] + [V1_F0123] + [V2_F0123] + [V3_F0123] + [Traj+Text]

    Attention rules:
    1. System tokens are fully visible to all query tokens
    2. View_i's F3 can attend to View0~View_i (all frames), causal within own F3
    3. Traj+Text can attend to all previous content, causal within itself

    Visual representation (■ = attend, □ = masked, ◣ = causal):

                  KV: | Sys | V0_Frames | V1_Frames | V2_Frames | V3_Frames | Traj+Text |
    Query:           |     | F0 F1 F2 F3| F0 F1 F2 F3| F0 F1 F2 F3| F0 F1 F2 F3|           |
    -----------------|-----|-----------|-----------|-----------|-----------|-----------|
    V0_F3            |  ■  |  ■  ■  ■ ◣ |  □  □  □  □|  □  □  □  □|  □  □  □  □|     □     |
    V1_F3            |  ■  |  ■  ■  ■  ■|  ■  ■  ■ ◣ |  □  □  □  □|  □  □  □  □|     □     |
    V2_F3            |  ■  |  ■  ■  ■  ■|  ■  ■  ■  ■|  ■  ■  ■ ◣ |  □  □  □  □|     □     |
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

    view_kv_ranges = []
    for view_idx in range(num_views):
        view_start = vision_start_end_ids_ranges[view_idx][0][0]
        view_end = vision_start_end_ids_ranges[view_idx][-1][1]
        view_kv_ranges.append((view_start, view_end))

    system_end = view_kv_ranges[0][0]

    q_offset = 0
    query_view_mapping = []

    for view_idx in range(num_views):
        last_frame_start, last_frame_end = vision_start_end_ids_ranges[view_idx][-1]
        frame_length = last_frame_end - last_frame_start
        query_view_mapping.append((q_offset, q_offset + frame_length, view_idx, False, last_frame_start))
        q_offset += frame_length

    traj_start_kv, traj_end_kv = traj_and_text_ids_range
    traj_length = traj_end_kv - traj_start_kv
    query_view_mapping.append((q_offset, q_offset + traj_length, num_views, True, traj_start_kv))

    for q_start, q_end, view_idx, is_traj_text, frame_start_kv in query_view_mapping:
        region_length = q_end - q_start

        attention_mask[:, :, q_start:q_end, :system_end] = 0

        if not is_traj_text:
            for prev_idx in range(view_idx):
                prev_start, prev_end = view_kv_ranges[prev_idx]
                attention_mask[:, :, q_start:q_end, prev_start:prev_end] = 0

            for frame_idx in range(len(vision_start_end_ids_ranges[view_idx]) - 1):
                f_start, f_end = vision_start_end_ids_ranges[view_idx][frame_idx]
                attention_mask[:, :, q_start:q_end, f_start:f_end] = 0

            q_indices = torch.arange(region_length, device=device).unsqueeze(1)
            kv_indices = torch.arange(region_length, device=device).unsqueeze(0)
            causal_mask = kv_indices <= q_indices

            attention_mask[:, :, q_start:q_end, frame_start_kv:frame_start_kv + region_length] = torch.where(
                causal_mask.unsqueeze(0).unsqueeze(0),
                torch.tensor(0.0, dtype=dtype, device=device),
                torch.tensor(min_val, dtype=dtype, device=device),
            )
        else:
            for v_idx in range(num_views):
                v_start, v_end = view_kv_ranges[v_idx]
                attention_mask[:, :, q_start:q_end, v_start:v_end] = 0

            q_indices = torch.arange(region_length, device=device).unsqueeze(1)
            kv_indices = torch.arange(region_length, device=device).unsqueeze(0)
            causal_mask = kv_indices <= q_indices

            attention_mask[:, :, q_start:q_end, frame_start_kv:frame_start_kv + region_length] = torch.where(
                causal_mask.unsqueeze(0).unsqueeze(0),
                torch.tensor(0.0, dtype=dtype, device=device),
                torch.tensor(min_val, dtype=dtype, device=device),
            )

    if valid_length < kv_length:
        attention_mask[:, :, :, valid_length:] = min_val

    return attention_mask


def create_streaming_attention_mask_sdpa_v1p5(
    batch_size: int,
    cache_position: torch.Tensor,
    kv_length: int,
    vision_start_end_ids_ranges: list[list[tuple[int, int]]],
    traj_and_text_ids_range: tuple[int, int],
    valid_length: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create 4D attention mask for streaming VLM using SDPA (v1.5).

    Compared to the original ``create_streaming_attention_mask_sdpa_v1``, this version
    uses *extended* view ranges that include camera name tokens and frame label
    tokens that sit in the gaps between views / between frames.

    Query structure: [V0_F3] + [V1_F3] + [V2_F3] + [V3_F3] + [Traj+Text]
    KV structure:
        [Sys] [cam0 lbl][V0_F0123 + frame_lbls] [cam1 lbl][V1_F0123 + frame_lbls] ... [Traj+Text]

    Attention rules for View_i's F3 query:
        1. System prompt (before any camera content)
        2. Camera labels + frame labels + vision frames of View_0 .. View_{i-1} (fully)
        3. Own view's camera label + frame labels + frames 0-2 + frame 3 label (fully)
        4. Causal within own F3 vision block [VS_last .. VE_last+1)

    Traj+Text sees all views (extended) + causal within itself.

    Visual representation (■ = attend, □ = masked, ◣ = causal):
    "Ext" = camera label + frame labels + vision frames for the entire view.

                  KV: | Sys |  V0_Ext   |  V1_Ext   |  V2_Ext   |  V3_Ext   | Traj+Text |
    Query:           |     | cam+F0..F3| cam+F0..F3| cam+F0..F3| cam+F0..F3|           |
    -----------------|-----|-----------|-----------|-----------|-----------|-----------|
    V0_F3            |  ■  |  ■  ■  ■ ◣ |  □  □  □  □|  □  □  □  □|  □  □  □  □|     □     |
    V1_F3            |  ■  |  ■  ■  ■  ■|  ■  ■  ■ ◣ |  □  □  □  □|  □  □  □  □|     □     |
    V2_F3            |  ■  |  ■  ■  ■  ■|  ■  ■  ■  ■|  ■  ■  ■ ◣ |  □  □  □  □|     □     |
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

    view_ext_ranges = []
    for view_idx in range(num_views):
        if view_idx == 0:
            ext_start = vision_start_end_ids_ranges[0][0][0]
        else:
            ext_start = vision_start_end_ids_ranges[view_idx - 1][-1][1]
        ext_end = vision_start_end_ids_ranges[view_idx][-1][1]
        view_ext_ranges.append((ext_start, ext_end))

    system_end = view_ext_ranges[0][0]

    q_offset = 0
    query_view_mapping = []

    for view_idx in range(num_views):
        last_frame_start, last_frame_end = vision_start_end_ids_ranges[view_idx][-1]
        frame_length = last_frame_end - last_frame_start
        query_view_mapping.append((q_offset, q_offset + frame_length, view_idx, False, last_frame_start))
        q_offset += frame_length

    traj_start_kv, traj_end_kv = traj_and_text_ids_range
    traj_length = traj_end_kv - traj_start_kv
    query_view_mapping.append((q_offset, q_offset + traj_length, num_views, True, traj_start_kv))

    for q_start, q_end, view_idx, is_traj_text, frame_start_kv in query_view_mapping:
        region_length = q_end - q_start

        attention_mask[:, :, q_start:q_end, :system_end] = 0

        if not is_traj_text:
            for prev_idx in range(view_idx):
                prev_start, prev_end = view_ext_ranges[prev_idx]
                attention_mask[:, :, q_start:q_end, prev_start:prev_end] = 0

            own_ext_start = view_ext_ranges[view_idx][0]
            attention_mask[:, :, q_start:q_end, own_ext_start:frame_start_kv] = 0

            q_indices = torch.arange(region_length, device=device).unsqueeze(1)
            kv_indices = torch.arange(region_length, device=device).unsqueeze(0)
            causal_mask = kv_indices <= q_indices

            attention_mask[:, :, q_start:q_end, frame_start_kv:frame_start_kv + region_length] = torch.where(
                causal_mask.unsqueeze(0).unsqueeze(0),
                torch.tensor(0.0, dtype=dtype, device=device),
                torch.tensor(min_val, dtype=dtype, device=device),
            )
        else:
            for v_idx in range(num_views):
                v_start, v_end = view_ext_ranges[v_idx]
                attention_mask[:, :, q_start:q_end, v_start:v_end] = 0

            q_indices = torch.arange(region_length, device=device).unsqueeze(1)
            kv_indices = torch.arange(region_length, device=device).unsqueeze(0)
            causal_mask = kv_indices <= q_indices

            attention_mask[:, :, q_start:q_end, frame_start_kv:frame_start_kv + region_length] = torch.where(
                causal_mask.unsqueeze(0).unsqueeze(0),
                torch.tensor(0.0, dtype=dtype, device=device),
                torch.tensor(min_val, dtype=dtype, device=device),
            )

    if valid_length < kv_length:
        attention_mask[:, :, :, valid_length:] = min_val

    return attention_mask