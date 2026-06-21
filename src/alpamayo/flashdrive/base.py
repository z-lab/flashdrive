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

"""Shared FlashDrive scaffold.

`FlashDriveBaseMixin` holds the feature-agnostic machinery used by every
FlashDrive rollout: state init, torch.compile-wrapped primitives
(`_encode` / `_prefill` / `_decode` / `_action`), the StaticCache setup, the
standard token-by-token decode loop, the shared action-sampling tail, and the
single `_rollout` driver that the public `sample_trajectories_from_flashdrive`
dispatches to. The streaming- and dflash-specific behaviour it calls into lives
in :mod:`alpamayo.flashdrive.streaming_patch` and
:mod:`alpamayo.flashdrive.dflash_patch`; both are mixed onto the model together
with this class by :func:`alpamayo.flashdrive.apply.apply_flashdrive`.
"""

import logging
from typing import Any

import einops
import numpy as np
import torch
from transformers.generation.logits_process import (
    LogitsProcessorList,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

from alpamayo.flashdrive.system import StaticCache, patch_for_torch_compile
from alpamayo.models.token_utils import (
    extract_text_tokens,
    replace_padding_after_eos,
    to_special_token,
)
from alpamayo.models.base_model import ExpertLogitsProcessor

logger = logging.getLogger(__name__)


class FlashDriveBaseMixin:
    """Feature-agnostic FlashDrive machinery shared by all rollouts."""

    def _init_flashdrive_state(
        self,
        model_version: str = "v1",
        num_views: int = 4,
        num_frames_per_view: int = 4,
        num_image_tokens_per_frame: int = 180,
    ):
        self.model_version = model_version
        self._past_key_values = None
        self._cached_position_ids = None
        self._cached_attention_mask = None
        self._cached_streaming_attention_mask = None
        self._cached_rope_deltas = None
        self.vision_start_end_ids_ranges = None
        self.image_token_ids_ranges = None
        self.traj_and_text_ids_range = None
        self.is_first_prefill = True
        self._torch_compile = "max-autotune"
        self.num_views = num_views
        self.num_frames_per_view = num_frames_per_view
        self.num_image_tokens_per_frame = num_image_tokens_per_frame

    # =========================== Properties ===========================

    @property
    def traj_start_token_id(self) -> int:
        if not hasattr(self, "_traj_start_token_id"):
            self._traj_start_token_id = self.tokenizer.convert_tokens_to_ids(
                to_special_token("traj_future_start")
            )
        return self._traj_start_token_id

    @property
    def num_action_tokens(self) -> int:
        return self.action_space.get_action_space_dims()[0]

    # =========================== Utility Methods ===========================

    def _build_logits_processor(
        self,
        temperature: float,
        top_k: int | None,
        top_p: float,
    ) -> LogitsProcessorList:
        processors = [
            ExpertLogitsProcessor(
                traj_token_offset=self.config.traj_token_start_idx,
                traj_vocab_size=self.config.traj_vocab_size,
            )
        ]
        if temperature > 0 and temperature != 1.0:
            processors.append(TemperatureLogitsWarper(temperature))
        if top_k is not None and top_k > 0:
            processors.append(TopKLogitsWarper(top_k=top_k, min_tokens_to_keep=1))
        if top_p < 1.0:
            processors.append(TopPLogitsWarper(top_p=top_p, min_tokens_to_keep=1))
        return LogitsProcessorList(processors)

    def _find_traj_start_positions(self, output_ids: torch.Tensor) -> torch.Tensor:
        traj_start_mask = output_ids == self.traj_start_token_id
        has_traj_start = traj_start_mask.any(dim=1)

        if not has_traj_start.all():
            missing = (~has_traj_start).nonzero(as_tuple=True)[0].tolist()
            logger.warning(f"No <traj_future_start> token found in sequences: {missing}")

        return torch.where(
            has_traj_start,
            traj_start_mask.int().argmax(dim=1),
            output_ids.shape[1] - 1,
        )

    def _crop_static_cache(self, valid_length: int):
        for layer in self._past_key_values.layers:
            if layer.is_initialized:
                layer.keys[:, :, valid_length:, :].zero_()
                layer.values[:, :, valid_length:, :].zero_()

    def _setup_static_cache(self, max_cache_len: int, max_batch_size: int, reset: bool):
        """Lazily create the shared StaticCache; optionally reset it each call."""
        if not hasattr(self, "_past_key_values") or self._past_key_values is None:
            self._past_key_values = StaticCache(
                config=self.vlm.config,
                max_cache_len=max_cache_len,
                max_batch_size=max_batch_size,
                offloading=False,
            )
        if reset:
            self._past_key_values.reset()

    # =========================== Compiled Functions ===========================

    def _dispatch_compiled(self, fn, compiled_attr: str):
        """Run ``fn`` directly, or via a cached ``torch.compile`` + cudagraph step.

        Shared tail for every compiled primitive: when compilation is disabled
        (``_torch_compile is None``) it calls ``fn`` eagerly; otherwise it lazily
        compiles ``fn`` (after a warmup call), caches it under ``compiled_attr``,
        and dispatches it inside a fresh cudagraph step.
        """
        if self._torch_compile is None:
            return fn()
        if not hasattr(self, compiled_attr):
            fn()  # Warmup
            setattr(self, compiled_attr, torch.compile(
                fn, mode=self._torch_compile, fullgraph=True
            ))
        torch.compiler.cudagraph_mark_step_begin()
        return getattr(self, compiled_attr)()

    def _build_action_position_ids(
        self,
        streaming: bool,
        rope_deltas: torch.Tensor | None,
        action_start_pos: torch.Tensor,
        batch_size: int,
        num_samples: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Position ids for the action-expert forward (shared by all rollouts)."""
        if streaming:
            return self._cached_position_ids
        position_ids = torch.arange(self.num_action_tokens, device=device)
        position_ids = einops.repeat(position_ids, "t -> 3 b t", b=batch_size * num_samples).clone()
        position_ids += (rope_deltas + action_start_pos[None, :, None]).to(device)
        return position_ids

    def _encode(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if not hasattr(self, "_encode_fn"):
            self._encode_pixel_values = torch.empty_like(pixel_values)
            self._encode_image_grid_thw = torch.empty_like(image_grid_thw)

            def encode_fn():
                pixels = self._encode_pixel_values.type(self.vlm.model.visual.dtype)
                return self.vlm.model.visual(pixels, grid_thw=self._encode_image_grid_thw)

            self._encode_fn = encode_fn

        self._encode_pixel_values.copy_(pixel_values)
        self._encode_image_grid_thw.copy_(image_grid_thw)

        return self._dispatch_compiled(self._encode_fn, "_compiled_encode_fn")

    def _prefill(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        cache_position: torch.Tensor,
        visual_pos_masks: torch.Tensor,
        deepstack_image_embeds: list[torch.Tensor],
        streaming_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not hasattr(self, "_prefill_fn"):
            self._prefill_inputs_embeds = torch.empty_like(inputs_embeds)
            self._prefill_position_ids = torch.empty_like(position_ids)
            self._prefill_cache_position = torch.empty_like(cache_position)
            self._prefill_visual_pos_masks = torch.empty_like(visual_pos_masks)
            self._prefill_deepstack_embeds = [torch.empty_like(e) for e in deepstack_image_embeds]

            if streaming_attention_mask is not None:
                self._prefill_streaming_attention_mask = torch.empty_like(streaming_attention_mask)
            else:
                self._prefill_streaming_attention_mask = None

            def prefill_fn():
                hidden = self.vlm.model.language_model(
                    inputs_embeds=self._prefill_inputs_embeds,
                    position_ids=self._prefill_position_ids,
                    past_key_values=self._past_key_values,
                    cache_position=self._prefill_cache_position,
                    visual_pos_masks=self._prefill_visual_pos_masks,
                    deepstack_visual_embeds=self._prefill_deepstack_embeds,
                    streaming_attention_mask=self._prefill_streaming_attention_mask,
                    use_cache=True,
                ).last_hidden_state[:, -1]
                return self.vlm.lm_head(hidden)

            self._prefill_fn = prefill_fn

        self._prefill_inputs_embeds.copy_(inputs_embeds)
        self._prefill_position_ids.copy_(position_ids)
        self._prefill_cache_position.copy_(cache_position)
        self._prefill_visual_pos_masks.copy_(visual_pos_masks)
        for buf, emb in zip(self._prefill_deepstack_embeds, deepstack_image_embeds):
            buf.copy_(emb)

        if streaming_attention_mask is not None and self._prefill_streaming_attention_mask is not None:
            self._prefill_streaming_attention_mask.copy_(streaming_attention_mask)

        return self._dispatch_compiled(self._prefill_fn, "_compiled_prefill_fn")

    def _decode(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cache_position: torch.Tensor,
        mode: str = "streaming",
    ) -> torch.Tensor:
        fn_attr = f"_decode_fn_{mode}"
        compiled_attr = f"_compiled_decode_fn_{mode}"
        input_ids_attr = f"_decode_input_ids_{mode}"
        pos_ids_attr = f"_decode_position_ids_{mode}"
        cache_pos_attr = f"_decode_cache_position_{mode}"

        if not hasattr(self, fn_attr):
            setattr(self, input_ids_attr, torch.empty_like(input_ids))
            setattr(self, pos_ids_attr, torch.empty_like(position_ids))
            setattr(self, cache_pos_attr, torch.empty_like(cache_position))

            decode_input_ids = getattr(self, input_ids_attr)
            decode_position_ids = getattr(self, pos_ids_attr)
            decode_cache_position = getattr(self, cache_pos_attr)

            def decode_fn():
                hidden = self.vlm.model.language_model(
                    input_ids=decode_input_ids,
                    position_ids=decode_position_ids,
                    past_key_values=self._past_key_values,
                    cache_position=decode_cache_position,
                    use_cache=True,
                ).last_hidden_state[:, -1]
                return self.vlm.lm_head(hidden)

            setattr(self, fn_attr, decode_fn)

        getattr(self, input_ids_attr).copy_(input_ids)
        getattr(self, pos_ids_attr).copy_(position_ids)
        getattr(self, cache_pos_attr).copy_(cache_position)

        return self._dispatch_compiled(getattr(self, fn_attr), compiled_attr)

    def _action(
        self,
        num_action_tokens: int,
        total_samples: int,
        device: torch.device,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        cache_position: torch.Tensor,
        mode: str = "streaming",
        diffusion_kwargs: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        fn_attr = f"_action_fn_{mode}"
        compiled_attr = f"_compiled_action_fn_{mode}"
        pos_ids_attr = f"_action_position_ids_{mode}"
        attn_mask_attr = f"_action_attention_mask_{mode}"
        cache_pos_attr = f"_action_cache_position_{mode}"
        noise_attr = f"_action_noise_{mode}"

        if not hasattr(self, fn_attr):
            setattr(self, pos_ids_attr, torch.empty_like(position_ids))
            setattr(self, attn_mask_attr, torch.empty_like(attention_mask))
            setattr(self, cache_pos_attr, torch.empty_like(cache_position))
            setattr(self, noise_attr, torch.empty(
                total_samples, *self.action_space.get_action_space_dims(), device=device, dtype=torch.bfloat16
            ))

            expert_kwargs = {"is_causal": False} if self.config.expert_non_causal_attention else {}
            action_dims = self.action_space.get_action_space_dims()

            action_position_ids = getattr(self, pos_ids_attr)
            action_attention_mask = getattr(self, attn_mask_attr)
            action_cache_position = getattr(self, cache_pos_attr)
            action_noise = getattr(self, noise_attr)

            def step_fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                action_embeds = self.action_in_proj(x, t)
                if action_embeds.dim() == 2:
                    action_embeds = action_embeds.view(x.shape[0], num_action_tokens, -1)

                hidden = self.expert(
                    inputs_embeds=action_embeds,
                    position_ids=action_position_ids,
                    past_key_values=self._past_key_values,
                    attention_mask=action_attention_mask,
                    cache_position=action_cache_position,
                    use_cache=True,
                    **expert_kwargs,
                ).last_hidden_state[:, -num_action_tokens:]
                return self.action_out_proj(hidden).view(-1, *action_dims)

            def action_fn():
                return self.diffusion.sample(
                    noise=action_noise,
                    batch_size=total_samples,
                    step_fn=step_fn,
                    device=device,
                    return_all_steps=False,
                    **(diffusion_kwargs or {}),
                )

            setattr(self, fn_attr, action_fn)

        getattr(self, pos_ids_attr).copy_(position_ids)
        getattr(self, attn_mask_attr).copy_(attention_mask)
        getattr(self, cache_pos_attr).copy_(cache_position)

        getattr(self, noise_attr).normal_()

        return self._dispatch_compiled(getattr(self, fn_attr), compiled_attr)

    # =========================== Shared rollout phases ===========================

    def _standard_decode_loop(
        self,
        logits: torch.Tensor,
        output_ids: torch.Tensor,
        logits_processor: LogitsProcessorList,
        unfinished: torch.Tensor,
        cur_pos: int,
        max_new_tokens: int,
        mode: str,
        device: torch.device,
    ) -> tuple[torch.Tensor, int]:
        """Token-by-token multinomial decode shared by the non-dflash rollouts."""
        for _ in range(max_new_tokens):
            logits = logits_processor(output_ids, logits)
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)

            next_token = torch.where(unfinished, next_token, self.tokenizer.pad_token_id)
            output_ids = torch.cat([output_ids, next_token.unsqueeze(-1)], dim=-1)

            unfinished = unfinished & (next_token != self.traj_start_token_id)
            if not unfinished.any():
                self._decode(
                    input_ids=next_token.unsqueeze(-1),
                    position_ids=self._cached_position_ids,
                    cache_position=torch.tensor([cur_pos], device=device),
                    mode=mode,
                )
                cur_pos += 1
                break

            logits = self._decode(
                input_ids=next_token.unsqueeze(-1),
                position_ids=self._cached_position_ids,
                cache_position=torch.tensor([cur_pos], device=device),
                mode=mode,
            )
            cur_pos += 1

        return output_ids, cur_pos

    def _sample_actions_and_format(
        self,
        *,
        action_position_ids: torch.Tensor,
        action_start_pos: torch.Tensor,
        cur_pos: int,
        mode: str,
        batch_size: int,
        num_samples: int,
        num_traj_samples: int,
        num_traj_sets: int,
        ego_history_xyz: torch.Tensor,
        ego_history_rot: torch.Tensor,
        output_ids: torch.Tensor,
        diffusion_kwargs: dict[str, Any] | None,
        return_extra: bool,
        extra_broadcast: bool,
        device: torch.device,
    ):
        """Action-expert diffusion sampling + trajectory formatting (shared tail)."""
        indices = torch.arange(self._past_key_values.max_cache_len, device=device).expand(num_samples, -1)
        is_prompt = indices < action_start_pos[:, None]
        is_action = (indices >= cur_pos) & (indices < cur_pos + self.num_action_tokens)
        attention_mask = torch.where(
            (is_prompt | is_action)[:, None, None, :], 0.0, torch.finfo(torch.float32).min
        )

        cache_position = torch.arange(cur_pos, cur_pos + self.num_action_tokens, device=device)

        sampled_action = self._action(
            num_action_tokens=self.num_action_tokens,
            total_samples=batch_size * num_samples,
            device=device,
            position_ids=action_position_ids,
            cache_position=cache_position,
            attention_mask=attention_mask,
            mode=mode,
            diffusion_kwargs=diffusion_kwargs,
        )

        hist_xyz = einops.repeat(ego_history_xyz[:, -1], "b ... -> (b n) ...", n=num_samples)
        hist_rot = einops.repeat(ego_history_rot[:, -1], "b ... -> (b n) ...", n=num_samples)
        pred_xyz, pred_rot = self.action_space.action_to_traj(sampled_action, hist_xyz, hist_rot)
        pred_xyz = einops.rearrange(
            pred_xyz, "(b ns nj) ... -> b ns nj ...", ns=num_traj_sets, nj=num_traj_samples
        )
        pred_rot = einops.rearrange(
            pred_rot, "(b ns nj) ... -> b ns nj ...", ns=num_traj_sets, nj=num_traj_samples
        )

        if return_extra:
            extra = extract_text_tokens(self.tokenizer, output_ids)
            for key in extra:
                if extra_broadcast:
                    extra[key] = np.broadcast_to(
                        np.array(extra[key]).reshape(batch_size, 1, 1),
                        [batch_size, num_traj_sets, num_traj_samples],
                    ).copy()
                else:
                    extra[key] = np.array(extra[key]).reshape(
                        [batch_size, num_traj_sets, num_traj_samples]
                    )
            return pred_xyz, pred_rot, extra
        return pred_xyz, pred_rot

    # =========================== Unified rollout driver ===========================

    @torch.inference_mode()
    def _rollout(
        self,
        data: dict[str, Any],
        *,
        streaming: bool,
        dflash: bool,
        torch_compile: str,
        top_p: float,
        top_k: int | None,
        max_new_tokens: int,
        temperature: float,
        num_traj_samples: int,
        num_traj_sets: int,
        diffusion_kwargs: dict[str, Any] | None,
        fuse_qkv: bool = False,
        fuse_gate_up: bool = False,
        **kwargs: Any,
    ):
        self._torch_compile = torch_compile
        # The plain (no-streaming, no-dflash) path patches in "non_streaming" mode;
        # every other combination (including dflash-without-streaming) patches in
        # "streaming" mode. This matches the original FlashDrive behaviour exactly.
        patch_mode = "non_streaming" if (not streaming and not dflash) else "streaming"
        if torch_compile and not hasattr(self, "_patched_for_compile"):
            patch_for_torch_compile(self, mode=patch_mode, fuse_qkv=fuse_qkv, fuse_gate_up=fuse_gate_up)
            self._patched_for_compile = True
        if dflash:
            self._ensure_dflash_refs()

        # `mode` keys the per-shape compiled-function caches (_decode/_action/...).
        mode = "streaming" if streaming else "non_streaming"
        return_extra = kwargs.get("return_extra", False)

        tokenized = data["tokenized_data"]
        input_ids = tokenized["input_ids"]
        pixel_values = tokenized["pixel_values"]
        image_grid_thw = tokenized["image_grid_thw"]
        attention_mask = tokenized.get("attention_mask", None)
        ego_history_xyz = data["ego_history_xyz"]
        ego_history_rot = data["ego_history_rot"]

        batch_size, num_traj_groups, _, _ = ego_history_xyz.shape
        num_samples = num_traj_samples * num_traj_sets
        assert num_traj_groups == 1, "Only one trajectory group is supported."
        device = input_ids.device

        input_ids = self.fuse_traj_tokens(
            input_ids, {"ego_history_xyz": ego_history_xyz, "ego_history_rot": ego_history_rot}
        )
        block_size = self._dflash_block_size if dflash else 0

        # ---- cache sizing + lazy allocation ----
        if streaming:
            if self.is_first_prefill:
                self.prefill_seq_length = input_ids.shape[1]
            self.max_cache_len = (
                self.prefill_seq_length + max_new_tokens + block_size + self.num_action_tokens
            )
        else:
            seq_len = input_ids.shape[1]
            self.max_cache_len = seq_len + max_new_tokens + block_size + self.num_action_tokens
        self._setup_static_cache(
            max_cache_len=self.max_cache_len,
            max_batch_size=num_samples * batch_size,
            reset=(not streaming),
        )

        # ---- streaming first prefill: cache KV and bail out ----
        if streaming and self.is_first_prefill:
            logger.info("Streaming: First prefill - caching KV, position_ids, and attention_mask.")
            self._first_prefill(input_ids, attention_mask, pixel_values, image_grid_thw, device)
            self._update_past_key_values()
            self.is_first_prefill = False
            return (None, None, None) if return_extra else (None, None)

        logits_processor = self._build_logits_processor(temperature, top_k, top_p)

        # ---- prefill phase (streaming vs non-streaming) ----
        if streaming:
            vision_start_token_id = self.tokenizer.encode("<|vision_start|>")[0]
            first_vision_start = torch.where(input_ids == vision_start_token_id)[1][0].item()
            input_ids = input_ids[:, first_vision_start:]
            cache_position = self._create_cache_position().to(device)
            seq_len = input_ids.shape[1]
            inputs_embeds = self.vlm.model.get_input_embeddings()(input_ids)
            image_embeds, deepstack_image_embeds = self._encode(pixel_values, image_grid_thw)
            image_mask = (input_ids == self.vlm.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
            prefill_position_ids = self._cached_position_ids
            prefill_streaming_mask = self._ensure_streaming_attention_mask(cache_position, device)
            rope_deltas = None
        else:
            seq_len = input_ids.shape[1]
            position_ids, rope_deltas = self.vlm.model.get_rope_index(
                input_ids, image_grid_thw, None, None
            )
            inputs_embeds = self.vlm.model.get_input_embeddings()(input_ids)
            image_embeds, deepstack_image_embeds = self._encode(pixel_values, image_grid_thw)
            image_mask = (input_ids == self.vlm.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
            cache_position = torch.arange(seq_len, device=device)
            prefill_position_ids = position_ids
            prefill_streaming_mask = None

        if dflash:
            return self._dflash_generate(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                image_mask=image_mask,
                deepstack_image_embeds=deepstack_image_embeds,
                cache_position=cache_position,
                prefill_position_ids=prefill_position_ids,
                prefill_streaming_mask=prefill_streaming_mask,
                rope_deltas=rope_deltas,
                seq_len=seq_len,
                streaming=streaming,
                mode=mode,
                max_new_tokens=max_new_tokens,
                num_samples=num_samples,
                num_traj_samples=num_traj_samples,
                num_traj_sets=num_traj_sets,
                batch_size=batch_size,
                ego_history_xyz=ego_history_xyz,
                ego_history_rot=ego_history_rot,
                diffusion_kwargs=diffusion_kwargs,
                return_extra=return_extra,
                device=device,
            )

        logits = self._prefill(
            inputs_embeds=inputs_embeds,
            position_ids=prefill_position_ids,
            cache_position=cache_position,
            visual_pos_masks=image_mask[..., 0],
            deepstack_image_embeds=deepstack_image_embeds,
            streaming_attention_mask=prefill_streaming_mask,
        )

        # ---- standard decode ----
        output_ids = input_ids.clone()
        if num_samples > 1:
            self._past_key_values.expand_batch()
            logits = logits.expand(num_samples, -1).contiguous()
            output_ids = output_ids.expand(num_samples, -1).contiguous()
        unfinished = torch.ones(batch_size * num_samples, dtype=torch.bool, device=device)
        cur_pos = cache_position[-1].item() + 1

        output_ids, cur_pos = self._standard_decode_loop(
            logits, output_ids, logits_processor, unfinished, cur_pos, max_new_tokens, mode, device
        )

        output_ids = replace_padding_after_eos(
            token_ids=output_ids,
            eos_token_id=self.traj_start_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        traj_start_pos = self._find_traj_start_positions(output_ids)
        action_start_pos = traj_start_pos + 1

        action_position_ids = self._build_action_position_ids(
            streaming, rope_deltas, action_start_pos, batch_size, num_samples, device
        )

        result = self._sample_actions_and_format(
            action_position_ids=action_position_ids,
            action_start_pos=action_start_pos,
            cur_pos=cur_pos,
            mode=mode,
            batch_size=batch_size,
            num_samples=num_samples,
            num_traj_samples=num_traj_samples,
            num_traj_sets=num_traj_sets,
            ego_history_xyz=ego_history_xyz,
            ego_history_rot=ego_history_rot,
            output_ids=output_ids,
            diffusion_kwargs=diffusion_kwargs,
            return_extra=return_extra,
            extra_broadcast=False,
            device=device,
        )

        if streaming:
            self._crop_static_cache(self.prefill_seq_length)
            self._update_past_key_values()

        return result

    # =========================== Entry point ===========================

    def sample_trajectories_from_flashdrive(
        self,
        data: dict[str, Any],
        streaming: bool = False,
        dflash: bool = False,
        top_p: float = 0.98,
        top_k: int | None = None,
        max_new_tokens: int = 128,
        temperature: float = 0.6,
        num_traj_samples: int = 6,
        num_traj_sets: int = 1,
        diffusion_kwargs: dict[str, Any] | None = None,
        fuse_qkv: bool = False,
        fuse_gate_up: bool = False,
        torch_compile: str = "max-autotune",
        **kwargs: Any,
    ):
        return self._rollout(
            data,
            streaming=streaming,
            dflash=dflash,
            torch_compile=torch_compile,
            top_p=top_p,
            top_k=top_k,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            num_traj_samples=num_traj_samples,
            num_traj_sets=num_traj_sets,
            diffusion_kwargs=diffusion_kwargs,
            fuse_qkv=fuse_qkv,
            fuse_gate_up=fuse_gate_up,
            **kwargs,
        )
