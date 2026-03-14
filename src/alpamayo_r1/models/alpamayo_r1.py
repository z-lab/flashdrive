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

import copy
import logging
from typing import Any

import einops
import hydra.utils as hyu
import numpy as np
import torch
from transformers import AutoConfig, AutoModel
from alpamayo_r1.flashdrive.system import StaticCache
from transformers.generation.logits_process import (
    LogitsProcessor,
    LogitsProcessorList,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

from alpamayo_r1.action_space import ActionSpace
from alpamayo_r1.models.base_model import ReasoningVLA
from alpamayo_r1.config import AlpamayoR1Config
from alpamayo_r1.diffusion.base import BaseDiffusion
from alpamayo_r1.flashdrive.system import patch_for_torch_compile
from alpamayo_r1.flashdrive.token_utils import (
    extract_text_tokens,
    replace_padding_after_eos,
    to_special_token,
)
from alpamayo_r1.flashdrive.streaming import create_streaming_attention_mask_sdpa
from alpamayo_r1.flashdrive.dflash import (
    build_target_layer_ids,
    sample_tokens,
    _TrajectoryTokenMask,
    GenerationStats,
)

logger = logging.getLogger(__name__)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
logger.setLevel(logging.INFO)


class ExpertLogitsProcessor(LogitsProcessor):

    def __init__(self, traj_token_offset: int, traj_vocab_size: int):
        super().__init__()
        self.traj_token_offset = traj_token_offset
        self.traj_vocab_size = traj_vocab_size

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        scores[:, self.traj_token_offset : self.traj_token_offset + self.traj_vocab_size] = float("-inf")
        return scores


class FlashDriveAlpamayoR1(ReasoningVLA):

    config_class: type[AlpamayoR1Config] = AlpamayoR1Config
    base_model_prefix = "vlm"

    def __init__(
        self,
        config: AlpamayoR1Config,
        pretrained_modules: dict[str, torch.nn.Module] | None = None,
        original_vocab_size: int | None = None,
    ):
        super().__init__(config, pretrained_modules, original_vocab_size, print_param_count=False)

        expert_config = copy.deepcopy(self.vlm.config.text_config)
        if config.expert_cfg is not None:
            for key, value in config.expert_cfg.items():
                setattr(expert_config, key, value)
        self.expert = AutoModel.from_config(expert_config)

        self.action_space: ActionSpace = hyu.instantiate(config.action_space_cfg)
        self.diffusion: BaseDiffusion = hyu.instantiate(
            config.diffusion_cfg,
            x_dims=self.action_space.get_action_space_dims(),
        )

        self.action_in_proj = hyu.instantiate(
            config.action_in_proj_cfg,
            in_dims=self.action_space.get_action_space_dims(),
            out_dim=expert_config.hidden_size,
        )
        self.action_out_proj = hyu.instantiate(
            config.action_out_proj_cfg,
            in_features=expert_config.hidden_size,
            out_features=self.action_space.get_action_space_dims()[-1],
        )

        expert_dtype = self.expert.dtype
        if self.config.keep_same_dtype:
            self.diffusion = self.diffusion.to(dtype=expert_dtype)
            self.action_in_proj = self.action_in_proj.to(dtype=expert_dtype)
            self.action_out_proj = self.action_out_proj.to(dtype=expert_dtype)

        self.post_init()

        self.num_views = 4
        self.num_frames_per_view = 4
        self.num_image_tokens_per_frame = 180

        self._past_key_values = None
        self._cached_position_ids = None
        self._cached_attention_mask = None
        self._cached_streaming_attention_mask = None
        self._cached_rope_deltas = None
        self.vision_start_end_ids_ranges = None
        self.traj_and_text_ids_range = None
        self.is_first_prefill = True

        self._torch_compile = "max-autotune"

    def setup_patch_for_torch_compile(
        self,
        torch_compile: str,
        mode: str, 
        fuse_qkv: bool = True, 
        fuse_gate_up: bool = True,
    ):
        self._torch_compile = torch_compile
        if not hasattr(self, "_patched_for_compile"):
            patch_for_torch_compile(self, mode=mode, fuse_qkv=fuse_qkv, fuse_gate_up=fuse_gate_up)
            self._patched_for_compile = True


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
    

    def setup_dflash(
        self,
        draft_model: torch.nn.Module,
        target_layer_ids: list[int] | None = None,
        mask_token_id: int | None = None,
        block_size: int = 8,
    ):
        self._draft_model = draft_model
        self._dflash_block_size = getattr(draft_model, "block_size", block_size)

        if target_layer_ids is not None:
            self._dflash_target_layer_ids = target_layer_ids
        elif hasattr(draft_model, "target_layer_ids"):
            self._dflash_target_layer_ids = draft_model.target_layer_ids
        else:
            self._dflash_target_layer_ids = build_target_layer_ids(
                self.vlm.config.text_config.num_hidden_layers,
                draft_model.config.num_hidden_layers,
            )

        if mask_token_id is not None:
            self._dflash_mask_token_id = mask_token_id
        else:
            mid = getattr(draft_model, "mask_token_id", None)
            if mid is None:
                mid = getattr(draft_model.config, "mask_token_id", None)
            self._dflash_mask_token_id = mid

        self._dflash_logits_processor = _TrajectoryTokenMask(
            traj_token_offset=self.config.traj_token_start_idx,
            traj_vocab_size=self.config.traj_vocab_size,
        )

        self._dflash_refs_initialized = False

        logger.info(
            f"DFlash configured: block_size={self._dflash_block_size}, "
            f"target_layers={self._dflash_target_layer_ids}, "
            f"mask_token_id={self._dflash_mask_token_id}"
        )

    def _ensure_dflash_refs(self):
        if self._dflash_refs_initialized:
            return
        self.vlm.model.language_model.set_capture_layer_ids(self._dflash_target_layer_ids)
        self._dflash_embed_tokens = self.vlm.model.language_model.embed_tokens
        self._dflash_lm_head = self.vlm.lm_head
        self._dflash_language_model = self.vlm.model.language_model
        self._dflash_refs_initialized = True


    def _retrieve_streaming_related_inputs(self, input_ids):
        vision_start_end_ids_ranges = [[] for _ in range(self.num_views)]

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

        last_vision_end_id = all_vision_end_token_ids[-1]
        traj_and_text_ids_range = (last_vision_end_id.item() + 1, self.prefill_seq_length)

        return vision_start_end_ids_ranges, traj_and_text_ids_range

    def _update_past_key_values(self):
        for layer in self._past_key_values.layers:
            key_cache = layer.keys
            value_cache = layer.values

            for i in range(self.num_views):
                new_kv_start = self.vision_start_end_ids_ranges[i][0][0]
                new_kv_end = self.vision_start_end_ids_ranges[i][-2][1]
                old_kv_start = self.vision_start_end_ids_ranges[i][1][0]
                old_kv_end = self.vision_start_end_ids_ranges[i][-1][1]

                key_cache[:, :, new_kv_start:new_kv_end, :].copy_(
                    key_cache[:, :, old_kv_start:old_kv_end, :].clone()
                )
                value_cache[:, :, new_kv_start:new_kv_end, :].copy_(
                    value_cache[:, :, old_kv_start:old_kv_end, :].clone()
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

    def _get_streaming_attention_mask(
        self,
        cache_position: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        return create_streaming_attention_mask_sdpa(
            batch_size=1,
            cache_position=cache_position,
            kv_length=self.max_cache_len,
            vision_start_end_ids_ranges=self.vision_start_end_ids_ranges,
            traj_and_text_ids_range=self.traj_and_text_ids_range,
            valid_length=self.prefill_seq_length,
            device=device,
            dtype=dtype,
        )

    def _crop_static_cache(self, valid_length: int):
        for layer in self._past_key_values.layers:
            if layer.is_initialized:
                layer.keys[:, :, valid_length:, :].zero_()
                layer.values[:, :, valid_length:, :].zero_()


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

        if self._torch_compile is None:
            return self._encode_fn()

        if not hasattr(self, "_compiled_encode_fn"):
            self._encode_fn()  # Warmup
            self._compiled_encode_fn = torch.compile(
                self._encode_fn, mode=self._torch_compile, fullgraph=True
            )

        torch.compiler.cudagraph_mark_step_begin()
        return self._compiled_encode_fn()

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

        if self._torch_compile is None:
            return self._prefill_fn()

        if not hasattr(self, "_compiled_prefill_fn"):
            self._prefill_fn()  # Warmup
            self._compiled_prefill_fn = torch.compile(
                self._prefill_fn, mode=self._torch_compile, fullgraph=True
            )

        torch.compiler.cudagraph_mark_step_begin()
        return self._compiled_prefill_fn()
    
    def _dflash_prefill(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        cache_position: torch.Tensor,
        visual_pos_masks: torch.Tensor,
        deepstack_image_embeds: list[torch.Tensor],
        streaming_attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not hasattr(self, "_dflash_prefill_fn"):
            self._dp_inputs_embeds = torch.empty_like(inputs_embeds)
            self._dp_position_ids = torch.empty_like(position_ids)
            self._dp_cache_position = torch.empty_like(cache_position)
            self._dp_visual_pos_masks = torch.empty_like(visual_pos_masks)
            self._dp_deepstack_embeds = [torch.empty_like(e) for e in deepstack_image_embeds]

            if streaming_attention_mask is not None:
                self._dp_streaming_attention_mask = torch.empty_like(streaming_attention_mask)
            else:
                self._dp_streaming_attention_mask = None

            def dflash_prefill_fn():
                output = self.vlm.model.language_model(
                    inputs_embeds=self._dp_inputs_embeds,
                    position_ids=self._dp_position_ids,
                    past_key_values=self._past_key_values,
                    cache_position=self._dp_cache_position,
                    visual_pos_masks=self._dp_visual_pos_masks,
                    deepstack_visual_embeds=self._dp_deepstack_embeds,
                    streaming_attention_mask=self._dp_streaming_attention_mask,
                    use_cache=True,
                )
                logits = self.vlm.lm_head(output.last_hidden_state[:, -1])
                context = torch.cat(output.hidden_states, dim=-1)[:, -1:, :]
                return logits, context

            self._dflash_prefill_fn = dflash_prefill_fn

        self._dp_inputs_embeds.copy_(inputs_embeds)
        self._dp_position_ids.copy_(position_ids)
        self._dp_cache_position.copy_(cache_position)
        self._dp_visual_pos_masks.copy_(visual_pos_masks)
        for buf, emb in zip(self._dp_deepstack_embeds, deepstack_image_embeds):
            buf.copy_(emb)

        if streaming_attention_mask is not None and self._dp_streaming_attention_mask is not None:
            self._dp_streaming_attention_mask.copy_(streaming_attention_mask)

        if self._torch_compile is None:
            return self._dflash_prefill_fn()

        if not hasattr(self, "_compiled_dflash_prefill_fn"):
            self._dflash_prefill_fn()  # Warmup
            self._compiled_dflash_prefill_fn = torch.compile(
                self._dflash_prefill_fn, mode=self._torch_compile, fullgraph=True
            )

        torch.compiler.cudagraph_mark_step_begin()
        return self._compiled_dflash_prefill_fn()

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

        if not hasattr(self, compiled_attr):
            getattr(self, fn_attr)()  # Warmup
            setattr(self, compiled_attr, torch.compile(
                getattr(self, fn_attr), mode=self._torch_compile, fullgraph=True
            ))

        torch.compiler.cudagraph_mark_step_begin()
        return getattr(self, compiled_attr)()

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

        if not hasattr(self, compiled_attr):
            getattr(self, fn_attr)()  # Warmup
            setattr(self, compiled_attr, torch.compile(
                getattr(self, fn_attr), mode=self._torch_compile, fullgraph=True
            ))

        torch.compiler.cudagraph_mark_step_begin()
        return getattr(self, compiled_attr)()
    

    def _dflash_verify(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cache_position: torch.Tensor,
        mode: str = "streaming",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fn_attr = f"_dflash_verify_fn_{mode}"
        compiled_attr = f"_compiled_dflash_verify_fn_{mode}"
        input_ids_attr = f"_dflash_verify_input_ids_{mode}"
        pos_ids_attr = f"_dflash_verify_position_ids_{mode}"
        cache_pos_attr = f"_dflash_verify_cache_position_{mode}"

        if not hasattr(self, fn_attr):
            setattr(self, input_ids_attr, torch.empty_like(input_ids))
            setattr(self, pos_ids_attr, torch.empty_like(position_ids))
            setattr(self, cache_pos_attr, torch.empty_like(cache_position))
            verify_input_ids = getattr(self, input_ids_attr)
            verify_position_ids = getattr(self, pos_ids_attr)
            verify_cache_position = getattr(self, cache_pos_attr)

            def verify_fn():
                output = self._dflash_language_model(
                    input_ids=verify_input_ids,
                    position_ids=verify_position_ids,
                    past_key_values=self._past_key_values,
                    cache_position=verify_cache_position,
                    use_cache=True,
                )
                logits = self._dflash_lm_head(output.last_hidden_state)
                context = torch.cat(output.hidden_states, dim=-1)
                return logits, context

            setattr(self, fn_attr, verify_fn)

        getattr(self, input_ids_attr).copy_(input_ids)
        getattr(self, pos_ids_attr).copy_(position_ids)
        getattr(self, cache_pos_attr).copy_(cache_position)

        if self._torch_compile is None:
            return getattr(self, fn_attr)()

        if not hasattr(self, compiled_attr):
            getattr(self, fn_attr)()  # Warmup
            setattr(self, compiled_attr, torch.compile(
                getattr(self, fn_attr), mode=self._torch_compile, fullgraph=True
            ))

        torch.compiler.cudagraph_mark_step_begin()
        return getattr(self, compiled_attr)()

    def _dflash_draft(
        self,
        block_output_ids: torch.Tensor,
        target_context: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not hasattr(self, "_dflash_draft_fn"):
            self._dflash_draft_block_ids = torch.empty_like(block_output_ids)
            self._dflash_draft_context = torch.empty_like(target_context)
            self._dflash_draft_pos_ids = torch.empty_like(position_ids)

            draft_block_ids = self._dflash_draft_block_ids
            draft_context = self._dflash_draft_context
            draft_pos_ids = self._dflash_draft_pos_ids

            def draft_fn():
                noise = self._dflash_embed_tokens(draft_block_ids)
                hidden = self._draft_model(
                    target_hidden=draft_context,
                    noise_embedding=noise,
                    position_ids=draft_pos_ids,
                    past_key_values=None,
                    use_cache=False,
                    is_causal=False,
                )
                logits = self._dflash_lm_head(hidden[:, 1:, :])
                return hidden, logits

            self._dflash_draft_fn = draft_fn

        self._dflash_draft_block_ids.copy_(block_output_ids)
        self._dflash_draft_context.copy_(target_context)
        self._dflash_draft_pos_ids.copy_(position_ids)

        if self._torch_compile is None:
            return self._dflash_draft_fn()

        if not hasattr(self, "_compiled_dflash_draft_fn"):
            self._dflash_draft_fn()  # Warmup
            self._compiled_dflash_draft_fn = torch.compile(
                self._dflash_draft_fn, mode=self._torch_compile, fullgraph=True
            )

        torch.compiler.cudagraph_mark_step_begin()
        return self._compiled_dflash_draft_fn()

    def _dflash_traj_forward(
        self,
        traj_token_id: torch.Tensor,
        position_ids: torch.Tensor,
        cache_position: torch.Tensor,
        mode: str = "non_streaming",
    ) -> None:
        fn_attr = f"_traj_fwd_fn_{mode}"
        compiled_attr = f"_compiled_traj_fwd_{mode}"
        ids_attr = f"_traj_fwd_ids_{mode}"
        pos_attr = f"_traj_fwd_pos_{mode}"
        cache_pos_attr = f"_traj_fwd_cache_pos_{mode}"

        if not hasattr(self, fn_attr):
            setattr(self, ids_attr, torch.empty_like(traj_token_id))
            setattr(self, pos_attr, torch.empty_like(position_ids))
            setattr(self, cache_pos_attr, torch.empty_like(cache_position))

            fwd_ids = getattr(self, ids_attr)
            fwd_pos = getattr(self, pos_attr)
            fwd_cache_pos = getattr(self, cache_pos_attr)

            def traj_fwd_fn():
                self._dflash_language_model(
                    input_ids=fwd_ids,
                    position_ids=fwd_pos,
                    past_key_values=self._past_key_values,
                    cache_position=fwd_cache_pos,
                    use_cache=True,
                )

            setattr(self, fn_attr, traj_fwd_fn)

        getattr(self, ids_attr).copy_(traj_token_id)
        getattr(self, pos_attr).copy_(position_ids)
        getattr(self, cache_pos_attr).copy_(cache_position)

        if self._torch_compile is None:
            getattr(self, fn_attr)()
            return

        if not hasattr(self, compiled_attr):
            getattr(self, fn_attr)()  # Warmup
            setattr(self, compiled_attr, torch.compile(
                getattr(self, fn_attr), mode=self._torch_compile, fullgraph=True
            ))

        torch.compiler.cudagraph_mark_step_begin()
        getattr(self, compiled_attr)()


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


    def _dflash_extract_initial_hidden(
        self,
        first_token_logits: torch.Tensor,
        output_ids: torch.Tensor,
        num_input_tokens: int,
        rope_deltas: torch.Tensor | None,
        device: torch.device,
        temperature: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        first_token = sample_tokens(
            first_token_logits, temperature, self._dflash_logits_processor
        )
        output_ids[:, num_input_tokens : num_input_tokens + 1] = first_token

        last_token_id = output_ids[:, num_input_tokens : num_input_tokens + 1]
        last_pos = num_input_tokens
        if self._cached_position_ids is not None:
            position_ids_for_hidden = self._cached_position_ids
        else:
            if rope_deltas is not None:
                position_ids_for_hidden = (
                    torch.tensor([[last_pos]], device=device)
                    + rope_deltas.to(dtype=torch.long, device=device)
                ).unsqueeze(0).expand(3, -1, -1)
            else:
                position_ids_for_hidden = torch.tensor([[last_pos]], device=device).unsqueeze(0).expand(3, -1, -1)
        last_cache_position = torch.tensor([last_pos], device=device)

        lm_output = self._dflash_language_model(
            input_ids=last_token_id,
            position_ids=position_ids_for_hidden,
            past_key_values=self._past_key_values,
            cache_position=last_cache_position,
            use_cache=True,
        )
        full_hidden = torch.cat(lm_output.hidden_states, dim=-1)
        target_hidden = full_hidden[:, -1:, :]  # (1, 1, context_dim)

        self._crop_static_cache(num_input_tokens)

        return output_ids, target_hidden

    def _dflash_decode_loop(
        self,
        output_ids: torch.Tensor,
        num_input_tokens: int,
        cur_seq_len: int,
        target_hidden: torch.Tensor,
        rope_deltas: torch.Tensor | None,
        max_new_tokens: int,
        temperature: float = 0.0,
        stop_token_ids: list[int] | None = None,
        full_position_ids: torch.Tensor | None = None,
        mode: str = "streaming",
    ):
        device = output_ids.device
        bsz = output_ids.shape[0]
        block_size = self._dflash_block_size
        max_length = num_input_tokens + max_new_tokens
        stats = GenerationStats(block_size=block_size)

        reset_position_ids = torch.arange(
            0, 1 + block_size, device=device
        ).unsqueeze(0).expand(bsz, -1)
        base_block_positions = torch.arange(0, block_size, device=device, dtype=torch.long)
        if rope_deltas is not None:
            rope_deltas_long = rope_deltas.to(dtype=torch.long, device=device)

        start = num_input_tokens  # First known token is at output_ids[:, num_input_tokens]
        current_seq_len = cur_seq_len

        while start < max_length:
            block_output_ids = output_ids[:, start : start + block_size].clone()

            block_positions = base_block_positions + start
            if rope_deltas is not None:
                block_position_ids = (
                    block_positions.view(1, 1, -1).expand(3, bsz, -1)
                    + rope_deltas_long.unsqueeze(-1)
                )
            else:
                block_position_ids = block_positions.unsqueeze(0).expand(3, bsz, -1)

            current_context = target_hidden[:, -1:, :]
            _draft_hidden, draft_logits = self._dflash_draft(
                block_output_ids, current_context, reset_position_ids,
            )

            block_output_ids[:, 1:] = sample_tokens(
                draft_logits, temperature, self._dflash_logits_processor
            )

            verify_cache_position = torch.arange(
                current_seq_len, current_seq_len + block_size, device=device
            )
            verify_position_ids = full_position_ids if full_position_ids is not None else block_position_ids
            verify_logits, verify_context = self._dflash_verify(
                block_output_ids,
                verify_position_ids,
                verify_cache_position,
                mode=mode,
            )

            posterior = sample_tokens(
                verify_logits, temperature, self._dflash_logits_processor
            )

            matches = block_output_ids[:, 1:] == posterior[:, :-1]
            acceptance_length = matches.cumprod(dim=1).sum(dim=1)[0].item()

            output_ids[:, start : start + acceptance_length + 1] = block_output_ids[
                :, : acceptance_length + 1
            ]
            output_ids[:, start + acceptance_length + 1] = posterior[:, acceptance_length]

            hit_stop = False
            stop_position = None
            tokens_to_advance = acceptance_length + 1
            period_token_id = 13  # "." token triggers stop heuristic

            if stop_token_ids is not None:
                accepted_tokens = output_ids[0, start : start + acceptance_length + 2]
                stop_token = stop_token_ids[0]

                is_stop = (accepted_tokens == stop_token)
                if is_stop.any():
                    stop_position = is_stop.nonzero(as_tuple=True)[0][0].item()
                    hit_stop = True
                    tokens_to_advance = stop_position
                    if stop_position < acceptance_length + 1:
                        output_ids[:, start + stop_position + 1 :] = self._dflash_mask_token_id
                elif posterior[0, acceptance_length].item() == period_token_id:
                    hit_stop = True
                    stop_position = acceptance_length + 1

            start += tokens_to_advance

            if hit_stop and stop_position is not None:
                stats.acceptance_lengths.append(stop_position)
                draft_matched = min(stop_position - 1, block_size - 1)
                stats.draft_matches.append(draft_matched)
                stats.tokens_verified.append(draft_matched)
                stats.hit_stop.append(True)
            else:
                stats.acceptance_lengths.append(acceptance_length + 1)
                stats.draft_matches.append(acceptance_length)
                stats.tokens_verified.append(block_size - 1)
                stats.hit_stop.append(False)
            stats.drafting_iterations += 1
            stats.total_iterations += 1

            if hit_stop:
                current_seq_len += min(stop_position + 1, block_size)
                self._crop_static_cache(current_seq_len)
                break

            current_seq_len += acceptance_length + 1
            if acceptance_length < block_size - 1:
                self._crop_static_cache(current_seq_len)

            target_hidden = verify_context[:, acceptance_length : acceptance_length + 1, :]

        output_ids = output_ids[:, :max_length]
        mask = output_ids[0] != self._dflash_mask_token_id
        output_ids = output_ids[:, mask]

        if stop_token_ids is not None:
            stop_token_ids_tensor = torch.tensor(stop_token_ids, device=device)
            generated_tokens = output_ids[0, num_input_tokens:]
            stop_indices = torch.isin(generated_tokens, stop_token_ids_tensor).nonzero(as_tuple=True)[0]
            if stop_indices.numel() > 0:
                output_ids = output_ids[:, : num_input_tokens + stop_indices[0] + 1]

        stats.total_tokens = output_ids.shape[1] - num_input_tokens
        return output_ids, start, stats, current_seq_len
    

    def _dflash_extract_initial_hidden(
        self,
        first_token_logits: torch.Tensor,
        output_ids: torch.Tensor,
        num_input_tokens: int,
        rope_deltas: torch.Tensor | None,
        device: torch.device,
        temperature: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        first_token = sample_tokens(
            first_token_logits, temperature, self._dflash_logits_processor
        )
        output_ids[:, num_input_tokens : num_input_tokens + 1] = first_token

        last_token_id = output_ids[:, num_input_tokens : num_input_tokens + 1]
        last_pos = num_input_tokens
        if self._cached_position_ids is not None:
            position_ids_for_hidden = self._cached_position_ids
        else:
            if rope_deltas is not None:
                position_ids_for_hidden = (
                    torch.tensor([[last_pos]], device=device)
                    + rope_deltas.to(dtype=torch.long, device=device)
                ).unsqueeze(0).expand(3, -1, -1)
            else:
                position_ids_for_hidden = torch.tensor([[last_pos]], device=device).unsqueeze(0).expand(3, -1, -1)
        last_cache_position = torch.tensor([last_pos], device=device)

        lm_output = self._dflash_language_model(
            input_ids=last_token_id,
            position_ids=position_ids_for_hidden,
            past_key_values=self._past_key_values,
            cache_position=last_cache_position,
            use_cache=True,
        )
        full_hidden = torch.cat(lm_output.hidden_states, dim=-1)
        target_hidden = full_hidden[:, -1:, :]  # (1, 1, context_dim)

        self._crop_static_cache(num_input_tokens)

        return output_ids, target_hidden

    def _dflash_decode_loop(
        self,
        output_ids: torch.Tensor,
        num_input_tokens: int,
        cur_seq_len: int,
        target_hidden: torch.Tensor,
        rope_deltas: torch.Tensor | None,
        max_new_tokens: int,
        temperature: float = 0.0,
        stop_token_ids: list[int] | None = None,
        full_position_ids: torch.Tensor | None = None,
        mode: str = "streaming",
    ) -> tuple[torch.Tensor, int, GenerationStats, int]:
        device = output_ids.device
        bsz = output_ids.shape[0]
        block_size = self._dflash_block_size
        max_length = num_input_tokens + max_new_tokens
        stats = GenerationStats(block_size=block_size)

        reset_position_ids = torch.arange(
            0, 1 + block_size, device=device
        ).unsqueeze(0).expand(bsz, -1)
        base_block_positions = torch.arange(0, block_size, device=device, dtype=torch.long)
        if rope_deltas is not None:
            rope_deltas_long = rope_deltas.to(dtype=torch.long, device=device)

        start = num_input_tokens  # First known token is at output_ids[:, num_input_tokens]
        current_seq_len = cur_seq_len

        while start < max_length:
            block_output_ids = output_ids[:, start : start + block_size].clone()

            block_positions = base_block_positions + start
            if rope_deltas is not None:
                block_position_ids = (
                    block_positions.view(1, 1, -1).expand(3, bsz, -1)
                    + rope_deltas_long.unsqueeze(-1)
                )
            else:
                block_position_ids = block_positions.unsqueeze(0).expand(3, bsz, -1)

            current_context = target_hidden[:, -1:, :]
            _draft_hidden, draft_logits = self._dflash_draft(
                block_output_ids, current_context, reset_position_ids,
            )

            block_output_ids[:, 1:] = sample_tokens(
                draft_logits, temperature, self._dflash_logits_processor
            )

            verify_cache_position = torch.arange(
                current_seq_len, current_seq_len + block_size, device=device
            )
            verify_position_ids = full_position_ids if full_position_ids is not None else block_position_ids
            verify_logits, verify_context = self._dflash_verify(
                block_output_ids,
                verify_position_ids,
                verify_cache_position,
                mode=mode,
            )

            posterior = sample_tokens(
                verify_logits, temperature, self._dflash_logits_processor
            )

            matches = block_output_ids[:, 1:] == posterior[:, :-1]
            acceptance_length = matches.cumprod(dim=1).sum(dim=1)[0].item()

            output_ids[:, start : start + acceptance_length + 1] = block_output_ids[
                :, : acceptance_length + 1
            ]
            output_ids[:, start + acceptance_length + 1] = posterior[:, acceptance_length]

            hit_stop = False
            stop_position = None
            tokens_to_advance = acceptance_length + 1
            period_token_id = 13  # "." token triggers stop heuristic

            if stop_token_ids is not None:
                accepted_tokens = output_ids[0, start : start + acceptance_length + 2]
                stop_token = stop_token_ids[0]

                is_stop = (accepted_tokens == stop_token)
                if is_stop.any():
                    stop_position = is_stop.nonzero(as_tuple=True)[0][0].item()
                    hit_stop = True
                    tokens_to_advance = stop_position
                    if stop_position < acceptance_length + 1:
                        output_ids[:, start + stop_position + 1 :] = self._dflash_mask_token_id
                elif posterior[0, acceptance_length].item() == period_token_id:
                    hit_stop = True
                    stop_position = acceptance_length + 1

            start += tokens_to_advance

            if hit_stop and stop_position is not None:
                stats.acceptance_lengths.append(stop_position)
                draft_matched = min(stop_position - 1, block_size - 1)
                stats.draft_matches.append(draft_matched)
                stats.tokens_verified.append(draft_matched)
                stats.hit_stop.append(True)
            else:
                stats.acceptance_lengths.append(acceptance_length + 1)
                stats.draft_matches.append(acceptance_length)
                stats.tokens_verified.append(block_size - 1)
                stats.hit_stop.append(False)
            stats.drafting_iterations += 1
            stats.total_iterations += 1

            if hit_stop:
                current_seq_len += min(stop_position + 1, block_size)
                self._crop_static_cache(current_seq_len)
                break

            current_seq_len += acceptance_length + 1
            if acceptance_length < block_size - 1:
                self._crop_static_cache(current_seq_len)

            target_hidden = verify_context[:, acceptance_length : acceptance_length + 1, :]

        output_ids = output_ids[:, :max_length]
        mask = output_ids[0] != self._dflash_mask_token_id
        output_ids = output_ids[:, mask]

        if stop_token_ids is not None:
            stop_token_ids_tensor = torch.tensor(stop_token_ids, device=device)
            generated_tokens = output_ids[0, num_input_tokens:]
            stop_indices = torch.isin(generated_tokens, stop_token_ids_tensor).nonzero(as_tuple=True)[0]
            if stop_indices.numel() > 0:
                output_ids = output_ids[:, : num_input_tokens + stop_indices[0] + 1]

        stats.total_tokens = output_ids.shape[1] - num_input_tokens
        return output_ids, start, stats, current_seq_len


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
        
        vision_start_end_ids_ranges, traj_and_text_ids_range = self._retrieve_streaming_related_inputs(input_ids[:1])
        cache_position = self._create_cache_position().to(device)

        self._cached_position_ids = position_ids
        self._cached_rope_deltas = rope_deltas
        self._cached_attention_mask = attention_mask
        self.vision_start_end_ids_ranges = vision_start_end_ids_ranges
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
    
    @torch.inference_mode()
    def _streaming_rollout(
        self,
        data: dict[str, Any],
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
        sparsity_ratio: float = 0.5,
        **kwargs: Any,
    ):
        self._torch_compile = torch_compile
        if torch_compile and not hasattr(self, "_patched_for_compile"):
            patch_for_torch_compile(self, mode="streaming", fuse_qkv=fuse_qkv, fuse_gate_up=fuse_gate_up)
            self._patched_for_compile = True

        tokenized = data["tokenized_data"]
        input_ids = tokenized["input_ids"]
        attention_mask = tokenized["attention_mask"]
        pixel_values = tokenized["pixel_values"]
        image_grid_thw = tokenized["image_grid_thw"]
        ego_history_xyz = data["ego_history_xyz"]
        ego_history_rot = data["ego_history_rot"]

        batch_size, num_traj_groups, _, _ = ego_history_xyz.shape
        num_samples = num_traj_samples * num_traj_sets
        assert num_traj_groups == 1, "Only one trajectory group is supported."
        device = input_ids.device

        input_ids = self.fuse_traj_tokens(
            input_ids, {"ego_history_xyz": ego_history_xyz, "ego_history_rot": ego_history_rot}
        )

        logits_processor = self._build_logits_processor(temperature, top_k, top_p)

        if self.is_first_prefill:
            self.prefill_seq_length = input_ids.shape[1]
            self.max_cache_len = self.prefill_seq_length + max_new_tokens + self.num_action_tokens

        if self._past_key_values is None:
            self._past_key_values = StaticCache(
                config=self.vlm.config,
                max_cache_len=self.max_cache_len,
                max_batch_size=num_samples * batch_size,
                offloading=False,
            )

        if self.is_first_prefill:
            logger.info("Streaming: First prefill - caching KV, position_ids, and attention_mask.")
            self._first_prefill(input_ids, attention_mask, pixel_values, image_grid_thw, device)
            self._update_past_key_values()
            self.is_first_prefill = False
            if kwargs.get("return_extra", False):
                return None, None, None
            return None, None

        vision_start_token_id = self.tokenizer.encode("<|vision_start|>")[0]
        first_vision_start = torch.where(input_ids == vision_start_token_id)[1][0].item()
        input_ids = input_ids[:, first_vision_start:]

        cache_position = self._create_cache_position().to(device)
        seq_len = input_ids.shape[1]

        inputs_embeds = self.vlm.model.get_input_embeddings()(input_ids)

        image_embeds, deepstack_image_embeds = self._encode(pixel_values, image_grid_thw)

        cache_position = self._create_cache_position().to(device)
        seq_len = input_ids.shape[1]

        inputs_embeds = self.vlm.model.get_input_embeddings()(input_ids)
        image_mask = (input_ids == self.vlm.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if self._cached_streaming_attention_mask is None:
            streaming_attention_mask = self._get_streaming_attention_mask(
                cache_position=cache_position,
                device=device,
            )
            self._cached_streaming_attention_mask = streaming_attention_mask

        logits = self._prefill(
            inputs_embeds=inputs_embeds,
            position_ids=self._cached_position_ids,
            cache_position=cache_position,
            visual_pos_masks=image_mask[..., 0],
            deepstack_image_embeds=deepstack_image_embeds,
            streaming_attention_mask=self._cached_streaming_attention_mask,
        )

        output_ids = input_ids.clone()
        if num_samples > 1:
            self._past_key_values.expand_batch()
            logits = logits.expand(num_samples, -1).contiguous()
            output_ids = output_ids.expand(num_samples, -1).contiguous()
        unfinished = torch.ones(batch_size * num_samples, dtype=torch.bool, device=device)
        cur_pos = cache_position[-1].item() + 1

        for _ in range(max_new_tokens):
            logits = logits_processor(output_ids, logits)
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)

            next_token = torch.where(unfinished, next_token, self.tokenizer.pad_token_id)
            output_ids = torch.cat([output_ids, next_token.unsqueeze(-1)], dim=-1)

            unfinished = unfinished & (next_token != self.traj_start_token_id)
            if not unfinished.any():
                break

            logits = self._decode(
                input_ids=next_token.unsqueeze(-1),
                position_ids=self._cached_position_ids,
                cache_position=torch.tensor([cur_pos], device=device),
                mode="streaming",
            )
            cur_pos += 1

        output_ids = replace_padding_after_eos(
            token_ids=output_ids,
            eos_token_id=self.traj_start_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        traj_start_pos = self._find_traj_start_positions(output_ids)

        num_samples = num_traj_samples * num_traj_sets
        streaming_input_len = seq_len

        action_start_pos = self.prefill_seq_length + (traj_start_pos - streaming_input_len) + 1

        indices = torch.arange(self._past_key_values.max_cache_len, device=device).expand(num_samples, -1)
        is_prompt = indices < action_start_pos[:, None]
        is_action = (indices >= cur_pos) & (indices < cur_pos + self.num_action_tokens)
        attention_mask = torch.where(
            (is_prompt | is_action)[:, None, None, :], 0.0, torch.finfo(torch.float32).min
        )

        cache_position = torch.arange(
            cur_pos, cur_pos + self.num_action_tokens, device=device
        )

        sampled_action = self._action(
            num_action_tokens=self.num_action_tokens,
            total_samples=batch_size * num_samples,
            device=device,
            position_ids=self._cached_position_ids,
            cache_position=cache_position,
            attention_mask=attention_mask,
            mode="streaming",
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

        self._update_past_key_values()

        if kwargs.get("return_extra", False):
            extra = extract_text_tokens(self.tokenizer, output_ids)
            for key in extra:
                extra[key] = np.array(extra[key]).reshape(
                    [batch_size, num_traj_sets, num_traj_samples]
                )
            return pred_xyz, pred_rot, extra
        return pred_xyz, pred_rot
    
    @torch.inference_mode()
    def _non_streaming_rollout(
        self,
        data: dict[str, Any],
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
        sparsity_ratio: float = 0.5,
        **kwargs: Any,
    ):
        self._torch_compile = torch_compile
        if torch_compile and not hasattr(self, "_patched_for_compile"):
            patch_for_torch_compile(self, mode="non-streaming", fuse_qkv=fuse_qkv, fuse_gate_up=fuse_gate_up)
            self._patched_for_compile = True

        tokenized = data["tokenized_data"]
        input_ids = tokenized["input_ids"]
        attention_mask = tokenized["attention_mask"]
        pixel_values = tokenized["pixel_values"]
        image_grid_thw = tokenized["image_grid_thw"]
        ego_history_xyz = data["ego_history_xyz"]
        ego_history_rot = data["ego_history_rot"]

        batch_size, num_traj_groups, _, _ = ego_history_xyz.shape
        num_samples = num_traj_samples * num_traj_sets
        assert num_traj_groups == 1, "Only one trajectory group is supported."
        device = input_ids.device

        input_ids = self.fuse_traj_tokens(
            input_ids, {"ego_history_xyz": ego_history_xyz, "ego_history_rot": ego_history_rot}
        )

        logits_processor = self._build_logits_processor(temperature, top_k, top_p)
        seq_len = input_ids.shape[1]

        self.max_cache_len = seq_len + max_new_tokens + self.num_action_tokens
        if self._past_key_values is None:
            self._past_key_values = StaticCache(
                config=self.vlm.config,
                max_cache_len=self.max_cache_len,
                max_batch_size=num_samples * batch_size,
                offloading=False,
            )
        self._past_key_values.reset()

        position_ids, rope_deltas = self.vlm.model.get_rope_index(input_ids, image_grid_thw)

        inputs_embeds = self.vlm.model.get_input_embeddings()(input_ids)

        image_embeds, deepstack_image_embeds = self._encode(pixel_values, image_grid_thw)
        image_mask = (input_ids == self.vlm.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        cache_position = torch.arange(seq_len, device=device)
        logits = self._prefill(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            cache_position=cache_position,
            visual_pos_masks=image_mask[..., 0],
            deepstack_image_embeds=deepstack_image_embeds
        )

        output_ids = input_ids.clone()
        if num_samples > 1:
            self._past_key_values.expand_batch()
            logits = logits.expand(num_samples, -1).contiguous()
            output_ids = output_ids.expand(num_samples, -1).contiguous()
        unfinished = torch.ones(batch_size * num_samples, dtype=torch.bool, device=device)
        cur_pos = cache_position[-1].item() + 1

        for _ in range(max_new_tokens):
            logits = logits_processor(output_ids, logits)
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)

            next_token = torch.where(unfinished, next_token, self.tokenizer.pad_token_id)
            output_ids = torch.cat([output_ids, next_token.unsqueeze(-1)], dim=-1)

            unfinished = unfinished & (next_token != self.traj_start_token_id)
            if not unfinished.any():
                break

            logits = self._decode(
                input_ids=next_token.unsqueeze(-1),
                position_ids=self._cached_position_ids,
                cache_position=torch.tensor([cur_pos], device=device),
                mode="streaming",
            )
            cur_pos += 1

        output_ids = replace_padding_after_eos(
            token_ids=output_ids,
            eos_token_id=self.traj_start_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        traj_start_pos = self._find_traj_start_positions(output_ids)
        action_start_pos = traj_start_pos + 1

        num_samples = num_traj_samples * num_traj_sets

        position_ids = torch.arange(self.num_action_tokens, device=device)
        position_ids = einops.repeat(position_ids, "t -> 3 b t", b=batch_size * num_samples).clone()
        position_ids += (rope_deltas + action_start_pos[None, :, None]).to(device)

        indices = torch.arange(self._past_key_values.max_cache_len, device=device).expand(num_samples, -1)
        is_prompt = indices < action_start_pos[:, None]
        is_action = (indices >= cur_pos) & (indices < cur_pos + self.num_action_tokens)
        attention_mask = torch.where(
            (is_prompt | is_action)[:, None, None, :], 0.0, torch.finfo(torch.float32).min
        )

        cache_position = torch.arange(
            cur_pos, cur_pos + self.num_action_tokens, device=device
        )

        sampled_action = self._action(
            num_action_tokens=self.num_action_tokens,
            total_samples=batch_size * num_samples,
            device=device,
            position_ids=position_ids,
            cache_position=cache_position,
            attention_mask=attention_mask,
            mode="non-streaming",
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

        if kwargs.get("return_extra", False):
            extra = extract_text_tokens(self.tokenizer, output_ids)
            for key in extra:
                extra[key] = np.array(extra[key]).reshape(
                    [batch_size, num_traj_sets, num_traj_samples]
                )
            return pred_xyz, pred_rot, extra
        return pred_xyz, pred_rot

    @torch.inference_mode()
    def _dflash_streaming_rollout(
        self,
        data: dict[str, Any],
        torch_compile: str,
        top_p: float,
        top_k: int | None,
        temperature: float,
        max_new_tokens: int,
        num_traj_samples: int,
        num_traj_sets: int,
        diffusion_kwargs: dict[str, Any] | None,
        fuse_qkv: bool = False,
        fuse_gate_up: bool = False,
        **kwargs: Any,
    ):
        self._ensure_dflash_refs()

        tokenized = data["tokenized_data"]
        input_ids = tokenized["input_ids"]
        attention_mask = tokenized["attention_mask"]
        pixel_values = tokenized["pixel_values"]
        image_grid_thw = tokenized["image_grid_thw"]
        ego_history_xyz = data["ego_history_xyz"]
        ego_history_rot = data["ego_history_rot"]

        batch_size, num_traj_groups, _, _ = ego_history_xyz.shape
        num_samples = num_traj_samples * num_traj_sets
        assert num_traj_groups == 1, "Only one trajectory group is supported."
        device = input_ids.device

        input_ids = self.fuse_traj_tokens(
            input_ids, {"ego_history_xyz": ego_history_xyz, "ego_history_rot": ego_history_rot}
        )

        block_size = self._dflash_block_size

        if self.is_first_prefill:
            self.prefill_seq_length = input_ids.shape[1]
            logger.info(f"DFlash Streaming: prefill_seq_length set to {self.prefill_seq_length}")

        self.max_cache_len = self.prefill_seq_length + max_new_tokens + block_size + self.num_action_tokens
        if self._past_key_values is None:
            self._past_key_values = StaticCache(
                config=self.vlm.config,
                max_cache_len=self.max_cache_len,
                max_batch_size=num_samples * batch_size,
                offloading=False,
            )

        if self.is_first_prefill:
            logger.info("Streaming: First prefill - caching KV, position_ids, and attention_mask.")
            self._first_prefill(input_ids, attention_mask, pixel_values, image_grid_thw, device)
            self._update_past_key_values()
            self.is_first_prefill = False
            if kwargs.get("return_extra", False):
                return None, None, None
            return None, None

        vision_start_token_id = self.tokenizer.encode("<|vision_start|>")[0]
        first_vision_start = torch.where(input_ids == vision_start_token_id)[1][0].item()
        input_ids = input_ids[:, first_vision_start:]

        cache_position = self._create_cache_position().to(device)
        seq_len = input_ids.shape[1]

        inputs_embeds = self.vlm.model.get_input_embeddings()(input_ids)

        image_embeds, deepstack_image_embeds = self._encode(pixel_values, image_grid_thw)
        image_mask = (input_ids == self.vlm.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        cache_position = self._create_cache_position().to(device)

        if self._cached_streaming_attention_mask is None:
            streaming_attention_mask = self._get_streaming_attention_mask(
                cache_position=cache_position,
                device=device,
            )
            self._cached_streaming_attention_mask = streaming_attention_mask

        logits, target_hidden = self._dflash_prefill(
            inputs_embeds=inputs_embeds,
            position_ids=self._cached_position_ids,
            cache_position=cache_position,
            visual_pos_masks=image_mask[..., 0],
            deepstack_image_embeds=deepstack_image_embeds,
            streaming_attention_mask=self._cached_streaming_attention_mask,
        )

        num_input_tokens = self.prefill_seq_length

        max_length = num_input_tokens + max_new_tokens
        dflash_output_ids = torch.full(
            (batch_size, max_length + block_size),
            self._dflash_mask_token_id,
            dtype=torch.long,
            device=device,
        )
        dflash_output_ids[:, :num_input_tokens] = self.tokenizer.pad_token_id

        first_token_logits = logits.unsqueeze(1)  # (1, 1, vocab)
        first_token = sample_tokens(first_token_logits, 0.0, self._dflash_logits_processor)
        dflash_output_ids[:, num_input_tokens : num_input_tokens + 1] = first_token

        cot_end_token_id = self.tokenizer.convert_tokens_to_ids(to_special_token("cot_end"))
        dflash_output_ids, dflash_end_pos, dflash_stats, cur_seq_len = self._dflash_decode_loop(
            output_ids=dflash_output_ids,
            num_input_tokens=num_input_tokens,
            cur_seq_len=num_input_tokens,
            target_hidden=target_hidden,
            rope_deltas=self._cached_rope_deltas,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            stop_token_ids=[cot_end_token_id],
            full_position_ids=self._cached_position_ids,
            mode="streaming",
        )

        traj_token = torch.tensor([[self.traj_start_token_id]], device=device)
        traj_cache_position = torch.tensor([cur_seq_len], device=device, dtype=torch.long)
        self._dflash_traj_forward(
            traj_token, self._cached_position_ids, traj_cache_position, mode="streaming",
        )

        generated_tokens = dflash_output_ids[:, num_input_tokens:]
        output_ids = torch.cat([input_ids, generated_tokens, traj_token], dim=-1)

        output_ids = replace_padding_after_eos(
            token_ids=output_ids,
            eos_token_id=self.traj_start_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        traj_start_pos = self._find_traj_start_positions(output_ids)

        num_samples = num_traj_samples * num_traj_sets
        if num_samples > 1:
            self._past_key_values.expand_batch()
        streaming_input_len = seq_len

        action_start_pos = self.prefill_seq_length + (traj_start_pos - streaming_input_len) + 1
        cur_pos = action_start_pos[0].item()

        indices = torch.arange(self._past_key_values.max_cache_len, device=device).expand(num_samples, -1)
        is_prompt = indices < action_start_pos[:, None]
        is_action = (indices >= cur_pos) & (indices < cur_pos + self.num_action_tokens)
        attention_mask = torch.where(
            (is_prompt | is_action)[:, None, None, :], 0.0, torch.finfo(torch.float32).min
        )

        cache_position = torch.arange(
            cur_pos, cur_pos + self.num_action_tokens, device=device
        )

        sampled_action = self._action(
            num_action_tokens=self.num_action_tokens,
            total_samples=batch_size * num_samples,
            device=device,
            position_ids=self._cached_position_ids,
            cache_position=cache_position,
            attention_mask=attention_mask,
            mode="streaming",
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

        self._update_past_key_values()

        if kwargs.get("return_extra", False):
            extra = extract_text_tokens(self.tokenizer, output_ids)
            for key in extra:
                extra[key] = np.array(extra[key]).reshape(
                    [batch_size, num_traj_sets, num_traj_samples]
                )
            return pred_xyz, pred_rot, extra
        return pred_xyz, pred_rot

    @torch.inference_mode()
    def _dflash_non_streaming_rollout(
        self,
        data: dict[str, Any],
        torch_compile: str,
        top_p: float,
        top_k: int | None,
        temperature: float,
        max_new_tokens: int,
        num_traj_samples: int,
        num_traj_sets: int,
        diffusion_kwargs: dict[str, Any] | None,
        fuse_qkv: bool = False,
        fuse_gate_up: bool = False,
        **kwargs: Any,
    ):

        tokenized = data["tokenized_data"]
        input_ids = tokenized["input_ids"]
        pixel_values = tokenized["pixel_values"]
        image_grid_thw = tokenized["image_grid_thw"]
        ego_history_xyz = data["ego_history_xyz"]
        ego_history_rot = data["ego_history_rot"]

        batch_size, num_traj_groups, _, _ = ego_history_xyz.shape
        num_samples = num_traj_samples * num_traj_sets
        assert num_traj_groups == 1, "Only one trajectory group is supported."
        device = input_ids.device

        input_ids = self.fuse_traj_tokens(
            input_ids, {"ego_history_xyz": ego_history_xyz, "ego_history_rot": ego_history_rot}
        )

        block_size = self._dflash_block_size
        seq_len = input_ids.shape[1]

        cache_len = seq_len + max_new_tokens + block_size + self.num_action_tokens
        if not hasattr(self, "_past_key_values"):
            self._past_key_values = StaticCache(
                config=self.vlm.config,
                max_cache_len=cache_len,
                max_batch_size=num_samples * batch_size,
            )
        self._past_key_values.reset()

        inputs_embeds = self.vlm.model.get_input_embeddings()(input_ids)
        position_ids, rope_deltas = self.vlm.model.get_rope_index(
            input_ids, image_grid_thw, None, None,
        )

        image_embeds, deepstack_image_embeds = self._encode(pixel_values, image_grid_thw)
        image_mask = (
            (input_ids == self.vlm.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
        )
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        cache_position = torch.arange(seq_len, device=device)
        logits, target_hidden = self._dflash_prefill(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            cache_position=cache_position,
            visual_pos_masks=image_mask[..., 0],
            deepstack_image_embeds=deepstack_image_embeds,
            streaming_attention_mask=None,
        )

        max_length = seq_len + max_new_tokens
        dflash_output_ids = torch.full(
            (batch_size, max_length + block_size),
            self._dflash_mask_token_id,
            dtype=torch.long,
            device=device,
        )
        dflash_output_ids[:, :seq_len] = input_ids

        first_token_logits = logits.unsqueeze(1)
        first_token = sample_tokens(first_token_logits, 0.0, self._dflash_logits_processor)
        dflash_output_ids[:, seq_len : seq_len + 1] = first_token

        cot_end_token_id = self.tokenizer.convert_tokens_to_ids(to_special_token("cot_end"))
        dflash_output_ids, dflash_end_pos, dflash_stats, cur_seq_len = self._dflash_decode_loop(
            output_ids=dflash_output_ids,
            num_input_tokens=seq_len,
            cur_seq_len=seq_len,
            target_hidden=target_hidden,
            rope_deltas=rope_deltas,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            stop_token_ids=[cot_end_token_id],
            full_position_ids=None,
            mode="non_streaming",
        )

        traj_token = torch.tensor([[self.traj_start_token_id]], device=device)
        traj_position_ids = (
            torch.tensor([[[cur_seq_len]]], device=device, dtype=torch.long).expand(3, 1, 1)
            + rope_deltas.unsqueeze(-1)
        )
        traj_cache_position = torch.tensor([cur_seq_len], device=device, dtype=torch.long)
        self._dflash_traj_forward(
            traj_token, traj_position_ids, traj_cache_position, mode="non_streaming",
        )

        output_ids = torch.cat([dflash_output_ids, traj_token], dim=1)

        output_ids = replace_padding_after_eos(
            token_ids=output_ids,
            eos_token_id=self.traj_start_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        traj_start_pos = self._find_traj_start_positions(output_ids)

        num_samples = num_traj_samples * num_traj_sets
        if num_samples > 1:
            self._past_key_values.expand_batch()
        action_start_pos = traj_start_pos + 1

        action_start_pos = traj_start_pos + 1
        cur_pos = action_start_pos[0].item()

        position_ids = torch.arange(self.num_action_tokens, device=device)
        position_ids = einops.repeat(position_ids, "t -> 3 b t", b=batch_size * num_samples).clone()
        position_ids += (rope_deltas + action_start_pos[None, :, None]).to(device)

        indices = torch.arange(self._past_key_values.max_cache_len, device=device).expand(num_samples, -1)
        is_prompt = indices < action_start_pos[:, None]
        is_action = (indices >= cur_pos) & (indices < cur_pos + self.num_action_tokens)
        attention_mask = torch.where(
            (is_prompt | is_action)[:, None, None, :], 0.0, torch.finfo(torch.float32).min
        )

        cache_position = torch.arange(
            cur_pos, cur_pos + self.num_action_tokens, device=device
        )

        sampled_action = self._action(
            num_action_tokens=self.num_action_tokens,
            total_samples=batch_size * num_samples,
            device=device,
            position_ids=position_ids,
            cache_position=cache_position,
            attention_mask=attention_mask,
            mode="non_streaming",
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


        if kwargs.get("return_extra", False):
            extra = extract_text_tokens(self.tokenizer, output_ids)
            for key in extra:
                extra[key] = np.array(extra[key]).reshape(
                    [batch_size, num_traj_sets, num_traj_samples]
                )
            return pred_xyz, pred_rot, extra
        return pred_xyz, pred_rot


    def sample_trajectories_from_flashdrive(
        self,
        data: dict[str, Any],
        torch_compile: str = "max-autotune",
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
        **kwargs: Any,
    ):
        if streaming:
            if not dflash:
                return self._streaming_rollout(
                    data=data,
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
            else:
                return self._dflash_streaming_rollout(
                    data=data,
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
        else:
            if not dflash:
                return self._non_streaming_rollout(
                    data=data,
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
            else:
                return self._dflash_non_streaming_rollout(
                    data=data,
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


AutoConfig.register("alpamayo_r1", AlpamayoR1Config)
AutoModel.register(AlpamayoR1Config, FlashDriveAlpamayoR1)