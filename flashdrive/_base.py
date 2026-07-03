"""Shared FlashDrive scaffold.

`FlashDriveBaseMixin` holds the feature-agnostic machinery for the FlashDrive
rollout: state init, torch.compile-wrapped primitives (`_encode` / `_action`),
the StaticCache setup, the shared action-sampling tail, and the public
`sample_trajectories_streaming` driver. The rollout is always fully optimized;
the feature-specific behaviour it calls into lives in the sibling feature
mixins (streaming, dflash, quantization, expert fusion), all composed onto the
model together with this class by :func:`flashdrive.load_flashdrive_model`.
"""

import logging
from typing import Any

import einops
import numpy as np
import torch
from alpamayo1_5.models.token_utils import (
    extract_text_tokens,
    replace_padding_after_eos,
    to_special_token,
)

from flashdrive._patches import StaticCache, patch_for_torch_compile
from flashdrive.diffusion import DiffusionCacheMixin

logger = logging.getLogger(__name__)


class FlashDriveBaseMixin:
    """Feature-agnostic FlashDrive machinery shared by all rollouts."""

    def _init_flashdrive(
        self,
        extended_vision_ranges: bool = False,
        force_sdpa: bool = False,
        num_views: int = 4,
        num_frames_per_view: int = 4,
    ):
        """Initialize FlashDrive state and patch the backbone for the streaming rollout."""
        self.extended_vision_ranges = extended_vision_ranges
        self._past_key_values = None
        self._cached_position_ids = None
        self._cached_streaming_attention_mask = None
        self.frame_ranges = None
        self.traj_text_range = None
        self.is_first_prefill = True
        self.num_views = num_views
        self.num_frames_per_view = num_frames_per_view

        # The streaming rollout requires the patched Qwen3-VL forwards (streaming
        # RoPE, streaming_attention_mask), so patching is part of initialization.
        patch_for_torch_compile(self)
        # Action caching: mix euler_with_cache support ahead of the diffusion's
        # class — a per-instance drop-in subclass, like the model itself.
        if not isinstance(self.diffusion, DiffusionCacheMixin):
            diffusion_cls = type(self.diffusion)
            self.diffusion.__class__ = type(
                f"FlashDrive{diffusion_cls.__name__}", (DiffusionCacheMixin, diffusion_cls), {}
            )
        if force_sdpa:  # see _BackboneTraits.force_sdpa in flashdrive/__init__.py
            self.vlm.model.language_model.config._attn_implementation = "sdpa"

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

    def _setup_static_cache(self, max_cache_len: int, max_batch_size: int):
        """Lazily create the shared StaticCache (persistent across streaming windows)."""
        if self._past_key_values is None:
            self._past_key_values = StaticCache(
                config=self.vlm.config,
                max_cache_len=max_cache_len,
                max_batch_size=max_batch_size,
            )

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
            setattr(
                self, compiled_attr, torch.compile(fn, mode=self._torch_compile, fullgraph=True)
            )
        torch.compiler.cudagraph_mark_step_begin()
        return getattr(self, compiled_attr)()

    def _compiled_step(self, key: str, tensors: dict[str, Any], make_fn):
        """Generic driver for the buffer-backed compiled primitives.

        On first call (per ``key``) it allocates persistent input buffers shaped
        like ``tensors``, builds the closure once via ``make_fn(buffers)``, and
        caches both. Every call then copies the current inputs into those buffers
        and dispatches through :meth:`_dispatch_compiled`. Keying by ``key``
        gives one cudagraph per input shape.

        ``tensors`` values may be a Tensor, a list/tuple of Tensors (e.g. deepstack
        embeds), or ``None`` (an absent optional input); ``buffers`` mirrors that
        structure so the closure can index it by name.
        """
        fn_attr = f"_cstep_fn_{key}"
        buf_attr = f"_cstep_buf_{key}"
        compiled_attr = f"_cstep_compiled_{key}"

        if not hasattr(self, fn_attr):
            buffers: dict[str, Any] = {}
            for name, t in tensors.items():
                if t is None:
                    buffers[name] = None
                elif isinstance(t, (list, tuple)):
                    buffers[name] = [torch.empty_like(e) for e in t]
                else:
                    buffers[name] = torch.empty_like(t)
            setattr(self, buf_attr, buffers)
            setattr(self, fn_attr, make_fn(buffers))

        buffers = getattr(self, buf_attr)
        for name, t in tensors.items():
            if t is None:
                continue
            buf = buffers[name]
            if isinstance(buf, list):
                for b, e in zip(buf, t):
                    b.copy_(e)
            else:
                buf.copy_(t)

        return self._dispatch_compiled(getattr(self, fn_attr), compiled_attr)

    def _embed_tokens_with_images(
        self, input_ids: torch.Tensor, image_embeds: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed tokens and scatter image features into the image-token slots.

        Returns ``(inputs_embeds, image_mask)``; ``image_mask`` is the per-element
        boolean mask the language-model forward reuses as ``visual_pos_masks``.
        """
        inputs_embeds = self.vlm.model.get_input_embeddings()(input_ids)
        image_mask = (
            (input_ids == self.vlm.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
        )
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
        return inputs_embeds, image_mask

    def _encode(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        def make_fn(b):
            def encode_fn():
                pixels = b["pixel_values"].type(self.vlm.model.visual.dtype)
                return self.vlm.model.visual(pixels, grid_thw=b["image_grid_thw"])

            return encode_fn

        return self._compiled_step(
            "encode",
            {
                "pixel_values": pixel_values,
                "image_grid_thw": image_grid_thw,
            },
            make_fn,
        )

    def _action(
        self,
        total_samples: int,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        cache_position: torch.Tensor,
        diffusion_kwargs: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        device = cache_position.device
        num_action_tokens = self.num_action_tokens
        # Noise is freshly sampled each call (not copied from an input), so it lives
        # outside _compiled_step's input buffers; the closure captures it once.
        if not hasattr(self, "_action_noise"):
            self._action_noise = torch.empty(
                total_samples,
                *self.action_space.get_action_space_dims(),
                device=device,
                dtype=torch.bfloat16,
            )
        action_noise = self._action_noise

        def make_fn(b):
            expert_kwargs = {"is_causal": False} if self.config.expert_non_causal_attention else {}
            action_dims = self.action_space.get_action_space_dims()

            def step_fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                action_embeds = self.action_in_proj(x, t)
                if action_embeds.dim() == 2:
                    action_embeds = action_embeds.view(x.shape[0], num_action_tokens, -1)

                hidden = self.expert(
                    inputs_embeds=action_embeds,
                    position_ids=b["position_ids"],
                    past_key_values=self._past_key_values,
                    attention_mask=b["attention_mask"],
                    cache_position=b["cache_position"],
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

            return action_fn

        action_noise.normal_()

        return self._compiled_step(
            "action",
            {
                "position_ids": position_ids,
                "attention_mask": attention_mask,
                "cache_position": cache_position,
            },
            make_fn,
        )

    # =========================== Shared action tail ===========================

    def _sample_actions_and_format(
        self,
        *,
        action_start_pos: torch.Tensor,
        num_traj_samples: int,
        num_traj_sets: int,
        ego_history_xyz: torch.Tensor,
        ego_history_rot: torch.Tensor,
        output_ids: torch.Tensor,
        diffusion_kwargs: dict[str, Any] | None,
        return_extra: bool,
    ):
        """Action-expert diffusion sampling + trajectory formatting (shared tail)."""
        device = output_ids.device
        batch_size = ego_history_xyz.shape[0]
        num_samples = num_traj_samples * num_traj_sets
        cur_pos = action_start_pos[0].item()

        indices = torch.arange(self._past_key_values.max_cache_len, device=device).expand(
            num_samples, -1
        )
        is_prompt = indices < action_start_pos[:, None]
        is_action = (indices >= cur_pos) & (indices < cur_pos + self.num_action_tokens)
        attention_mask = torch.where(
            (is_prompt | is_action)[:, None, None, :], 0.0, torch.finfo(torch.float32).min
        )

        cache_position = torch.arange(cur_pos, cur_pos + self.num_action_tokens, device=device)

        sampled_action = self._action(
            total_samples=batch_size * num_samples,
            position_ids=self._cached_position_ids,
            cache_position=cache_position,
            attention_mask=attention_mask,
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
                extra[key] = np.broadcast_to(
                    np.array(extra[key]).reshape(batch_size, 1, 1),
                    [batch_size, num_traj_sets, num_traj_samples],
                ).copy()
            return pred_xyz, pred_rot, extra
        return pred_xyz, pred_rot

    # =========================== Entry point ===========================

    @torch.inference_mode()
    def sample_trajectories_streaming(
        self,
        data: dict[str, Any],
        max_new_tokens: int = 128,
        temperature: float = 0.6,
        top_p: float = 0.98,
        num_traj_samples: int = 6,
        num_traj_sets: int = 1,
        diffusion_kwargs: dict[str, Any] | None = None,
        torch_compile: str = "max-autotune",
        return_extra: bool = False,
    ):
        """Run the fully-optimized FlashDrive rollout on one window.

        Streaming prefill + DFlash speculative decode + action-expert diffusion.
        ``temperature`` / ``top_p`` drive the CoT decoding (temperature 0 = greedy);
        the defaults match the stock baseline's sampled decoding. The first call per
        stream only prefills the KV cache and returns ``(None, None)`` (plus ``None``
        extra when ``return_extra``).
        """
        self._torch_compile = torch_compile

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

        # ---- cache sizing + lazy allocation ----
        if self.is_first_prefill:
            self.prefill_seq_length = input_ids.shape[1]
        self.max_cache_len = (
            self.prefill_seq_length
            + max_new_tokens
            + self._dflash_block_size
            + self.num_action_tokens
        )
        self._setup_static_cache(
            max_cache_len=self.max_cache_len, max_batch_size=num_samples * batch_size
        )

        # ---- streaming first prefill: cache KV and bail out ----
        if self.is_first_prefill:
            logger.info("Streaming: First prefill - caching KV, position_ids, and attention_mask.")
            self._first_prefill(input_ids, attention_mask, pixel_values, image_grid_thw)
            self._shift_streaming_kv_cache()
            self.is_first_prefill = False
            return (None, None, None) if return_extra else (None, None)

        # ---- streaming prefill inputs (drop everything before the first frame) ----
        vision_start_token_id = self.tokenizer.encode("<|vision_start|>")[0]
        first_vision_start = torch.where(input_ids == vision_start_token_id)[1][0].item()
        input_ids = input_ids[:, first_vision_start:]
        cache_position = self._create_cache_position().to(device)
        seq_len = input_ids.shape[1]
        image_embeds, deepstack_image_embeds = self._encode(pixel_values, image_grid_thw)
        inputs_embeds, image_mask = self._embed_tokens_with_images(input_ids, image_embeds)

        # ---- speculative decode (prefill + draft/verify loop) ----
        output_ids = self._dflash_generate(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            visual_pos_masks=image_mask[..., 0],
            deepstack_image_embeds=deepstack_image_embeds,
            cache_position=cache_position,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

        # ---- shared action-expert tail ----
        output_ids = replace_padding_after_eos(
            token_ids=output_ids,
            eos_token_id=self.traj_start_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        traj_start_pos = self._find_traj_start_positions(output_ids)

        if num_samples > 1:
            self._past_key_values.expand_batch()

        result = self._sample_actions_and_format(
            action_start_pos=self.prefill_seq_length + (traj_start_pos - seq_len) + 1,
            num_traj_samples=num_traj_samples,
            num_traj_sets=num_traj_sets,
            ego_history_xyz=ego_history_xyz,
            ego_history_rot=ego_history_rot,
            output_ids=output_ids,
            diffusion_kwargs=diffusion_kwargs,
            return_extra=return_extra,
        )

        self._shift_streaming_kv_cache()
        return result
