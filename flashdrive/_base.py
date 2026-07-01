"""Shared FlashDrive scaffold.

`FlashDriveBaseMixin` holds the feature-agnostic machinery for the FlashDrive
rollout: state init, torch.compile-wrapped primitives (`_encode` / `_action`),
the StaticCache setup, the shared action-sampling tail, and the single `_rollout`
driver that the public `sample_trajectories_from_flashdrive` dispatches to. The
FlashDrive path is always fully optimized (streaming + DFlash); the streaming- and
dflash-specific behaviour it calls into lives in :mod:`flashdrive.streaming` and
:mod:`flashdrive.dflash`, both mixed onto the model together with this class by
:func:`flashdrive.apply_flashdrive`.
"""

import logging
from typing import Any

import einops
import numpy as np
import torch
from alpamayo1_5.models.token_utils import extract_text_tokens, to_special_token

from flashdrive._patches import StaticCache, patch_for_torch_compile

logger = logging.getLogger(__name__)


class FlashDriveBaseMixin:
    """Feature-agnostic FlashDrive machinery shared by all rollouts."""

    def _init_flashdrive_state(
        self,
        model_version: str = "v1",
        num_views: int = 4,
        num_frames_per_view: int = 4,
    ):
        self.model_version = model_version
        self._past_key_values = None
        self._cached_position_ids = None
        self._cached_streaming_attention_mask = None
        self._cached_rope_deltas = None
        self.vision_start_end_ids_ranges = None
        self.image_token_ids_ranges = None
        self.traj_and_text_ids_range = None
        self.is_first_prefill = True
        self._torch_compile = "max-autotune"
        self.num_views = num_views
        self.num_frames_per_view = num_frames_per_view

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
        num_action_tokens: int,
        total_samples: int,
        device: torch.device,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        cache_position: torch.Tensor,
        diffusion_kwargs: dict[str, Any] | None = None,
    ) -> torch.Tensor:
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
        action_position_ids: torch.Tensor,
        action_start_pos: torch.Tensor,
        cur_pos: int,
        batch_size: int,
        num_samples: int,
        num_traj_samples: int,
        num_traj_sets: int,
        ego_history_xyz: torch.Tensor,
        ego_history_rot: torch.Tensor,
        output_ids: torch.Tensor,
        diffusion_kwargs: dict[str, Any] | None,
        return_extra: bool,
        device: torch.device,
    ):
        """Action-expert diffusion sampling + trajectory formatting (shared tail)."""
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
            num_action_tokens=self.num_action_tokens,
            total_samples=batch_size * num_samples,
            device=device,
            position_ids=action_position_ids,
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

    # =========================== Rollout driver ===========================

    @torch.inference_mode()
    def _rollout(
        self,
        data: dict[str, Any],
        *,
        torch_compile: str,
        max_new_tokens: int,
        num_traj_samples: int,
        num_traj_sets: int,
        diffusion_kwargs: dict[str, Any] | None,
        **kwargs: Any,
    ):
        """The fully-optimized FlashDrive rollout: streaming prefill + DFlash decode."""
        self._torch_compile = torch_compile
        if torch_compile and not hasattr(self, "_patched_for_compile"):
            patch_for_torch_compile(self, mode="streaming")
            self._patched_for_compile = True
        self._ensure_dflash_refs()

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
        block_size = self._dflash_block_size

        # ---- cache sizing + lazy allocation ----
        if self.is_first_prefill:
            self.prefill_seq_length = input_ids.shape[1]
        self.max_cache_len = (
            self.prefill_seq_length + max_new_tokens + block_size + self.num_action_tokens
        )
        self._setup_static_cache(
            max_cache_len=self.max_cache_len,
            max_batch_size=num_samples * batch_size,
            reset=False,
        )

        # ---- streaming first prefill: cache KV and bail out ----
        if self.is_first_prefill:
            logger.info("Streaming: First prefill - caching KV, position_ids, and attention_mask.")
            self._first_prefill(input_ids, attention_mask, pixel_values, image_grid_thw, device)
            self._update_past_key_values()
            self.is_first_prefill = False
            return (None, None, None) if return_extra else (None, None)

        # ---- streaming prefill ----
        vision_start_token_id = self.tokenizer.encode("<|vision_start|>")[0]
        first_vision_start = torch.where(input_ids == vision_start_token_id)[1][0].item()
        input_ids = input_ids[:, first_vision_start:]
        cache_position = self._create_cache_position().to(device)
        seq_len = input_ids.shape[1]
        image_embeds, deepstack_image_embeds = self._encode(pixel_values, image_grid_thw)
        inputs_embeds, image_mask = self._embed_tokens_with_images(input_ids, image_embeds)

        return self._dflash_generate(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            image_mask=image_mask,
            deepstack_image_embeds=deepstack_image_embeds,
            cache_position=cache_position,
            prefill_position_ids=self._cached_position_ids,
            prefill_streaming_mask=self._ensure_streaming_attention_mask(cache_position, device),
            seq_len=seq_len,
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

    # =========================== Entry point ===========================

    def sample_trajectories_from_flashdrive(
        self,
        data: dict[str, Any],
        max_new_tokens: int = 128,
        num_traj_samples: int = 6,
        num_traj_sets: int = 1,
        diffusion_kwargs: dict[str, Any] | None = None,
        torch_compile: str = "max-autotune",
        **kwargs: Any,
    ):
        return self._rollout(
            data,
            torch_compile=torch_compile,
            max_new_tokens=max_new_tokens,
            num_traj_samples=num_traj_samples,
            num_traj_sets=num_traj_sets,
            diffusion_kwargs=diffusion_kwargs,
            **kwargs,
        )
