import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import DynamicCache, StaticCache
from transformers.generation.logits_process import LogitsProcessor

logger = logging.getLogger(__name__)


def build_target_layer_ids(num_target_layers: int, num_draft_layers: int) -> list[int]:
    if num_draft_layers == 1:
        return [(num_target_layers // 2)]
    start = 1
    end = num_target_layers - 3
    span = end - start
    target_layer_ids = [
        int(round(start + (i * span) / (num_draft_layers - 1)))
        for i in range(num_draft_layers)
    ]
    return target_layer_ids


def extract_context_feature(
    hidden_states: tuple[torch.Tensor, ...],
    layer_ids: list[int],
) -> torch.Tensor:
    offset = 1  # Account for embedding layer in hidden_states
    selected_states = []
    for layer_id in layer_ids:
        selected_states.append(hidden_states[layer_id + offset])
    target_hidden = torch.cat(selected_states, dim=-1)
    return target_hidden


def sample_tokens(
    logits: torch.Tensor,
    temperature: float = 0.0,
    logits_processor: LogitsProcessor | None = None,
) -> torch.Tensor:
    bsz, seq_len, vocab_size = logits.shape

    if logits_processor is not None:
        if isinstance(logits_processor, _TrajectoryTokenMask):
            offset = logits_processor.traj_token_offset
            size = logits_processor.traj_vocab_size
            logits[:, :, offset : offset + size] = float("-inf")
        else:
            processed_logits = []
            for pos in range(seq_len):
                pos_logits = logits_processor(None, logits[:, pos, :])
                processed_logits.append(pos_logits)
            logits = torch.stack(processed_logits, dim=1)

    if temperature < 1e-5:
        return torch.argmax(logits, dim=-1)
    logits = logits.view(-1, vocab_size)
    logits = logits / temperature
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).view(bsz, seq_len)


class _TrajectoryTokenMask(LogitsProcessor):
    def __init__(self, traj_token_offset: int, traj_vocab_size: int):
        super().__init__()
        self.traj_token_offset = traj_token_offset
        self.traj_vocab_size = traj_vocab_size

    def __call__(
        self, input_ids: torch.LongTensor | None, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        scores[:, self.traj_token_offset : self.traj_token_offset + self.traj_vocab_size] = float(
            "-inf"
        )
        return scores


@dataclass
class DFlashConfig:
    block_size: int = 8
    mask_token: str = "<|MASK|>"
    temperature: float = 0.0
    target_layer_ids: list[int] | None = None
    traj_token_offset: int | None = None
    traj_vocab_size: int | None = None
    mask_token_id_override: int | None = None
    init_mask_to_mean: bool = True
    torch_compile: str | None = None
    max_cache_len: int = 3120
    use_static_cache: bool = False
    use_capture_layer_ids: bool = False


@dataclass
class GenerationStats:
    total_tokens: int = 0
    total_iterations: int = 0
    acceptance_lengths: list[int] = field(default_factory=list)
    draft_matches: list[int] = field(default_factory=list)
    tokens_verified: list[int] = field(default_factory=list)
    hit_stop: list[bool] = field(default_factory=list)
    drafting_iterations: int = 0
    prefill_time_ms: float = 0.0
    vit_time_ms: float = 0.0
    llm_prefill_time_ms: float = 0.0
    decode_time_ms: float = 0.0
    block_size: int = 8
    draft_time_ms: float = 0.0
    verify_time_ms: float = 0.0
    cache_time_ms: float = 0.0
    sample_time_ms: float = 0.0
    lm_head_time_ms: float = 0.0

    @property
    def mean_acceptance_length(self) -> float:
        if not self.acceptance_lengths:
            return 0.0
        return sum(self.acceptance_lengths) / len(self.acceptance_lengths)

    @property
    def mean_match_length(self) -> float:
        if not self.draft_matches:
            return 0.0
        return sum(self.draft_matches) / len(self.draft_matches)

    @property
    def acceptance_rate(self) -> float:
        if self.drafting_iterations == 0:
            return 0.0
        total_possible = self.drafting_iterations * self.block_size
        total_accepted = sum(self.acceptance_lengths)
        return total_accepted / total_possible if total_possible > 0 else 0.0

    @property
    def match_rate(self) -> float:
        total_verified = sum(self.tokens_verified)
        total_matched = sum(self.draft_matches)
        return total_matched / total_verified if total_verified > 0 else 0.0


class DFlashAlpamayoAccelerator:

    def __init__(
        self,
        draft_model: nn.Module,
        target_vlm: nn.Module,
        tokenizer: Any,
        config: DFlashConfig | None = None,
    ):
        self.draft_model = draft_model
        self.target_vlm = target_vlm
        self.tokenizer = tokenizer
        self.config = config or DFlashConfig()

        self.block_size = getattr(draft_model, 'block_size', self.config.block_size)

        if self.config.target_layer_ids is not None:
            self.target_layer_ids = self.config.target_layer_ids
        elif hasattr(draft_model, 'target_layer_ids'):
            self.target_layer_ids = draft_model.target_layer_ids
        else:
            num_target_layers = target_vlm.config.text_config.num_hidden_layers
            num_draft_layers = draft_model.config.num_hidden_layers
            self.target_layer_ids = build_target_layer_ids(num_target_layers, num_draft_layers)

        self.mask_token_id = self._setup_mask_token()

        self._embed_tokens = target_vlm.model.language_model.embed_tokens
        self._lm_head = target_vlm.lm_head

        self._logits_processor = None
        if self.config.traj_token_offset is not None and self.config.traj_vocab_size is not None:
            self._logits_processor = _TrajectoryTokenMask(
                traj_token_offset=self.config.traj_token_offset,
                traj_vocab_size=self.config.traj_vocab_size,
            )
            logger.info(
                f"[DFlash] Trajectory token masking enabled: "
                f"offset={self.config.traj_token_offset}, vocab_size={self.config.traj_vocab_size}"
            )

        self._torch_compile = self.config.torch_compile
        self._language_model = target_vlm.model.language_model

        self._use_capture_layer_ids = self.config.use_capture_layer_ids

        if self._torch_compile is not None:
            self._language_model.set_capture_layer_ids(self.target_layer_ids)
            self._captured_hidden_states: dict[int, torch.Tensor] = {}
            self._hooks: list = []
            self._static_cache: StaticCache | None = None  # created lazily in generate()
            logger.info(
                f"[DFlash] torch.compile enabled (mode={self._torch_compile}): "
                "using model-level hidden state capture instead of hooks"
            )
        elif self._use_capture_layer_ids:
            self._language_model.set_capture_layer_ids(self.target_layer_ids)
            self._captured_hidden_states: dict[int, torch.Tensor] = {}
            self._hooks: list = []
            if self.config.use_static_cache:
                self._static_cache: StaticCache | None = None
            logger.info(
                "[DFlash] Using model-level set_capture_layer_ids (no compile, no hooks)"
            )
        else:
            self._captured_hidden_states: dict[int, torch.Tensor] = {}
            self._hooks: list = []
            self._setup_hidden_state_hooks()
            if self.config.use_static_cache:
                self._static_cache: StaticCache | None = None

        self._inference_dtype = target_vlm.get_input_embeddings().weight.dtype
        self._inference_device = next(target_vlm.parameters()).device
        logger.info(f"[DFlash] Detected model inference dtype: {self._inference_dtype}")

        logger.info(
            f"DFlash accelerator initialized: block_size={self.block_size}, "
            f"target_layers={self.target_layer_ids}, mask_token_id={self.mask_token_id}, "
            f"torch_compile={self._torch_compile}"
        )

    def _setup_mask_token(self) -> int:

        if self.config.mask_token_id_override is not None:
            mask_id = self.config.mask_token_id_override
            vocab_size = self.target_vlm.get_input_embeddings().weight.shape[0]
            if mask_id == vocab_size:
                logger.info(f"[DFlash] Resizing embeddings from {vocab_size} to {vocab_size + 1} for mask token")
                self.target_vlm.resize_token_embeddings(vocab_size + 1)
            elif mask_id > vocab_size:
                raise ValueError(
                    f"mask_token_id_override={mask_id} is out of vocabulary range ({vocab_size}). "
                    "Ensure the ID matches the token used during DFlash training."
                )
            if self.config.init_mask_to_mean:
                logger.info(f"[DFlash] Resetting mask token {mask_id} embedding to vocab mean (matching training)")
                self._init_mask_embedding_to_mean(mask_id)
            logger.info(f"[DFlash] Using override mask_token_id={mask_id}")
            return mask_id

        if self.tokenizer.mask_token_id is not None:
            logger.info(
                f"[DFlash] Using existing mask token: {self.tokenizer.mask_token} "
                f"(ID: {self.tokenizer.mask_token_id})"
            )
            if self.config.init_mask_to_mean:
                logger.info(f"[DFlash] Resetting mask token {self.tokenizer.mask_token_id} embedding to vocab mean (matching training)")
                self._init_mask_embedding_to_mean(self.tokenizer.mask_token_id)
            return self.tokenizer.mask_token_id

        for reserved_token in ["<|extra_0|>", "<|placeholder|>", "[MASK]"]:
            try:
                token_id = self.tokenizer.convert_tokens_to_ids(reserved_token)
                if token_id != self.tokenizer.unk_token_id:
                    logger.info(
                        f"[DFlash] Found potential mask token '{reserved_token}' (ID: {token_id}). "
                        "If draft quality is poor, verify this matches the DFlash training config."
                    )
                    self.tokenizer.mask_token = reserved_token
                    if self.config.init_mask_to_mean:
                        logger.info(f"[DFlash] Resetting reserved token {token_id} embedding to vocab mean (matching training)")
                        self._init_mask_embedding_to_mean(token_id)
                    return token_id
            except Exception:
                continue

        logger.warning(
            "[DFlash] No existing mask token found. Adding new token. "
            "WARNING: If using a pretrained DFlash checkpoint, this may cause poor draft quality. "
            "Set mask_token_id_override in DFlashConfig to the correct token ID."
        )
        num_added = self.tokenizer.add_special_tokens({"mask_token": self.config.mask_token})
        if num_added > 0:
            self.target_vlm.resize_token_embeddings(len(self.tokenizer))
            logger.info(f"[DFlash] Added mask token '{self.config.mask_token}' to tokenizer")

            if self.config.init_mask_to_mean:
                self._init_mask_embedding_to_mean()

        return self.tokenizer.mask_token_id

    def _init_mask_embedding_to_mean(self, mask_id: int | None = None) -> None:
        input_embeddings = self.target_vlm.get_input_embeddings()
        if mask_id is None:
            mask_id = self.tokenizer.mask_token_id

        with torch.no_grad():
            all_embeddings = input_embeddings.weight[:-1]  # Exclude last (new) token
            mean_embedding = all_embeddings.mean(dim=0)
            input_embeddings.weight[mask_id] = mean_embedding

        logger.info(
            f"[DFlash] Initialized mask token embedding (ID: {mask_id}) to mean of vocabulary. "
            "For best results, use the exact mask token from DFlash training."
        )

    def _setup_hidden_state_hooks(self) -> None:
        def make_hook(layer_id: int):
            def hook_fn(module, input, output):
                if isinstance(output, tuple):
                    self._captured_hidden_states[layer_id] = output[0]
                else:
                    self._captured_hidden_states[layer_id] = output
            return hook_fn

        language_model = self.target_vlm.model.language_model
        for layer_id in self.target_layer_ids:
            layer = language_model.layers[layer_id]
            hook = layer.register_forward_hook(make_hook(layer_id))
            self._hooks.append(hook)

        logger.info(f"[DFlash] Registered hooks on {len(self.target_layer_ids)} layers for efficient hidden state capture")

    def _extract_hooked_hidden_states(self) -> torch.Tensor:
        selected_states = [self._captured_hidden_states[layer_id] for layer_id in self.target_layer_ids]
        return torch.cat(selected_states, dim=-1)

    def _clear_captured_states(self) -> None:
        self._captured_hidden_states.clear()

    @staticmethod
    def _set_fp8_enabled(enabled: bool) -> None:
        try:
            import sys
            awq_root = str(Path(__file__).parent.parent / "awq")
            if awq_root not in sys.path:
                sys.path.insert(0, awq_root)
            from awq.quantize.qmodule import WQLinear
            WQLinear._fp8_globally_enabled = enabled
        except ImportError:
            pass


    def _draft(
        self,
        block_output_ids: torch.Tensor,   # (1, block_size)
        target_context: torch.Tensor,     # (1, 1, context_dim)
        position_ids: torch.Tensor,       # (1, 1+block_size)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not hasattr(self, "_draft_fn"):
            self._draft_block_ids = torch.empty_like(block_output_ids)
            self._draft_context = torch.empty_like(target_context)
            self._draft_pos_ids = torch.empty_like(position_ids)

            def draft_fn():
                noise = self._embed_tokens(self._draft_block_ids)
                hidden = self.draft_model(
                    target_hidden=self._draft_context,
                    noise_embedding=noise,
                    position_ids=self._draft_pos_ids,
                    past_key_values=None,
                    use_cache=False,
                    is_causal=False,
                )
                logits = self._lm_head(hidden[:, 1:, :])
                return hidden, logits

            self._draft_fn = draft_fn

        self._draft_block_ids.copy_(block_output_ids)
        self._draft_context.copy_(target_context)
        self._draft_pos_ids.copy_(position_ids)

        if not hasattr(self, "_compiled_draft_fn"):
            self._draft_fn()  # Warmup
            self._compiled_draft_fn = torch.compile(
                self._draft_fn, mode=self._torch_compile, fullgraph=True
            )

        torch.compiler.cudagraph_mark_step_begin()
        return self._compiled_draft_fn()

    def _verify(
        self,
        input_ids: torch.Tensor,       # (1, block_size)
        position_ids: torch.Tensor,    # (3, 1, block_size) or (1, block_size)
        cache_position: torch.Tensor,  # (block_size,)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not hasattr(self, "_verify_fn"):
            self._verify_input_ids = torch.empty_like(input_ids)
            self._verify_position_ids = torch.empty_like(position_ids)
            self._verify_cache_position = torch.empty_like(cache_position)

            def verify_fn():
                output = self._language_model(
                    input_ids=self._verify_input_ids,
                    position_ids=self._verify_position_ids,
                    past_key_values=self._static_cache,
                    cache_position=self._verify_cache_position,
                    use_cache=True,
                )
                logits = self._lm_head(output.last_hidden_state)
                # hidden_states is tuple of captured layers (set via set_capture_layer_ids)
                context = torch.cat(output.hidden_states, dim=-1)
                return logits, context

            self._verify_fn = verify_fn

        self._verify_input_ids.copy_(input_ids)
        self._verify_position_ids.copy_(position_ids)
        self._verify_cache_position.copy_(cache_position)

        if not hasattr(self, "_compiled_verify_fn"):
            self._verify_fn()  # Warmup
            self._compiled_verify_fn = torch.compile(
                self._verify_fn, mode=self._torch_compile, fullgraph=True
            )

        torch.compiler.cudagraph_mark_step_begin()
        return self._compiled_verify_fn()


    @staticmethod
    def _patch_static_cache_dtype(cache: StaticCache) -> None:
        from transformers.cache_utils import StaticLayer

        _orig_update = StaticLayer.update

        def _update_with_cast(self, key_states, value_states, cache_kwargs=None):
            if self.is_initialized and self.keys is not None:
                key_states = key_states.to(self.keys.dtype)
                value_states = value_states.to(self.values.dtype)
            return _orig_update(self, key_states, value_states, cache_kwargs)

        StaticLayer.update = _update_with_cast

    def _transfer_dynamic_to_static_cache(
        self,
        dynamic_cache: DynamicCache,
        seq_len: int,
    ) -> StaticCache:
        if self._static_cache is None:
            text_config = self.target_vlm.config.text_config
            self._static_cache = StaticCache(
                config=text_config,
                max_cache_len=self.config.max_cache_len,
                dtype=self._inference_dtype,
            )
            self._patch_static_cache_dtype(self._static_cache)

        self._static_cache.reset()

        for layer_idx in range(len(dynamic_cache)):
            k, v = dynamic_cache[layer_idx]
            k = k[:, :, :seq_len, :].to(self._inference_dtype)
            v = v[:, :, :seq_len, :].to(self._inference_dtype)
            cache_position = torch.arange(seq_len, device=k.device)
            self._static_cache.update(k, v, layer_idx, {"cache_position": cache_position})

        return self._static_cache

    def _crop_static_cache(self, valid_length: int) -> None:
        for layer in self._static_cache.layers:
            if layer.is_initialized:
                layer.keys[:, :, valid_length:, :].zero_()
                layer.values[:, :, valid_length:, :].zero_()

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.LongTensor,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        max_new_tokens: int = 256,
        stop_token_ids: list[int] | None = None,
        temperature: float | None = None,
        position_ids: torch.Tensor | None = None,
        rope_deltas: torch.Tensor | None = None,
        enable_detailed_timing: bool = False,
        log_file: str | None = None,
        **prefill_kwargs,
    ) -> tuple[torch.Tensor, GenerationStats]:

        self.draft_model.eval()
        self.target_vlm.eval()

        device = input_ids.device
        bsz = input_ids.shape[0]
        temperature = temperature if temperature is not None else self.config.temperature
        block_size = self.block_size
        stats = GenerationStats(block_size=block_size)

        if bsz != 1:
            raise ValueError(
                f"DFlash speculative decoding requires batch_size=1, got {bsz}. "
                "For batched inference, process sequences sequentially or use standard generation."
            )

        num_input_tokens = input_ids.shape[1]
        max_length = num_input_tokens + max_new_tokens

        output_ids = torch.full(
            (bsz, max_length + block_size),
            self.mask_token_id,
            dtype=torch.long,
            device=device,
        )

        past_key_values_target = DynamicCache()
        past_key_values_draft = DynamicCache()

        import time
        import json

        log_handle = None
        generation_start_time = time.perf_counter()
        if log_file is not None:
            log_handle = open(log_file, 'w')
            log_handle.write(json.dumps({
                "timestamp_ms": 0.0,
                "phase": "prefill_start",
                "num_input_tokens": num_input_tokens,
                "max_new_tokens": max_new_tokens,
                "mask_token_id": self.mask_token_id,
            }) + '\n')
            log_handle.flush()

        prefill_start = time.perf_counter()

        self._set_fp8_enabled(True)

        prefill_kwargs_internal = dict(prefill_kwargs)
        self._clear_captured_states()

        vit_start_event = torch.cuda.Event(enable_timing=True)
        vit_end_event = torch.cuda.Event(enable_timing=True)
        vit_hook = None
        visual = getattr(self.target_vlm.model, 'visual', None)
        if visual is not None and pixel_values is not None and not self._use_capture_layer_ids:
            def _vit_pre_hook(module, args, kwargs):
                vit_start_event.record()
                return None
            def _vit_post_hook(module, args, kwargs, output):
                vit_end_event.record()
                return None
            vit_hook = visual.register_forward_pre_hook(_vit_pre_hook, with_kwargs=True)
            vit_post_hook = visual.register_forward_hook(_vit_post_hook, with_kwargs=True)

        use_compiled = self._torch_compile is not None
        use_static = use_compiled or self.config.use_static_cache
        prefill_cache_position = torch.arange(num_input_tokens, device=device) if use_static else None

        if self._use_capture_layer_ids:
            required_cache_len = num_input_tokens + max_new_tokens + block_size
            if self._static_cache is None or self._static_cache.max_cache_len < required_cache_len:
                text_config = self.target_vlm.config.text_config
                self._static_cache = StaticCache(
                    config=text_config,
                    max_cache_len=required_cache_len,
                    dtype=self._inference_dtype,
                )
                self._patch_static_cache_dtype(self._static_cache)
            self._static_cache.reset()

            if pixel_values is not None:
                position_ids, rope_deltas = self.target_vlm.model.get_rope_index(
                    input_ids, image_grid_thw,
                )
            else:
                position_ids = torch.arange(
                    num_input_tokens, device=device,
                ).unsqueeze(0)
                rope_deltas = None

            inputs_embeds = self.target_vlm.model.get_input_embeddings()(input_ids)

            if pixel_values is not None:
                visual_model = self.target_vlm.model.visual
                vit_start_event.record()
                pixel_values_typed = pixel_values.type(visual_model.dtype)
                image_embeds, deepstack_image_embeds = visual_model(
                    pixel_values_typed, grid_thw=image_grid_thw,
                )
                vit_end_event.record()
                image_mask = (
                    input_ids == self.target_vlm.config.image_token_id
                ).unsqueeze(-1).expand_as(inputs_embeds)
                inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
                visual_pos_masks = image_mask[..., 0]
            else:
                deepstack_image_embeds = None
                visual_pos_masks = None

            lm_output = self._language_model(
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                past_key_values=self._static_cache,
                cache_position=prefill_cache_position,
                visual_pos_masks=visual_pos_masks,
                deepstack_visual_embeds=deepstack_image_embeds,
                use_cache=True,
            )
            prefill_logits = self._lm_head(lm_output.last_hidden_state[:, -1:, :])

            captured = lm_output.hidden_states
            full_hidden = torch.cat(captured, dim=-1)
            target_hidden = full_hidden[:, -1:, :]  # (B, 1, context_dim)
            current_seq_len = num_input_tokens
        else:
            if pixel_values is not None:
                prefill_output = self.target_vlm(
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    past_key_values=past_key_values_target,
                    cache_position=prefill_cache_position,
                    use_cache=True,
                    output_hidden_states=False,
                    **prefill_kwargs_internal,
                )
                rope_deltas = getattr(self.target_vlm.model, "rope_deltas", None)
            else:
                simple_position_ids = torch.arange(num_input_tokens, device=device).unsqueeze(0)
                prefill_output = self.target_vlm(
                    input_ids=input_ids,
                    position_ids=simple_position_ids,
                    past_key_values=past_key_values_target,
                    cache_position=prefill_cache_position,
                    use_cache=True,
                    output_hidden_states=False,
                    **prefill_kwargs_internal,
                )
                rope_deltas = None
            prefill_logits = prefill_output.logits[:, -1:, :]

            full_hidden = self._extract_hooked_hidden_states()
            target_hidden = full_hidden[:, -1:, :]  # (B, 1, hidden_dim)
            current_seq_len = num_input_tokens

        if vit_hook is not None:
            vit_hook.remove()
            vit_post_hook.remove()

        output_ids[:, :num_input_tokens] = input_ids

        output_ids[:, num_input_tokens : num_input_tokens + 1] = sample_tokens(
            prefill_logits, temperature, self._logits_processor
        )

        torch.cuda.synchronize()
        stats.prefill_time_ms = (time.perf_counter() - prefill_start) * 1000

        self._set_fp8_enabled(False)

        if use_static and not self._use_capture_layer_ids:
            if use_compiled:
                from alpamayo_r1.flashdrive.system import patch_for_torch_compile
                if not hasattr(self, "_patched_for_compile"):
                    patch_for_torch_compile(self.target_vlm, mode="non-streaming")
                    self._patched_for_compile = True
            self._transfer_dynamic_to_static_cache(past_key_values_target, current_seq_len)

        if visual is not None and pixel_values is not None:
            stats.vit_time_ms = vit_start_event.elapsed_time(vit_end_event)
            stats.llm_prefill_time_ms = stats.prefill_time_ms - stats.vit_time_ms
        else:
            stats.vit_time_ms = 0.0
            stats.llm_prefill_time_ms = stats.prefill_time_ms

        if log_handle is not None:
            log_handle.write(json.dumps({
                "timestamp_ms": (time.perf_counter() - generation_start_time) * 1000,
                "phase": "prefill_end",
                "prefill_ms": stats.prefill_time_ms,
            }) + '\n')
            log_handle.flush()

        decode_start = time.perf_counter()
        start = num_input_tokens

        reset_position_ids = torch.arange(
            0, 1 + block_size, device=device
        ).unsqueeze(0).expand(bsz, -1)
        base_block_positions = torch.arange(0, block_size, device=device, dtype=torch.long)
        if rope_deltas is not None:
            rope_deltas_long = rope_deltas.to(dtype=torch.long, device=device)

        if enable_detailed_timing:
            draft_events = []  # List of (start_event, end_event) tuples
            verify_events = []
            sample_events = []
            cache_events = []
            lm_head_events = []

        while start < max_length:
            block_output_ids = output_ids[:, start : start + block_size].clone()

            block_positions = base_block_positions + start
            if rope_deltas is not None:
                block_position_ids = block_positions.view(1, 1, -1).expand(3, bsz, -1) + rope_deltas_long.unsqueeze(-1)
            else:
                block_position_ids = block_positions.unsqueeze(0).expand(bsz, -1)

            current_context = target_hidden[:, -1:, :]  # (B, 1, hidden_dim)

            if enable_detailed_timing:
                draft_start_event = torch.cuda.Event(enable_timing=True)
                draft_end_event = torch.cuda.Event(enable_timing=True)
                draft_start_event.record()

            if use_compiled:
                _draft_hidden, draft_logits = self._draft(
                    block_output_ids, current_context, reset_position_ids,
                )
            else:
                noise_embedding = self._embed_tokens(block_output_ids)
                draft_hidden = self.draft_model(
                    target_hidden=current_context,
                    noise_embedding=noise_embedding,
                    position_ids=reset_position_ids,
                    past_key_values=None,
                    use_cache=False,
                    is_causal=False,
                )
                draft_logits = self._lm_head(draft_hidden[:, 1:, :])

            if enable_detailed_timing:
                draft_end_event.record()
                draft_events.append((draft_start_event, draft_end_event))
                lm_head_start_event = torch.cuda.Event(enable_timing=True)
                lm_head_end_event = torch.cuda.Event(enable_timing=True)
                lm_head_start_event.record()
                lm_head_end_event.record()
                lm_head_events.append((lm_head_start_event, lm_head_end_event))

            if enable_detailed_timing:
                sample_start_event = torch.cuda.Event(enable_timing=True)
                sample_end_event = torch.cuda.Event(enable_timing=True)
                sample_start_event.record()

            block_output_ids[:, 1:] = sample_tokens(
                draft_logits, temperature, self._logits_processor
            )

            if enable_detailed_timing:
                sample_end_event.record()
                sample_events.append((sample_start_event, sample_end_event))

            if enable_detailed_timing:
                verify_start_event = torch.cuda.Event(enable_timing=True)
                verify_end_event = torch.cuda.Event(enable_timing=True)
                verify_start_event.record()

            if use_compiled:
                verify_cache_position = torch.arange(
                    current_seq_len, current_seq_len + block_size, device=device
                )
                verify_logits, verify_context = self._verify(
                    block_output_ids, block_position_ids, verify_cache_position,
                )
            elif use_static:
                verify_cache_position = torch.arange(
                    current_seq_len, current_seq_len + block_size, device=device
                )
                self._clear_captured_states()
                inputs_embeds = self._embed_tokens(block_output_ids)
                lm_output = self._language_model(
                    inputs_embeds=inputs_embeds,
                    position_ids=block_position_ids,
                    past_key_values=self._static_cache,
                    cache_position=verify_cache_position,
                    use_cache=True,
                )
                verify_logits = self._lm_head(lm_output[0])
                if self._use_capture_layer_ids:
                    verify_context = torch.cat(lm_output.hidden_states, dim=-1)
            else:
                self._clear_captured_states()
                verify_output = self.target_vlm(
                    input_ids=block_output_ids,
                    position_ids=block_position_ids,
                    past_key_values=past_key_values_target,
                    use_cache=True,
                    output_hidden_states=False,
                )
                verify_logits = verify_output.logits

            if enable_detailed_timing:
                verify_end_event.record()
                verify_events.append((verify_start_event, verify_end_event))

            if enable_detailed_timing:
                sample2_start_event = torch.cuda.Event(enable_timing=True)
                sample2_end_event = torch.cuda.Event(enable_timing=True)
                sample2_start_event.record()

            posterior = sample_tokens(
                verify_logits, temperature, self._logits_processor
            )

            if enable_detailed_timing:
                sample2_end_event.record()
                sample_events.append((sample2_start_event, sample2_end_event))

            matches = block_output_ids[:, 1:] == posterior[:, :-1]
            acceptance_length = matches.cumprod(dim=1).sum(dim=1)[0].item()

            output_ids[:, start : start + acceptance_length + 1] = block_output_ids[
                :, : acceptance_length + 1
            ]
            output_ids[:, start + acceptance_length + 1] = posterior[:, acceptance_length]

            hit_stop = False
            stop_position = None
            tokens_to_advance = acceptance_length + 1  # default: acceptance_length drafts + 1 posterior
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
                        output_ids[:, start + stop_position + 1:] = self.mask_token_id
                elif posterior[0, acceptance_length].item() == period_token_id:
                    hit_stop = True
                    stop_position = acceptance_length + 1

            start += tokens_to_advance
            if hit_stop and stop_position is not None:
                stats.acceptance_lengths.append(stop_position)
            else:
                stats.acceptance_lengths.append(acceptance_length + 1)
            if hit_stop and stop_position is not None:
                draft_matched = min(stop_position - 1, block_size - 1)
                draft_verified = draft_matched  # same tokens
                stats.draft_matches.append(draft_matched)
                stats.tokens_verified.append(draft_verified)
                stats.hit_stop.append(True)
            else:
                stats.draft_matches.append(acceptance_length)  # pure draft matches
                stats.tokens_verified.append(block_size - 1)  # 7 draft tokens
                stats.hit_stop.append(False)
            stats.drafting_iterations += 1
            stats.total_iterations += 1

            if log_handle is not None:
                total_accepted = sum(stats.acceptance_lengths)
                total_possible = stats.total_iterations * block_size
                current_end = min(start, output_ids.shape[1])
                valid_ids = output_ids[0, :current_end].tolist()
                log_handle.write(json.dumps({
                    "timestamp_ms": (time.perf_counter() - generation_start_time) * 1000,
                    "phase": "decode_step",
                    "step": stats.total_iterations,
                    "tokens_generated": start - num_input_tokens,
                    "acceptance_rate": total_accepted / total_possible if total_possible > 0 else 0,
                    "acceptance_length": stats.acceptance_lengths[-1],
                    "output_ids": valid_ids,
                }) + '\n')
                log_handle.flush()

            if hit_stop:
                break

            if use_static:
                current_seq_len += acceptance_length + 1
                if acceptance_length < block_size - 1:
                    if enable_detailed_timing:
                        cache_start_event = torch.cuda.Event(enable_timing=True)
                        cache_end_event = torch.cuda.Event(enable_timing=True)
                        cache_start_event.record()

                    self._crop_static_cache(current_seq_len)

                    if enable_detailed_timing:
                        cache_end_event.record()
                        cache_events.append((cache_start_event, cache_end_event))

                if use_compiled or self._use_capture_layer_ids:
                    # Extract hidden state from verify context (returned by _verify or capture_layer_ids)
                    target_hidden = verify_context[:, acceptance_length : acceptance_length + 1, :]
                else:
                    # Extract hidden state from hooks
                    new_hidden = self._extract_hooked_hidden_states()
                    target_hidden = new_hidden[:, acceptance_length : acceptance_length + 1, :]
            else:
                if acceptance_length < block_size - 1:
                    if enable_detailed_timing:
                        cache_start_event = torch.cuda.Event(enable_timing=True)
                        cache_end_event = torch.cuda.Event(enable_timing=True)
                        cache_start_event.record()

                    past_key_values_target.crop(start)

                    if enable_detailed_timing:
                        cache_end_event.record()
                        cache_events.append((cache_start_event, cache_end_event))

                new_hidden = self._extract_hooked_hidden_states()
                target_hidden = new_hidden[:, acceptance_length : acceptance_length + 1, :]

        if enable_detailed_timing:
            torch.cuda.synchronize()  # Wait for all GPU ops to complete
            for start_evt, end_evt in draft_events:
                stats.draft_time_ms += start_evt.elapsed_time(end_evt)
            for start_evt, end_evt in verify_events:
                stats.verify_time_ms += start_evt.elapsed_time(end_evt)
            for start_evt, end_evt in sample_events:
                stats.sample_time_ms += start_evt.elapsed_time(end_evt)
            for start_evt, end_evt in cache_events:
                stats.cache_time_ms += start_evt.elapsed_time(end_evt)
            for start_evt, end_evt in lm_head_events:
                stats.lm_head_time_ms += start_evt.elapsed_time(end_evt)

        stats.decode_time_ms = (time.perf_counter() - decode_start) * 1000

        output_ids = output_ids[:, :max_length]
        mask = output_ids[0] != self.mask_token_id
        output_ids = output_ids[:, mask]

        if stop_token_ids is not None:
            stop_token_ids_tensor = torch.tensor(stop_token_ids, device=device)
            generated_tokens = output_ids[0, num_input_tokens:]
            stop_indices = torch.isin(generated_tokens, stop_token_ids_tensor).nonzero(as_tuple=True)[0]
            if stop_indices.numel() > 0:
                output_ids = output_ids[:, :num_input_tokens + stop_indices[0] + 1]

        stats.total_tokens = output_ids.shape[1] - num_input_tokens

        if log_handle is not None:
            log_handle.write(json.dumps({
                "timestamp_ms": (time.perf_counter() - generation_start_time) * 1000,
                "phase": "done",
                "total_tokens": stats.total_tokens,
                "prefill_ms": stats.prefill_time_ms,
                "decode_ms": stats.decode_time_ms,
                "total_iterations": stats.total_iterations,
                "acceptance_rate": stats.acceptance_rate,
                "final_output_ids": output_ids[0].tolist(),
            }) + '\n')
            log_handle.close()

        if use_static:
            # Convert StaticCache → DynamicCache for downstream compatibility.
            kv_cache = DynamicCache()
            valid_len = current_seq_len
            for layer_idx, layer in enumerate(self._static_cache.layers):
                if layer.is_initialized:
                    k = layer.keys[:, :, :valid_len, :].clone()
                    v = layer.values[:, :, :valid_len, :].clone()
                    kv_cache.update(k, v, layer_idx)
        else:
            kv_cache = past_key_values_target
        return output_ids, stats, kv_cache, rope_deltas


def load_dflash_draft_model(
    draft_model_name_or_path: str = "~/exp/dflash",
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    dflash_path: str | Path | None = None,
    local_files_only: bool = False,
):

    if dflash_path is None:
        dflash_path = Path(__file__).parent.parent.parent / "dflash"
    dflash_path = Path(dflash_path)

    if str(dflash_path) not in sys.path:
        sys.path.insert(0, str(dflash_path))

    from .dflash_model import DFlashDraftModel

    logger.info(f"Loading DFlash draft model from {draft_model_name_or_path}")

    draft_model = DFlashDraftModel.from_pretrained(
        draft_model_name_or_path,
        trust_remote_code=True,
        torch_dtype=dtype,
        local_files_only=local_files_only,
    ).to(device).eval()

    info_parts = [
        f"{draft_model.config.num_hidden_layers} layers",
        f"block_size={draft_model.block_size}",
    ]

    mask_token_id = getattr(draft_model.config, "mask_token_id", None)
    if mask_token_id is None:
        mask_token_id = getattr(draft_model, "mask_token_id", None)
    if mask_token_id is not None:
        draft_model.mask_token_id = mask_token_id  # Ensure it's accessible
        info_parts.append(f"mask_token_id={mask_token_id}")
        logger.info(
            f"[DFlash] Found mask_token_id={mask_token_id} in checkpoint. "
            "Use this value for DFlashConfig.mask_token_id_override for best results."
        )

    logger.info(f"DFlash model loaded: {', '.join(info_parts)}")

    return draft_model


def create_dflash_accelerator(
    alpamayo_model: nn.Module,
    draft_model_name_or_path: str = "~/exp/dflash",
    config: DFlashConfig | None = None,
    dflash_path: str | Path | None = None,
    local_files_only: bool = False,
):
    device = next(alpamayo_model.parameters()).device
    dtype = next(alpamayo_model.parameters()).dtype

    draft_model = load_dflash_draft_model(
        draft_model_name_or_path,
        device=device,
        dtype=dtype,
        dflash_path=dflash_path,
        local_files_only=local_files_only,
    )

    if config is None:
        config = DFlashConfig()

    if config.mask_token_id_override is None:
        draft_mask_id = getattr(draft_model, "mask_token_id", None)
        if draft_mask_id is None:
            draft_mask_id = getattr(draft_model.config, "mask_token_id", None)
        if draft_mask_id is not None:
            config.mask_token_id_override = draft_mask_id
            logger.info(f"[DFlash] Auto-configured mask_token_id_override={draft_mask_id} from draft model")

    if config.traj_token_offset is None and hasattr(alpamayo_model, "config"):
        alpamayo_cfg = alpamayo_model.config
        if hasattr(alpamayo_cfg, "traj_token_start_idx"):
            config.traj_token_offset = alpamayo_cfg.traj_token_start_idx
            logger.info(f"[DFlash] Auto-configured traj_token_offset={config.traj_token_offset}")
        if hasattr(alpamayo_cfg, "traj_vocab_size"):
            config.traj_vocab_size = alpamayo_cfg.traj_vocab_size
            logger.info(f"[DFlash] Auto-configured traj_vocab_size={config.traj_vocab_size}")

    accelerator = DFlashAlpamayoAccelerator(
        draft_model=draft_model,
        target_vlm=alpamayo_model.vlm,
        tokenizer=alpamayo_model.tokenizer,
        config=config,
    )

    draft_path = Path(draft_model_name_or_path)
    mask_emb_file = draft_path / "mask_embedding.pt"

    if mask_emb_file.exists():
        logger.info(f"[DFlash] Loading exact mask embedding from {mask_emb_file}")
        mask_emb = torch.load(mask_emb_file, map_location=device)

        mask_emb = mask_emb.to(dtype=alpamayo_model.vlm.get_input_embeddings().weight.dtype)

        with torch.no_grad():
            alpamayo_model.vlm.get_input_embeddings().weight[accelerator.mask_token_id] = mask_emb

        logger.info(f"[DFlash] Loaded exact mask embedding for token ID {accelerator.mask_token_id}")
    else:
        logger.warning(
            f"[DFlash] No mask_embedding.pt found in {draft_path}. "
            "Using vocabulary mean initialization (may cause train-inference mismatch)."
        )

    return accelerator


def setup_dflash_for_model(
    model: nn.Module,
    draft_model_name_or_path: str,
    dflash_path: str | Path | None = None,
    local_files_only: bool = False,
):
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    draft_model = load_dflash_draft_model(
        draft_model_name_or_path,
        device=device,
        dtype=dtype,
        dflash_path=dflash_path,
        local_files_only=local_files_only,
    )

    mask_token_id = getattr(draft_model, "mask_token_id", None)
    if mask_token_id is None:
        mask_token_id = getattr(draft_model.config, "mask_token_id", None)

    if mask_token_id is not None:
        vocab_size = model.vlm.get_input_embeddings().weight.shape[0]
        if mask_token_id == vocab_size:
            logger.info(f"[DFlash] Resizing embeddings from {vocab_size} to {vocab_size + 1} for mask token")
            model.vlm.resize_token_embeddings(vocab_size + 1)
        elif mask_token_id > vocab_size:
            raise ValueError(
                f"mask_token_id={mask_token_id} is out of vocabulary range ({vocab_size})."
            )

    model.setup_dflash(
        draft_model=draft_model,
        mask_token_id=mask_token_id,
    )

    draft_path = Path(draft_model_name_or_path)
    mask_emb_file = draft_path / "mask_embedding.pt"

    if mask_emb_file.exists():
        logger.info(f"[DFlash] Loading exact mask embedding from {mask_emb_file}")
        mask_emb = torch.load(mask_emb_file, map_location=device)
        mask_emb = mask_emb.to(dtype=model.vlm.get_input_embeddings().weight.dtype)
        with torch.no_grad():
            model.vlm.get_input_embeddings().weight[mask_token_id] = mask_emb
        logger.info(f"[DFlash] Loaded exact mask embedding for token ID {mask_token_id}")
    elif mask_token_id is not None:
        logger.info(f"[DFlash] Initializing mask token {mask_token_id} embedding to vocabulary mean")
        input_embeddings = model.vlm.get_input_embeddings()
        with torch.no_grad():
            mean_embedding = input_embeddings.weight[:-1].mean(dim=0)
            input_embeddings.weight[mask_token_id] = mean_embedding

    return model
