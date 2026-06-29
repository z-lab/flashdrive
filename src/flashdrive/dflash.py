"""DFlash speculative-decoding patch for FlashDrive.

`DFlashMixin` isolates draft-model speculative decoding: draft model setup, the
compiled prefill/verify/draft/traj-forward primitives, the speculative decode loop,
and the `_dflash_generate` phase that the shared `_rollout` driver dispatches to when
``dflash=True``. This module also defines the small Qwen3-based draft network
(`DFlashDraftModel`). It works for both the streaming and non-streaming cache
lifecycles (provided by `StreamingMixin` and `FlashDriveBaseMixin`).
"""

import logging
import sys
from pathlib import Path
from typing import Any, Callable, Optional

import torch
from torch import nn
from typing_extensions import Tuple, Unpack
from transformers.cache_utils import Cache
from transformers.generation.logits_process import LogitsProcessor
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
    Qwen3Config,
    Qwen3PreTrainedModel,
    Qwen3MLP,
    GradientCheckpointingLayer,
    FlashAttentionKwargs,
    rotate_half,
    eager_attention_forward,
    ALL_ATTENTION_FUNCTIONS,
)
from alpamayo1_5.models.token_utils import replace_padding_after_eos, to_special_token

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


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_len = q.size(-2)
    q_embed = (q * cos[..., -q_len:, :]) + (rotate_half(q) * sin[..., -q_len:, :])
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class Qwen3DFlashAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = False
        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.sliding_window = config.sliding_window if config.layer_types[layer_idx] == "sliding_attention" else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_hidden: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, q_len = hidden_states.shape[:-1]
        ctx_len = target_hidden.shape[1]
        q = self.q_proj(hidden_states)
        q = q.view(bsz, q_len, -1, self.head_dim)
        q = self.q_norm(q).transpose(1, 2)
        k_ctx = self.k_proj(target_hidden)
        k_noise = self.k_proj(hidden_states)
        v_ctx = self.v_proj(target_hidden)
        v_noise = self.v_proj(hidden_states)
        k = torch.cat([k_ctx, k_noise], dim=1).view(bsz, ctx_len + q_len, -1, self.head_dim)
        v = torch.cat([v_ctx, v_noise], dim=1).view(bsz, ctx_len + q_len, -1, self.head_dim)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            k, v = past_key_values.update(k, v, self.layer_idx, cache_kwargs)
        attn_fn: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attn_fn = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
        attn_output, attn_weights = attn_fn(
            self,
            q,
            k,
            v,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )
        attn_output = attn_output.reshape(bsz, q_len, -1)
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

class Qwen3DFlashDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen3DFlashAttention(config=config, layer_idx=layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        target_hidden: Optional[torch.Tensor] = None,
        hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # necessary, but kept here for BC
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            target_hidden=target_hidden,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )[0]
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class DFlashDraftModel(Qwen3PreTrainedModel):
    config_class = Qwen3Config
    _no_split_modules = ["Qwen3DFlashDecoderLayer"]
    def __init__(self, config) -> None:
        super().__init__(config)
        self.config = config
        self.layers = nn.ModuleList(
            [Qwen3DFlashDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        if hasattr(config, 'target_layer_ids') and config.target_layer_ids is not None:
            self.target_layer_ids = config.target_layer_ids
        else:
            self.target_layer_ids = build_target_layer_ids(config.num_target_layers, config.num_hidden_layers)
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config)
        self.fc = nn.Linear(len(self.target_layer_ids) * config.hidden_size, config.hidden_size, bias=False)
        self.hidden_norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.block_size = getattr(config, "block_size", 8)
        self.context_len = getattr(config, "context_len", 1)
        self.post_init()

    def forward(
        self,
        position_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        noise_embedding: Optional[torch.Tensor] = None,
        target_hidden: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        hidden_states = noise_embedding
        target_hidden = self.hidden_norm(self.fc(target_hidden))
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states=hidden_states,
                target_hidden=target_hidden,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        return self.norm(hidden_states)


def load_dflash_draft_model(
    draft_model_name_or_path: str = "z-lab/Alpamayo-R1-DFlash",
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


    logger.info(f"Loading DFlash draft model from {draft_model_name_or_path}")

    draft_model = DFlashDraftModel.from_pretrained(
        draft_model_name_or_path,
        trust_remote_code=True,
        dtype=dtype,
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


class DFlashMixin:
    """FlashDrive draft-model speculative decoding behaviour."""

    # =========================== Setup ===========================

    def setup_dflash(
        self,
        draft_model: torch.nn.Module,
        target_layer_ids: list[int] | None = None,
        mask_token_id: int | None = None,
        block_size: int = 8,
        context_len: int = 1,
    ):
        self._draft_model = draft_model
        self._dflash_block_size = getattr(draft_model, "block_size", block_size)
        self._dflash_context_len = getattr(draft_model, "context_len", context_len)
        logger.info(f"DFlash configured: block_size={self._dflash_block_size}, context_len={self._dflash_context_len}")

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

    # =========================== Compiled Functions ===========================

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
                context = torch.cat(output.hidden_states, dim=-1)[:, -self._dflash_context_len:, :]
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

        return self._dispatch_compiled(self._dflash_prefill_fn, "_compiled_dflash_prefill_fn")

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

        return self._dispatch_compiled(getattr(self, fn_attr), compiled_attr)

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

        return self._dispatch_compiled(self._dflash_draft_fn, "_compiled_dflash_draft_fn")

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

        self._dispatch_compiled(getattr(self, fn_attr), compiled_attr)

    # =========================== Speculative decode loop ===========================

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
    ) -> tuple[torch.Tensor, int]:
        device = output_ids.device
        bsz = output_ids.shape[0]
        block_size = self._dflash_block_size
        context_len = self._dflash_context_len
        max_length = num_input_tokens + max_new_tokens

        reset_position_ids = torch.arange(
            0, context_len + block_size, device=device
        ).unsqueeze(0).expand(bsz, -1)
        base_block_positions = torch.arange(0, block_size, device=device, dtype=torch.long)
        if rope_deltas is not None:
            rope_deltas_long = rope_deltas.to(dtype=torch.long, device=device)

        start = num_input_tokens  # First known token is at output_ids[:, num_input_tokens]
        current_seq_len = cur_seq_len
        target_hidden = target_hidden.clone()  # Detach from CUDA graph output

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

            _draft_hidden, draft_logits = self._dflash_draft(
                block_output_ids, target_hidden, reset_position_ids,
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

            if hit_stop:
                current_seq_len += min(stop_position + 1, block_size)
                self._crop_static_cache(current_seq_len)
                break

            current_seq_len += acceptance_length + 1
            if acceptance_length < block_size - 1:
                self._crop_static_cache(current_seq_len)

            context_len = target_hidden.shape[1]
            n_accepted = acceptance_length + 1
            accepted_hidden = verify_context[:, :n_accepted, :].clone()
            if n_accepted > context_len:
                # Accepted more tokens than context window — just take the last context_len
                target_hidden = accepted_hidden[:, -context_len:, :]
            else:
                target_hidden = torch.cat([
                    target_hidden[:, n_accepted:, :],
                    accepted_hidden,
                ], dim=1)
            assert target_hidden.shape[1] == context_len, "Target hidden state should have context_len tokens."

        output_ids = output_ids[:, :max_length]
        mask = output_ids[0] != self._dflash_mask_token_id
        output_ids = output_ids[:, mask]

        if stop_token_ids is not None:
            stop_token_ids_tensor = torch.tensor(stop_token_ids, device=device)
            generated_tokens = output_ids[0, num_input_tokens:]
            stop_indices = torch.isin(generated_tokens, stop_token_ids_tensor).nonzero(as_tuple=True)[0]
            if stop_indices.numel() > 0:
                output_ids = output_ids[:, : num_input_tokens + stop_indices[0] + 1]

        return output_ids, current_seq_len

    # =========================== DFlash generate phase ===========================

    def _dflash_generate(
        self,
        *,
        input_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
        image_mask: torch.Tensor,
        deepstack_image_embeds: list[torch.Tensor],
        cache_position: torch.Tensor,
        prefill_position_ids: torch.Tensor,
        prefill_streaming_mask: torch.Tensor | None,
        rope_deltas: torch.Tensor | None,
        seq_len: int,
        streaming: bool,
        mode: str,
        max_new_tokens: int,
        num_samples: int,
        num_traj_samples: int,
        num_traj_sets: int,
        batch_size: int,
        ego_history_xyz: torch.Tensor,
        ego_history_rot: torch.Tensor,
        diffusion_kwargs: dict[str, Any] | None,
        return_extra: bool,
        device: torch.device,
    ):
        """Speculative-decoding generate phase, dispatched from the shared `_rollout`."""
        block_size = self._dflash_block_size

        logits, target_hidden = self._dflash_prefill(
            inputs_embeds=inputs_embeds,
            position_ids=prefill_position_ids,
            cache_position=cache_position,
            visual_pos_masks=image_mask[..., 0],
            deepstack_image_embeds=deepstack_image_embeds,
            streaming_attention_mask=prefill_streaming_mask,
        )

        num_input_tokens = self.prefill_seq_length if streaming else seq_len
        max_length = num_input_tokens + max_new_tokens
        dflash_output_ids = torch.full(
            (batch_size, max_length + block_size),
            self._dflash_mask_token_id,
            dtype=torch.long,
            device=device,
        )
        if streaming:
            dflash_output_ids[:, :num_input_tokens] = self.tokenizer.pad_token_id
        else:
            dflash_output_ids[:, :seq_len] = input_ids

        first_token_logits = logits.unsqueeze(1)
        first_token = sample_tokens(first_token_logits, 0.0, self._dflash_logits_processor)
        dflash_output_ids[:, num_input_tokens : num_input_tokens + 1] = first_token

        cot_end_token_id = self.tokenizer.convert_tokens_to_ids(to_special_token("cot_end"))
        dflash_output_ids, cur_seq_len = self._dflash_decode_loop(
            output_ids=dflash_output_ids,
            num_input_tokens=num_input_tokens,
            cur_seq_len=num_input_tokens,
            target_hidden=target_hidden,
            rope_deltas=self._cached_rope_deltas if streaming else rope_deltas,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            stop_token_ids=[cot_end_token_id],
            full_position_ids=self._cached_position_ids if streaming else None,
            mode=mode,
        )

        traj_token = torch.tensor([[self.traj_start_token_id]], device=device)
        traj_cache_position = torch.tensor([cur_seq_len], device=device, dtype=torch.long)
        if streaming:
            traj_position_ids = self._cached_position_ids
        else:
            traj_position_ids = (
                torch.tensor([[[cur_seq_len]]], device=device, dtype=torch.long).expand(3, 1, 1)
                + rope_deltas.unsqueeze(-1)
            )
        self._dflash_traj_forward(traj_token, traj_position_ids, traj_cache_position, mode=mode)

        generated_tokens = dflash_output_ids[:, num_input_tokens:]
        output_ids = torch.cat([input_ids, generated_tokens, traj_token], dim=-1)

        output_ids = replace_padding_after_eos(
            token_ids=output_ids,
            eos_token_id=self.traj_start_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        traj_start_pos = self._find_traj_start_positions(output_ids)

        if num_samples > 1:
            self._past_key_values.expand_batch()

        if streaming:
            action_start_pos = self.prefill_seq_length + (traj_start_pos - seq_len) + 1
        else:
            action_start_pos = traj_start_pos + 1
        cur_pos = action_start_pos[0].item()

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
            extra_broadcast=True,
            device=device,
        )

        if streaming:
            self._update_past_key_values()

        return result


__all__ = [
    "DFlashMixin",
    "setup_dflash_for_model",
]
