"""DFlash speculative-decoding patch for FlashDrive.

`DFlashMixin` isolates draft-model speculative decoding: draft model setup, the
compiled prefill/verify/draft/traj-forward primitives, the speculative decode loop,
and the `_dflash_generate` phase that `sample_trajectories_streaming`
dispatches to. This module also defines the small Qwen3-based draft network
(`DFlashDraftModel`). It runs on the streaming cache lifecycle provided by
`StreamingMixin` and `FlashDriveBaseMixin`.
"""

import logging
from pathlib import Path
from typing import Callable, NamedTuple, Optional

import torch
from alpamayo1_5.models.token_utils import to_special_token
from torch import nn
from transformers.cache_utils import Cache
from transformers.models.qwen3.modeling_qwen3 import (
    ALL_ATTENTION_FUNCTIONS,
    FlashAttentionKwargs,
    GradientCheckpointingLayer,
    Qwen3Config,
    Qwen3MLP,
    Qwen3PreTrainedModel,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
    eager_attention_forward,
    rotate_half,
)
from typing_extensions import Unpack

logger = logging.getLogger(__name__)


class _TrajectoryTokenMask(NamedTuple):
    """Trajectory-token span that `sample_tokens` masks out (the CoT is text-only)."""

    traj_token_offset: int
    traj_vocab_size: int


def sample_tokens(
    logits: torch.Tensor,
    traj_mask: _TrajectoryTokenMask,
    temperature: float,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Decode tokens with the trajectory-token span masked to -inf.

    Greedy at ``temperature=0``; otherwise nucleus sampling from the
    temperature-scaled distribution, matching the stock baseline's decoding
    (temperature scale, then top-p filter, then sample).
    """
    offset, size = traj_mask.traj_token_offset, traj_mask.traj_vocab_size
    logits[:, :, offset : offset + size] = float("-inf")
    if temperature <= 0:
        return torch.argmax(logits, dim=-1)
    batch_size, seq_len, vocab_size = logits.shape
    probs = torch.softmax(logits.view(-1, vocab_size) / temperature, dim=-1)
    if top_p < 1.0:
        sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
        # Drop tokens outside the nucleus: those whose preceding cumulative mass
        # already exceeds top_p (the top-1 token is always kept).
        outside = (sorted_probs.cumsum(dim=-1) - sorted_probs) > top_p
        sorted_probs[outside] = 0.0
        probs = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_probs)
    return torch.multinomial(probs, num_samples=1).view(batch_size, seq_len)


def apply_rotary_pos_emb(q, k, cos, sin):
    """RoPE where q covers only the tail positions of the (context + noise) k span."""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_len = q.size(-2)
    q_embed = (q * cos[..., -q_len:, :]) + (rotate_half(q) * sin[..., -q_len:, :])
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class Qwen3DFlashAttention(nn.Module):
    """Draft-model attention: the noise block attends to itself + the target context."""

    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(
            config, "head_dim", config.hidden_size // config.num_attention_heads
        )
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = False
        self.q_proj = nn.Linear(
            config.hidden_size,
            config.num_attention_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.sliding_window = (
            config.sliding_window if config.layer_types[layer_idx] == "sliding_attention" else None
        )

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
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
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
            [
                Qwen3DFlashDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.target_layer_ids = config.target_layer_ids
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config)
        self.fc = nn.Linear(
            len(self.target_layer_ids) * config.hidden_size, config.hidden_size, bias=False
        )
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
    draft_model_name_or_path: str,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> DFlashDraftModel:
    """Load a DFlash draft checkpoint; its config must define ``mask_token_id``."""
    logger.info(f"Loading DFlash draft model from {draft_model_name_or_path}")

    draft_model = (
        DFlashDraftModel.from_pretrained(draft_model_name_or_path, dtype=dtype).to(device).eval()
    )
    if getattr(draft_model.config, "mask_token_id", None) is None:
        raise ValueError(f"{draft_model_name_or_path!r} config defines no mask_token_id.")

    logger.info(
        f"DFlash model loaded: {draft_model.config.num_hidden_layers} layers, "
        f"block_size={draft_model.block_size}, mask_token_id={draft_model.config.mask_token_id}"
    )
    return draft_model


def setup_dflash_for_model(model: nn.Module, draft_model_name_or_path: str) -> nn.Module:
    """Load the draft model and wire DFlash speculative decoding onto ``model``."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    draft_model = load_dflash_draft_model(draft_model_name_or_path, device=device, dtype=dtype)
    mask_token_id = draft_model.config.mask_token_id

    # The mask token sits one past the target's vocabulary; grow the embedding table.
    vocab_size = model.vlm.get_input_embeddings().weight.shape[0]
    if mask_token_id == vocab_size:
        logger.info(f"[DFlash] Resizing embeddings from {vocab_size} to {vocab_size + 1}")
        model.vlm.resize_token_embeddings(vocab_size + 1)
    elif mask_token_id > vocab_size:
        raise ValueError(f"mask_token_id={mask_token_id} is out of vocabulary range ({vocab_size}).")

    model.setup_dflash(draft_model, mask_token_id)

    # The draft checkpoint ships the exact mask-token embedding it was trained with;
    # load it into the target's embedding table (from a local dir or the hub).
    mask_emb_file = Path(draft_model_name_or_path) / "mask_embedding.pt"
    if not mask_emb_file.exists():
        from huggingface_hub import hf_hub_download

        mask_emb_file = Path(hf_hub_download(draft_model_name_or_path, "mask_embedding.pt"))
    logger.info(f"[DFlash] Loading mask embedding from {mask_emb_file}")
    mask_emb = torch.load(mask_emb_file, map_location=device, weights_only=True)
    embeddings = model.vlm.get_input_embeddings()
    with torch.no_grad():
        embeddings.weight[mask_token_id] = mask_emb.to(dtype=embeddings.weight.dtype)

    return model


class DFlashMixin:
    """FlashDrive draft-model speculative decoding behaviour."""

    # =========================== Setup ===========================

    def setup_dflash(self, draft_model: torch.nn.Module, mask_token_id: int):
        """Attach the draft model; block size / context / capture layers come from it."""
        self._draft_model = draft_model
        self._dflash_block_size = draft_model.block_size
        self._dflash_context_len = draft_model.context_len
        self._dflash_mask_token_id = mask_token_id

        self._dflash_traj_mask = _TrajectoryTokenMask(
            traj_token_offset=self.config.traj_token_start_idx,
            traj_vocab_size=self.config.traj_vocab_size,
        )
        self._dflash_stop_token_id = self.tokenizer.convert_tokens_to_ids(
            to_special_token("cot_end")
        )

        # The (patched) text model captures the draft's context layers during forward.
        self.vlm.model.language_model.set_capture_layer_ids(draft_model.target_layer_ids)

        logger.info(
            f"DFlash configured: block_size={self._dflash_block_size}, "
            f"context_len={self._dflash_context_len}, "
            f"target_layers={draft_model.target_layer_ids}, "
            f"mask_token_id={self._dflash_mask_token_id}"
        )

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
        def make_fn(b):
            def dflash_prefill_fn():
                output = self.vlm.model.language_model(
                    inputs_embeds=b["inputs_embeds"],
                    position_ids=b["position_ids"],
                    past_key_values=self._past_key_values,
                    cache_position=b["cache_position"],
                    visual_pos_masks=b["visual_pos_masks"],
                    deepstack_visual_embeds=b["deepstack_embeds"],
                    streaming_attention_mask=b["streaming_mask"],
                    use_cache=True,
                )
                logits = self.vlm.lm_head(output.last_hidden_state[:, -1])
                context = torch.cat(output.hidden_states, dim=-1)[:, -self._dflash_context_len :, :]
                return logits, context

            return dflash_prefill_fn

        return self._compiled_step(
            "dflash_prefill",
            {
                "inputs_embeds": inputs_embeds,
                "position_ids": position_ids,
                "cache_position": cache_position,
                "visual_pos_masks": visual_pos_masks,
                "deepstack_embeds": deepstack_image_embeds,
                "streaming_mask": streaming_attention_mask,
            },
            make_fn,
        )

    def _dflash_verify(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cache_position: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        def make_fn(b):
            def verify_fn():
                output = self.vlm.model.language_model(
                    input_ids=b["input_ids"],
                    position_ids=b["position_ids"],
                    past_key_values=self._past_key_values,
                    cache_position=b["cache_position"],
                    use_cache=True,
                )
                logits = self.vlm.lm_head(output.last_hidden_state)
                context = torch.cat(output.hidden_states, dim=-1)
                return logits, context

            return verify_fn

        return self._compiled_step(
            "dflash_verify",
            {
                "input_ids": input_ids,
                "position_ids": position_ids,
                "cache_position": cache_position,
            },
            make_fn,
        )

    def _dflash_draft(
        self,
        block_output_ids: torch.Tensor,
        target_context: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        def make_fn(b):
            def draft_fn():
                noise = self.vlm.model.language_model.embed_tokens(b["block_ids"])
                hidden = self._draft_model(
                    target_hidden=b["target_context"],
                    noise_embedding=noise,
                    position_ids=b["position_ids"],
                    past_key_values=None,
                    use_cache=False,
                    is_causal=False,
                )
                return self.vlm.lm_head(hidden[:, 1:, :])

            return draft_fn

        return self._compiled_step(
            "dflash_draft",
            {
                "block_ids": block_output_ids,
                "target_context": target_context,
                "position_ids": position_ids,
            },
            make_fn,
        )

    def _dflash_traj_forward(
        self,
        traj_token_id: torch.Tensor,
        position_ids: torch.Tensor,
        cache_position: torch.Tensor,
    ) -> None:
        def make_fn(b):
            def traj_fwd_fn():
                self.vlm.model.language_model(
                    input_ids=b["input_ids"],
                    position_ids=b["position_ids"],
                    past_key_values=self._past_key_values,
                    cache_position=b["cache_position"],
                    use_cache=True,
                )

            return traj_fwd_fn

        self._compiled_step(
            "dflash_traj_forward",
            {
                "input_ids": traj_token_id,
                "position_ids": position_ids,
                "cache_position": cache_position,
            },
            make_fn,
        )

    # =========================== Speculative decode loop ===========================

    def _dflash_decode_loop(
        self,
        output_ids: torch.Tensor,
        num_input_tokens: int,
        target_hidden: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> tuple[torch.Tensor, int]:
        device = output_ids.device
        bsz = output_ids.shape[0]
        block_size = self._dflash_block_size
        context_len = self._dflash_context_len
        stop_token_id = self._dflash_stop_token_id
        position_ids = self._cached_position_ids
        max_length = num_input_tokens + max_new_tokens

        # The draft always sees positions [0, context_len + block_size) — it has no cache.
        draft_position_ids = (
            torch.arange(0, context_len + block_size, device=device).unsqueeze(0).expand(bsz, -1)
        )

        start = num_input_tokens  # First known token is at output_ids[:, num_input_tokens]
        current_seq_len = num_input_tokens
        target_hidden = target_hidden.clone()  # Detach from CUDA graph output

        while start < max_length:
            block_output_ids = output_ids[:, start : start + block_size].clone()

            draft_logits = self._dflash_draft(
                block_output_ids,
                target_hidden,
                draft_position_ids,
            )

            # The draft always proposes greedily: emitted tokens are always the
            # (sampled) posterior's — accepted positions are where draft == posterior
            # and the bonus token is the posterior — so the draft's decoding only
            # affects the acceptance rate, and greedy maximises it.
            block_output_ids[:, 1:] = sample_tokens(draft_logits, self._dflash_traj_mask, 0.0)

            verify_cache_position = torch.arange(
                current_seq_len, current_seq_len + block_size, device=device
            )
            verify_logits, verify_context = self._dflash_verify(
                block_output_ids,
                position_ids,
                verify_cache_position,
            )

            posterior = sample_tokens(verify_logits, self._dflash_traj_mask, temperature, top_p)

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

            accepted_tokens = output_ids[0, start : start + acceptance_length + 2]
            is_stop = accepted_tokens == stop_token_id
            if is_stop.any():
                stop_position = is_stop.nonzero(as_tuple=True)[0][0].item()
                hit_stop = True
                tokens_to_advance = stop_position
                if stop_position < acceptance_length + 1:
                    output_ids[:, start + stop_position + 1 :] = self._dflash_mask_token_id
            elif posterior[0, acceptance_length].item() == period_token_id:
                hit_stop = True
                stop_position = acceptance_length + 1
                # The period ends the CoT without an explicit <cot_end>; write one so
                # the emitted sequence matches a natural stop. Without it, the CoC
                # extraction (which requires a complete <cot_start>..<cot_end> span)
                # returns an empty string even though the reasoning was generated.
                output_ids[:, start + acceptance_length + 2] = stop_token_id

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
                target_hidden = torch.cat(
                    [
                        target_hidden[:, n_accepted:, :],
                        accepted_hidden,
                    ],
                    dim=1,
                )
            assert target_hidden.shape[1] == context_len, (
                "Target hidden state should have context_len tokens."
            )

        output_ids = output_ids[:, :max_length]
        mask = output_ids[0] != self._dflash_mask_token_id
        output_ids = output_ids[:, mask]

        # Truncate everything after the first stop token in the generated span.
        stop_indices = (output_ids[0, num_input_tokens:] == stop_token_id).nonzero(as_tuple=True)[0]
        if stop_indices.numel() > 0:
            output_ids = output_ids[:, : num_input_tokens + stop_indices[0] + 1]

        return output_ids, current_seq_len

    # =========================== DFlash generate phase ===========================

    def _dflash_generate(
        self,
        *,
        input_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
        visual_pos_masks: torch.Tensor,
        deepstack_image_embeds: list[torch.Tensor],
        cache_position: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> torch.Tensor:
        """Streaming prefill + speculative decode until ``<cot_end>``.

        Returns the full token sequence (window input + generated CoT + the
        trajectory-start token); the shared action-expert tail runs in the driver.
        """
        device = input_ids.device
        batch_size = input_ids.shape[0]
        block_size = self._dflash_block_size

        logits, target_hidden = self._dflash_prefill(
            inputs_embeds=inputs_embeds,
            position_ids=self._cached_position_ids,
            cache_position=cache_position,
            visual_pos_masks=visual_pos_masks,
            deepstack_image_embeds=deepstack_image_embeds,
            streaming_attention_mask=self._ensure_streaming_attention_mask(
                cache_position, device
            ),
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

        # Forbid <cot_end> as the first generated token: a zero-token CoC is never
        # valid, and greedy decoding otherwise collapses to one on Alpamayo R1.
        first_logits = logits.unsqueeze(1)
        first_logits[:, :, self._dflash_stop_token_id] = float("-inf")
        first_token = sample_tokens(first_logits, self._dflash_traj_mask, temperature, top_p)
        dflash_output_ids[:, num_input_tokens : num_input_tokens + 1] = first_token

        dflash_output_ids, cur_seq_len = self._dflash_decode_loop(
            output_ids=dflash_output_ids,
            num_input_tokens=num_input_tokens,
            target_hidden=target_hidden,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

        # Feed the trajectory-start token through the target so its KV is cached
        # before the action expert runs.
        traj_token = torch.tensor([[self.traj_start_token_id]], device=device)
        traj_cache_position = torch.tensor([cur_seq_len], device=device, dtype=torch.long)
        self._dflash_traj_forward(traj_token, self._cached_position_ids, traj_cache_position)

        generated_tokens = dflash_output_ids[:, num_input_tokens:]
        return torch.cat([input_ids, generated_tokens, traj_token], dim=-1)


__all__ = [
    "DFlashMixin",
    "setup_dflash_for_model",
]
