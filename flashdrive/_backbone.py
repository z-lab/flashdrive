"""FlashDrive replacements for the Qwen3-VL backbone runtime.

Drop-in patched vision/text modules applied by ``patch_backbone`` (streaming
RoPE + attention mask, fuse-aware projections, DFlash hidden-state capture,
fullgraph-compilable), and the ``StaticCache`` shared by every FlashDrive
rollout. A torch 2.9 Conv3D -> Linear patch-embed fix is applied globally at
import time (see the bottom of the module).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.cache_utils as cache_utils
import transformers.models.qwen3_vl.modeling_qwen3_vl as qwen3vl
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    apply_rotary_pos_emb_vision,
    rotate_half,
)
from transformers.utils import is_torchdynamo_compiling


class StaticLayer(cache_utils.CacheLayerMixin):
    def __init__(self, max_cache_len, max_batch_size=1):
        super().__init__()
        self.max_cache_len = max_cache_len
        self._max_batch_size = max_batch_size

    def lazy_initialization(self, key_states, value_states):
        # Use pre-configured max_batch_size (allows pre-allocating for multi-sample decode)
        self.max_batch_size = max(self._max_batch_size, key_states.shape[0])
        num_heads = key_states.shape[1]

        self.keys = torch.zeros(
            (self.max_batch_size, num_heads, self.max_cache_len, key_states.shape[-1]),
            dtype=key_states.dtype,
            device=key_states.device,
        )
        self.values = torch.zeros(
            (self.max_batch_size, num_heads, self.max_cache_len, value_states.shape[-1]),
            dtype=value_states.dtype,
            device=value_states.device,
        )
        # Note: `mark_static_address` is used to tag the cache as a fixed data pointer, preventing compiled graph
        # breaks when updating the cache. However, it is not supported when tracing the graph, so we skip it in this case.
        # As prefill should never be compiled, this is not an issue and it will still be run (except when users compile
        # prefill explicitly, but this should be avoided!)
        if not is_torchdynamo_compiling():
            torch._dynamo.mark_static_address(self.keys)
            torch._dynamo.mark_static_address(self.values)

        self.is_initialized = True

    def expand_batch(self):
        """Copy batch 0's KV to all other batch slots.

        Call this after prefill (batch=1) and before multi-sample decode,
        so all samples start with the same prompt KV.
        """
        if self.max_batch_size > 1 and self.is_initialized:
            self.keys[1:].copy_(self.keys[:1].expand(self.max_batch_size - 1, -1, -1, -1))
            self.values[1:].copy_(self.values[:1].expand(self.max_batch_size - 1, -1, -1, -1))

    def update(self, key_states, value_states, cache_kwargs=None):
        """Update the caches in place and return the incoming batch's slots.

        The source batch may be smaller than the cache's (the batch=1 prefill
        writing into a multi-sample cache); writes and reads always cover the
        leading ``src_batch`` slots, which is the full cache during decode.
        """
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        cache_position = cache_kwargs["cache_position"]
        batch = key_states.shape[0]
        self.keys[:batch].index_copy_(2, cache_position, key_states)
        self.values[:batch].index_copy_(2, cache_position, value_states)
        return self.keys[:batch], self.values[:batch]

    def get_mask_sizes(self, cache_position: torch.Tensor) -> tuple[int, int]:
        """Return the (kv_length, kv_offset) used to build the attention mask."""
        return self.max_cache_len, 0

    def get_seq_length(self) -> int:
        """Returns the sequence length of the cached states."""
        return int(self.keys[0, 0].any(dim=-1).sum()) if self.is_initialized else 0

    def get_max_cache_shape(self) -> int:
        """Return the maximum cache shape of the cache"""
        return self.max_cache_len


class StaticCache(cache_utils.Cache):
    def __init__(self, config, max_cache_len, max_batch_size=1):
        config = config.get_text_config(decoder=True)
        super().__init__(
            layers=[
                StaticLayer(max_cache_len=max_cache_len, max_batch_size=max_batch_size)
                for _ in range(config.num_hidden_layers)
            ]
        )

    def expand_batch(self):
        """Copy batch 0's KV to all batch slots. Call before multi-sample decode."""
        for layer in self.layers:
            layer.expand_batch()


class Qwen3VLVisionPatchEmbed(qwen3vl.Qwen3VLVisionPatchEmbed):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.in_features = config.in_channels * config.temporal_patch_size * config.patch_size**2
        self.proj = nn.Linear(self.in_features, config.hidden_size, bias=True)

        # Hook to convert Conv3d weights [out, in, t, h, w] -> Linear [out, in*t*h*w]
        def convert_conv3d_weights(state_dict, prefix, *args):
            weight_key = prefix + "weight"
            if weight_key in state_dict and state_dict[weight_key].ndim == 5:
                state_dict[weight_key] = state_dict[weight_key].flatten(1).contiguous()

        self.proj._register_load_state_dict_pre_hook(convert_conv3d_weights, with_module=False)

    def forward(self, hidden_states):
        return self.proj(hidden_states.reshape(-1, self.in_features))


class Qwen3VLVisionAttention(qwen3vl.Qwen3VLVisionAttention):
    def forward(
        self,
        hidden_states,
        cu_seqlens,
        position_embeddings,
        **kwargs,
    ):
        seq_len = hidden_states.shape[0]

        if not hasattr(self, "_num_chunks"):
            self._num_chunks = cu_seqlens.numel() - 1

        qkv = self.qkv(hidden_states).reshape(seq_len, 3, self.num_heads, -1)
        query, key, value = qkv.permute(1, 0, 2, 3).unbind(0)

        query, key = apply_rotary_pos_emb_vision(query, key, *position_embeddings)

        chunk_size = seq_len // self._num_chunks
        query = query.reshape(self._num_chunks, chunk_size, self.num_heads, -1).transpose(1, 2)
        key = key.reshape(self._num_chunks, chunk_size, self.num_heads, -1).transpose(1, 2)
        value = value.reshape(self._num_chunks, chunk_size, self.num_heads, -1).transpose(1, 2)

        output = F.scaled_dot_product_attention(query, key, value, scale=self.scaling)
        output = self.proj(output.transpose(1, 2).reshape(seq_len, -1))

        return output


class Qwen3VLVisionModel(qwen3vl.Qwen3VLVisionModel):
    def reset_shape_caches(self):
        """Drop the shape-specific forward caches (call when the frame count changes)."""
        for attr in ("_cached_pos_embeds", "_cached_position_embeddings", "_cached_cu_seqlens"):
            if hasattr(self, attr):
                delattr(self, attr)
        for block in self.blocks:
            if hasattr(block.attn, "_num_chunks"):
                del block.attn._num_chunks

    def _init_caches(self, hidden_states, grid_thw):
        seq_len = hidden_states.size(0)

        self._cached_pos_embeds = self.fast_pos_embed_interpolate(grid_thw)

        rotary_emb = self.rot_pos_emb(grid_thw).reshape(seq_len, -1)
        rotary_emb = torch.cat((rotary_emb, rotary_emb), dim=-1)
        self._cached_position_embeddings = (rotary_emb.cos(), rotary_emb.sin())

        cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0])
        cu_seqlens = cu_seqlens.cumsum(dim=0, dtype=torch.int32)
        self._cached_cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

    def forward(self, hidden_states, grid_thw, **kwargs):
        hidden_states = self.patch_embed(hidden_states)

        if not hasattr(self, "_cached_pos_embeds"):
            self._init_caches(hidden_states, grid_thw)

        hidden_states = (hidden_states + self._cached_pos_embeds).reshape(hidden_states.size(0), -1)

        deepstack_features = []
        for layer_idx, block in enumerate(self.blocks):
            hidden_states = block(
                hidden_states,
                cu_seqlens=self._cached_cu_seqlens,
                position_embeddings=self._cached_position_embeddings,
            )
            if layer_idx in self.deepstack_visual_indexes:
                merger_idx = self.deepstack_visual_indexes.index(layer_idx)
                deepstack_features.append(self.deepstack_merger_list[merger_idx](hidden_states))
        return self.merger(hidden_states), deepstack_features


def apply_mrope_emb_single(tensor, cos, sin):
    """Applies Rotary Position Embedding to a single tensor."""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (tensor * cos) + (rotate_half(tensor) * sin)


class Qwen3VLTextAttention(qwen3vl.Qwen3VLTextAttention):
    """Patched Qwen3VL text attention: streaming RoPE + optional fused QKV projection.

    Keys/values are cached un-roped; RoPE is applied per-query against the cached
    (padded) position table, which is what lets the streaming KV shift work.
    """

    # Class default; setup_expert_fusion sets the instance attribute to True.
    fuse_qkv = False

    def forward(
        self,
        hidden_states=None,
        position_embeddings=None,
        attention_mask=None,
        past_key_values=None,
        cache_position=None,
        **kwargs,
    ):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        if self.fuse_qkv:
            query_states, key_states, value_states = self.qkv_proj(hidden_states)
        else:
            query_states = self.q_proj(hidden_states)
            key_states = self.k_proj(hidden_states)
            value_states = self.v_proj(hidden_states)
        query_states = self.q_norm(query_states.reshape(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(key_states.reshape(hidden_shape)).transpose(1, 2)
        value_states = value_states.reshape(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        cos_q, sin_q = cos[:, cache_position, :], sin[:, cache_position, :]

        # Store the un-roped keys and values in cache
        if past_key_values is not None:
            cache_kwargs = {"cache_position": cache_position}
            key_states, value_states = past_key_values.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )

        query_states = apply_mrope_emb_single(query_states, cos_q, sin_q)
        key_states = apply_mrope_emb_single(key_states, cos, sin)

        attn_output, attn_weights = sdpa_attention_forward(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class Qwen3VLTextMLP(qwen3vl.Qwen3VLTextMLP):
    """Qwen3VL text MLP with optional fused gate/up projection."""

    # Class default; setup_expert_fusion sets the instance attribute to True.
    fuse_gate_up = False

    def forward(self, x):
        if self.fuse_gate_up:
            gate, up = self.gate_up_proj(x)
        else:
            gate = self.gate_proj(x)
            up = self.up_proj(x)
        return self.down_proj(self.act_fn(gate) * up)


class Qwen3VLTextModel(qwen3vl.Qwen3VLTextModel):
    def reset_shape_caches(self):
        """Drop the shape-specific forward caches (call when the frame count changes)."""
        if hasattr(self, "_cached_deepstack_indices"):
            del self._cached_deepstack_indices

    def set_capture_layer_ids(self, layer_ids: list[int]):
        """Configure which layer hidden states to return in ``hidden_states``.

        torch.compile-friendly: the set is a constant determined before
        compilation, so ``layer_idx in set`` traces as static control flow.
        """
        self._capture_layer_ids = set(layer_ids)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        cache_position=None,
        visual_pos_masks=None,
        deepstack_visual_embeds=None,
        streaming_attention_mask=None,
        **kwargs,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        position_ids = position_ids[0]

        if inputs_embeds.shape[1] > 1:  # prefill, attention handles decode by default
            if streaming_attention_mask is not None:
                attention_mask = streaming_attention_mask
            else:
                attention_mask = create_causal_mask(
                    config=self.config,
                    input_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    cache_position=cache_position,
                    past_key_values=past_key_values,
                    position_ids=position_ids,
                )

        if deepstack_visual_embeds is not None and not hasattr(self, "_cached_deepstack_indices"):
            self._cached_deepstack_indices = visual_pos_masks.flatten().nonzero(as_tuple=True)[0]

        hidden_states = inputs_embeds
        captured: list[torch.Tensor] = []
        capture_ids = getattr(self, "_capture_layer_ids", ())
        for layer_idx, decoder_layer in enumerate(self.layers):
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )
            # Capture specific layers for DFlash draft context (compile-friendly)
            if layer_idx in capture_ids:
                captured.append(hidden_states)
            if deepstack_visual_embeds is not None and layer_idx < len(deepstack_visual_embeds):
                flat_hidden = hidden_states.view(-1, hidden_states.shape[-1])
                flat_hidden.index_add_(
                    0, self._cached_deepstack_indices, deepstack_visual_embeds[layer_idx]
                )

        return BaseModelOutputWithPast(
            last_hidden_state=self.norm(hidden_states),
            past_key_values=past_key_values,
            hidden_states=tuple(captured) if captured else None,
        )


# Each patched class shares its HF counterpart's name, so the swap table derives
# from the classes themselves.
_PATCHED_CLASSES = {
    cls.__name__: cls
    for cls in (
        Qwen3VLVisionModel,
        Qwen3VLVisionAttention,
        Qwen3VLTextModel,
        Qwen3VLTextAttention,
        Qwen3VLTextMLP,
    )
}


def patch_backbone(model: nn.Module) -> None:
    """Swap the Qwen3-VL modules for their FlashDrive replacements.

    The patched forwards carry the streaming attention-mask / RoPE path, the
    fuse-aware projections, and the DFlash hidden-state capture, and are
    fullgraph-compilable. Every patched class is a drop-in subclass of the module
    it replaces (same parameters and buffers, overridden behaviour only), so
    patching is a pure in-place ``__class__`` reassignment: no weight copies, no
    device moves, and idempotent by construction.
    """
    for module in model.modules():
        patched = _PATCHED_CLASSES.get(type(module).__name__)
        if patched is not None and type(module) is not patched:
            module.__class__ = patched


# Apply at import time: replace Conv3d-based patch_embed with Linear version globally.
# With torch==2.9 and Blackwell architecture, the Conv3d-based patch_embed is extremely slow, so we replace it with the Linear version.
qwen3vl.Qwen3VLVisionPatchEmbed = Qwen3VLVisionPatchEmbed
