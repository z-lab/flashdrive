import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.qwen3_vl.modeling_qwen3_vl as qwen3vl
import transformers.cache_utils as cache_utils
from transformers.utils import is_torchdynamo_compiling
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision
from transformers.models.qwen3_vl.modeling_qwen3_vl import rotate_half, apply_rotary_pos_emb
from transformers.integrations.sdpa_attention import sdpa_attention_forward
import logging

logger = logging.getLogger(__name__)


class StaticLayer(cache_utils.CacheLayerMixin):

    def __init__(self, max_cache_len, max_batch_size=1):
        super().__init__()
        self.max_cache_len = max_cache_len
        self._max_batch_size = max_batch_size

    def lazy_initialization(self, key_states, value_states):

        self.dtype, self.device = key_states.dtype, key_states.device
        # Use pre-configured max_batch_size (allows pre-allocating for multi-sample decode)
        self.max_batch_size = max(self._max_batch_size, key_states.shape[0])
        self.num_heads = key_states.shape[1]
        self.v_head_dim = value_states.shape[-1]
        self.k_head_dim = key_states.shape[-1]

        self.keys = torch.zeros(
            (self.max_batch_size, self.num_heads, self.max_cache_len, self.k_head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        self.values = torch.zeros(
            (self.max_batch_size, self.num_heads, self.max_cache_len, self.v_head_dim),
            dtype=self.dtype,
            device=self.device,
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

    def update(
        self,
        key_states,
        value_states,
        cache_kwargs=None,
    ):
        """
        Update the key and value caches in-place.

        Handles batch size mismatch:
          - src_batch < dst_batch (prefill batch=1 into multi-batch cache): write batch 0 only
          - src_batch == dst_batch (decode with num_samples): normal update
        """
        # Lazy initialization
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        cache_position = cache_kwargs.get("cache_position") if cache_kwargs is not None else None
        cache_position = (
            cache_position if cache_position is not None else torch.arange(key_states.shape[-2], device=self.device)
        )

        # Update the cache
        src_batch_size = key_states.shape[0]
        dst_batch_size = self.keys.shape[0]

        if src_batch_size < dst_batch_size:
            # Prefill (batch=1) writing into larger cache: only update batch 0
            self.keys[:src_batch_size].index_copy_(2, cache_position, key_states)
            self.values[:src_batch_size].index_copy_(2, cache_position, value_states)
            return self.keys[:src_batch_size], self.values[:src_batch_size]
        else:
            # Normal: src_batch == dst_batch (during multi-sample decode)
            self.keys.index_copy_(2, cache_position, key_states)
            self.values.index_copy_(2, cache_position, value_states)
            return self.keys, self.values

    def get_mask_sizes(self, cache_position: torch.Tensor) -> tuple[int, int]:
        """Return the length and offset of the cache, used to generate the attention mask"""
        kv_offset = 0
        kv_length = self.max_cache_len
        return kv_length, kv_offset

    def get_seq_length(self) -> int:
        """Returns the sequence length of the cached states."""
        return (self.keys[0, 0].any(dim=-1)).sum() if self.is_initialized else 0

    def get_max_cache_shape(self) -> int:
        """Return the maximum cache shape of the cache"""
        return self.max_cache_len


class StaticCache(cache_utils.Cache):
    def __init__(
        self,
        config,
        max_cache_len,
        max_batch_size=1,
        offloading=False,
        offload_only_non_sliding=True,
        **kwargs,
    ):
        config = config.get_text_config(decoder=True)
        layers = []
        for _ in range(config.num_hidden_layers):
            layer = StaticLayer(max_cache_len=max_cache_len, max_batch_size=max_batch_size)
            layers.append(layer)

        super().__init__(layers=layers, offloading=offloading, offload_only_non_sliding=offload_only_non_sliding)

    def expand_batch(self):
        """Copy batch 0's KV to all batch slots. Call before multi-sample decode."""
        for layer in self.layers:
            if layer.is_initialized:
                layer.expand_batch()


class Qwen3VLVisionPatchEmbed(qwen3vl.Qwen3VLVisionPatchEmbed):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.in_features = (
            config.in_channels * config.temporal_patch_size * config.patch_size**2
        )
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


class Qwen3VLVisionBlock(qwen3vl.Qwen3VLVisionBlock):
    def forward(
        self,
        hidden_states,
        cu_seqlens,
        rotary_pos_emb=None,
        position_embeddings=None,
        **kwargs,
    ): 
        attn_output = self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            rotary_pos_emb=rotary_pos_emb,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = hidden_states + attn_output
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class Qwen3VLVisionModel(qwen3vl.Qwen3VLVisionModel):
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
                position_embeddings=self._cached_position_embeddings
            )
            if layer_idx in self.deepstack_visual_indexes:
                merger_idx = self.deepstack_visual_indexes.index(layer_idx)
                deepstack_features.append(self.deepstack_merger_list[merger_idx](hidden_states))
        return self.merger(hidden_states), deepstack_features


def apply_mrope_emb_single(tensor, cos, sin, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to a single tensor."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    tensor_embed = (tensor * cos) + (rotate_half(tensor) * sin)
    return tensor_embed


class Qwen3VLTextAttention(qwen3vl.Qwen3VLTextAttention):
    """Patched Qwen3VL Text Attention (streaming vs non_streaming RoPE handling)."""

    def __init__(self, config, layer_idx, mode="streaming"):
        super().__init__(config, layer_idx)
        self.mode = mode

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

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings

        if self.mode == "streaming":
            cos_q, sin_q = cos[:, cache_position, :], sin[:, cache_position, :]
        
        if self.mode == "non_streaming":
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # Store the un-roped keys and values in cache
        if past_key_values is not None:
            cache_kwargs = {'cache_position': cache_position}
            key_states, value_states = past_key_values.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )

        if self.mode == "streaming":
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


class Qwen3VLTextModel(qwen3vl.Qwen3VLTextModel):

    def set_capture_layer_ids(self, layer_ids: list[int] | None):
        """Configure which layer hidden states to capture during forward.

        This is torch.compile-friendly because the set is a constant determined
        before compilation — the compiler traces ``if layer_idx in set`` as
        static control flow.

        Args:
            layer_ids: Layer indices whose hidden states should be returned in
                ``BaseModelOutputWithPast.hidden_states``.  Pass ``None`` to
                disable capturing.
        """
        if layer_ids:
            self._capture_layer_ids = layer_ids
            self._capture_layer_ids_set = set(layer_ids)  # O(1) lookup
        else:
            self._capture_layer_ids = None
            self._capture_layer_ids_set = set()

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
        _do_capture = hasattr(self, '_capture_layer_ids') and self._capture_layer_ids is not None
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
            if _do_capture and layer_idx in self._capture_layer_ids_set:
                captured.append(hidden_states)
            if deepstack_visual_embeds is not None and layer_idx < len(deepstack_visual_embeds):
                flat_hidden = hidden_states.view(-1, hidden_states.shape[-1])
                flat_hidden.index_add_(
                    0, self._cached_deepstack_indices, deepstack_visual_embeds[layer_idx]
                )

        # Store captured states on the model instance so they can be read
        # after a VLM-level forward (VLM wrapper doesn't propagate hidden_states).
        if captured:
            self._last_captured_hidden_states = tuple(captured)

        return BaseModelOutputWithPast(
            last_hidden_state=self.norm(hidden_states), past_key_values=past_key_values,
            hidden_states=tuple(captured) if captured else None,
        )

_PATCHED_CLASSES = {
    "Qwen3VLVisionModel": Qwen3VLVisionModel,
    "Qwen3VLVisionBlock": Qwen3VLVisionBlock,
    "Qwen3VLVisionAttention": Qwen3VLVisionAttention,
    "Qwen3VLTextModel": Qwen3VLTextModel,
    "Qwen3VLTextAttention": Qwen3VLTextAttention,
}


def _get_device_dtype(module: nn.Module) -> tuple[torch.device, torch.dtype]:
    param = next(module.parameters(), None)
    if param is None:
        return torch.device("cpu"), torch.float32
    return param.device, param.dtype


def _replace_module(
    model: nn.Module,
    module_path: str,
    old_module: nn.Module,
    new_class: type,
    mode: str = "streaming",
) -> None:
    *parent_parts, name = module_path.split(".")
    parent = model
    for part in parent_parts:
        parent = getattr(parent, part)

    config = getattr(old_module, "config", None) or getattr(parent, "config", None)
    device, dtype = _get_device_dtype(old_module)

    if new_class is Qwen3VLTextAttention:
        layer_idx = getattr(old_module, "layer_idx", None)
        new_module = new_class(config, layer_idx, mode=mode)

        old_module = old_module.to("cpu")
        new_module.load_state_dict(old_module.state_dict(), assign=True)
    elif new_class in (Qwen3VLVisionModel, Qwen3VLVisionBlock, Qwen3VLVisionAttention, Qwen3VLTextModel):
        old_module.__class__ = new_class
        return
    else:
        new_module = new_class(config)
        new_module.load_state_dict(old_module.state_dict(), assign=True)

    if device.type != "meta":
        new_module = new_module.to(device=device, dtype=dtype)

    setattr(parent, name, new_module)


def patch_for_torch_compile(
    model: nn.Module,
    mode: str = "streaming",
) -> None:
    """Patch Qwen3-VL modules for torch.compile compatibility.

    Args:
        model: The model to patch.
        mode: "streaming" or "non_streaming".
    """

    # Collect modules to replace first (avoid modifying during iteration)
    modules_to_replace = []
    for module_path, module in model.named_modules():
        class_name = type(module).__name__
        if class_name in _PATCHED_CLASSES:
            # Skip if already patched
            if type(module) is _PATCHED_CLASSES[class_name]:
                continue
            modules_to_replace.append((module_path, module, _PATCHED_CLASSES[class_name]))

    for module_path, module, patched_class in modules_to_replace:
        _replace_module(model, module_path, module, patched_class, mode=mode)


# Apply at import time: replace Conv3d-based patch_embed with Linear version globally.
# With torch==2.9 and Blackwell architecture, the Conv3d-based patch_embed is extremely slow, so we replace it with the Linear version.
qwen3vl.Qwen3VLVisionPatchEmbed = Qwen3VLVisionPatchEmbed
