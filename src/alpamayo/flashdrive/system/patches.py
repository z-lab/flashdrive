from typing import Optional, Union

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
from transformers.integrations.flex_attention import flex_attention_forward
from transformers.integrations.sdpa_attention import sdpa_attention_forward
import logging
import gc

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


class QKVLinear(nn.Module):
    """Fused Query-Key-Value projection for multi-head attention.
    
    Instead of three separate linear layers (q_proj, k_proj, v_proj),
    this combines them into a single projection:
    
        [Q, K, V] = x @ W^T  where W = [W_q; W_k; W_v]
    """
    
    def __init__(
        self,
        hidden_size,
        head_size,
        total_num_heads,
        total_num_kv_heads=None,
        bias=False,
    ):
        """Initialize fused QKV projection.
        
        Args:
            hidden_size: Input embedding dimension.
            head_size: Dimension per attention head.
            total_num_heads: Number of query heads.
            total_num_kv_heads: Number of key/value heads (for GQA). 
                               Defaults to total_num_heads.
            bias: Whether to include bias terms.
        """
        super().__init__()
        total_num_kv_heads = total_num_kv_heads or total_num_heads

        self.hidden_size = hidden_size
        self.head_size = head_size
        self.num_heads = total_num_heads
        self.num_kv_heads = total_num_kv_heads

        # Output size: Q heads + K heads + V heads
        output_size = (self.num_heads + 2 * self.num_kv_heads) * self.head_size
        self.weight = nn.Parameter(torch.empty(output_size, hidden_size))
        if bias:
            self.bias = nn.Parameter(torch.empty(output_size))
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        """Project input to Q, K, V tensors.
        
        Args:
            x: Input tensor [B, L, hidden_size].
            
        Returns:
            q: Query tensor [B, num_heads, L, head_size].
            k: Key tensor [B, num_kv_heads, L, head_size].
            v: Value tensor [B, num_kv_heads, L, head_size].
        """
        if x.dim() != 3:
            raise ValueError(f"QKVLinear expects 3D input [B, L, D], got {x.shape}")

        bsz, seqlen, _ = x.shape
        
        # Single fused projection
        out = F.linear(x, self.weight, self.bias)

        # Reshape and split into Q, K, V
        total_heads = self.num_heads + 2 * self.num_kv_heads
        out = out.view(bsz, seqlen, total_heads, self.head_size)
        out = out.permute(0, 2, 1, 3).contiguous()  # [B, H_total, L, D]

        q = out[:, : self.num_heads]
        k = out[:, self.num_heads : self.num_heads + self.num_kv_heads]
        v = out[:, self.num_heads + self.num_kv_heads :]
        
        return q, k, v


class MergedColumnLinear(nn.Module):
    """Fused column-parallel linear layer for MLP.
    
    Combines multiple linear projections (e.g., gate and up in SwiGLU)
    into a single matrix multiplication:
    
        [gate, up] = x @ W^T  where W = [W_gate; W_up]
    
    The outputs are split along the last dimension.
    """
    
    def __init__(
        self,
        input_size,
        output_sizes,
        bias=False,
    ):
        """Initialize merged linear layer.
        
        Args:
            input_size: Input dimension.
            output_sizes: List of output dimensions for each split.
            bias: Whether to include bias terms.
        """
        super().__init__()
        self.input_size = input_size
        self.output_sizes = list(output_sizes)
        
        output_size = sum(self.output_sizes)
        self.weight = nn.Parameter(torch.empty(output_size, input_size))
        if bias:
            self.bias = nn.Parameter(torch.empty(output_size))
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        """Project and split input.
        
        Args:
            x: Input tensor [..., input_size].
            
        Returns:
            Tuple of tensors, one for each output_size.
        """
        out = F.linear(x, self.weight, self.bias)
        return torch.split(out, self.output_sizes, dim=-1)
        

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
    """Patched Qwen3VL Text Attention with optional fused QKV projection."""

    def __init__(self, config, layer_idx, mode="streaming", fuse_qkv=False):
        super().__init__(config, layer_idx)

        self.fuse_qkv = fuse_qkv
        self.mode = mode

        if fuse_qkv:
            # Replace separate q/k/v projections with fused QKVLinear
            self.qkv_proj = QKVLinear(
                hidden_size=config.hidden_size,
                head_size=self.head_dim,
                total_num_heads=config.num_attention_heads,
                total_num_kv_heads=config.num_key_value_heads,
                bias=config.attention_bias,
            )

            # Remove original separate projections
            delattr(self, "q_proj")
            delattr(self, "k_proj")
            delattr(self, "v_proj")

            # Register hook to fuse q/k/v weights when loading from state_dict
            self._register_load_state_dict_pre_hook(self._fuse_qkv_hook)

    def _fuse_qkv_hook(self, state_dict, prefix, *args, **kwargs):
        """Hook to fuse separate q/k/v weights into qkv_proj when loading state dict."""
        q_key = f"{prefix}q_proj.weight"
        k_key = f"{prefix}k_proj.weight"
        v_key = f"{prefix}v_proj.weight"

        if q_key in state_dict and k_key in state_dict and v_key in state_dict:
            q_weight = state_dict.pop(q_key).cpu()
            k_weight = state_dict.pop(k_key).cpu()
            v_weight = state_dict.pop(v_key).cpu()

            q_size, k_size = q_weight.shape[0], k_weight.shape[0]
            qkv_weight = torch.empty(q_size + k_size + v_weight.shape[0], q_weight.shape[1], dtype=q_weight.dtype, device='cpu')
            qkv_weight[:q_size].copy_(q_weight)
            qkv_weight[q_size:q_size + k_size].copy_(k_weight)
            qkv_weight[q_size + k_size:].copy_(v_weight)
            state_dict[f"{prefix}qkv_proj.weight"] = qkv_weight

            del q_weight, k_weight, v_weight

            # Handle bias if exists
            q_bias_key = f"{prefix}q_proj.bias"
            if q_bias_key in state_dict:
                q_bias = state_dict.pop(q_bias_key).cpu()
                k_bias = state_dict.pop(f"{prefix}k_proj.bias").cpu()
                v_bias = state_dict.pop(f"{prefix}v_proj.bias").cpu()
                qkv_bias = torch.empty(q_size + k_size + v_bias.shape[0], dtype=q_bias.dtype, device='cpu')
                qkv_bias[:q_size].copy_(q_bias)
                qkv_bias[q_size:q_size + k_size].copy_(k_bias)
                qkv_bias[q_size + k_size:].copy_(v_bias)
                state_dict[f"{prefix}qkv_proj.bias"] = qkv_bias

                del q_bias, k_bias, v_bias
            
            gc.collect()
            torch.cuda.empty_cache()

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
            # QKVLinear returns (q, k, v) each with shape [B, H, L, D]
            query_states, key_states, value_states = self.qkv_proj(hidden_states)

            # Apply norms: transpose to [B, L, H, D] for norm, then back to [B, H, L, D]
            query_states = self.q_norm(query_states.transpose(1, 2)).transpose(1, 2)
            key_states = self.k_norm(key_states.transpose(1, 2)).transpose(1, 2)
        else:
            # Original separate q/k/v projections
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


class Qwen3VLTextMLP(qwen3vl.Qwen3VLTextMLP):
    def __init__(self, config, fuse_gate_up: bool = False):
        super().__init__(config)

        self.fuse_gate_up = fuse_gate_up

        if fuse_gate_up:
            self.gate_up_proj = MergedColumnLinear(
                input_size=self.hidden_size,
                output_sizes=[self.intermediate_size, self.intermediate_size],
                bias=False,
            )
            delattr(self, "gate_proj")
            delattr(self, "up_proj")

            # Register hook to fuse gate/up weights when loading from state_dict
            self._register_load_state_dict_pre_hook(self._fuse_gate_up_hook)

    def _fuse_gate_up_hook(self, state_dict, prefix, *args, **kwargs):
        """Hook to fuse separate gate/up weights into gate_up_proj when loading state dict."""
        gate_key = f"{prefix}gate_proj.weight"
        up_key = f"{prefix}up_proj.weight"

        if gate_key in state_dict and up_key in state_dict:
            gate_weight = state_dict.pop(gate_key).cpu()
            up_weight = state_dict.pop(up_key).cpu()

            gate_up_weight = torch.empty(gate_weight.shape[0] + up_weight.shape[0], gate_weight.shape[1], dtype=gate_weight.dtype, device='cpu')
            gate_up_weight[:gate_weight.shape[0]].copy_(gate_weight)
            gate_up_weight[gate_weight.shape[0]:].copy_(up_weight)
            state_dict[f"{prefix}gate_up_proj.weight"] = gate_up_weight

            del gate_weight, up_weight
            gc.collect()
            torch.cuda.empty_cache()

    def forward(self, x):
        if self.fuse_gate_up:
            gate, up = self.gate_up_proj(x)
        else:
            gate = self.gate_proj(x)
            up = self.up_proj(x)
        down_proj = self.down_proj(self.act_fn(gate) * up)
        return down_proj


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
    "Qwen3VLTextMLP": Qwen3VLTextMLP,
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
    fuse_qkv: bool = False,
    fuse_gate_up: bool = False,
) -> None:
    *parent_parts, name = module_path.split(".")
    parent = model
    for part in parent_parts:
        parent = getattr(parent, part)

    config = getattr(old_module, "config", None) or getattr(parent, "config", None)
    device, dtype = _get_device_dtype(old_module)

    if new_class is Qwen3VLTextAttention:
        layer_idx = getattr(old_module, "layer_idx", None)
        new_module = new_class(config, layer_idx, mode=mode, fuse_qkv=fuse_qkv)

        old_module = old_module.to("cpu")
        new_module.load_state_dict(old_module.state_dict(), assign=True)
    elif new_class is Qwen3VLTextMLP:
        new_module = new_class(config, fuse_gate_up=fuse_gate_up)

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
    fuse_qkv: bool = False,
    fuse_gate_up: bool = False,
) -> None:
    """Patch Qwen3-VL modules for torch.compile compatibility.

    Args:
        model: The model to patch.
        mode: "streaming" or "non_streaming".
        fuse_qkv: If True, fuse q/k/v projections into a single QKVLinear.
        fuse_gate_up: If True, fuse gate/up projections into a single MergedColumnLinear.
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
        _replace_module(model, module_path, module, patched_class, mode=mode, fuse_qkv=fuse_qkv, fuse_gate_up=fuse_gate_up)


def fuse_expert_projections(model, mode: str = "streaming"):
    n_attn = n_mlp = 0
    for layer in model.expert.layers:
        attn = layer.self_attn
        if hasattr(attn, "q_proj") and not getattr(attn, "fuse_qkv", False):
            config = attn.config if hasattr(attn, "config") else layer.self_attn.config
            layer_idx = getattr(attn, "layer_idx", 0)
            device, dtype = attn.q_proj.weight.device, attn.q_proj.weight.dtype
            new_attn = Qwen3VLTextAttention(config, layer_idx, mode=mode, fuse_qkv=True)
            new_attn.o_proj = attn.o_proj
            if hasattr(attn, "q_norm"): new_attn.q_norm = attn.q_norm
            if hasattr(attn, "k_norm"): new_attn.k_norm = attn.k_norm
            with torch.no_grad():
                q_s, k_s = attn.q_proj.weight.shape[0], attn.k_proj.weight.shape[0]
                new_attn.qkv_proj.weight[:q_s].copy_(attn.q_proj.weight)
                new_attn.qkv_proj.weight[q_s:q_s+k_s].copy_(attn.k_proj.weight)
                new_attn.qkv_proj.weight[q_s+k_s:].copy_(attn.v_proj.weight)
                if new_attn.qkv_proj.bias is not None:
                    new_attn.qkv_proj.bias[:q_s].copy_(attn.q_proj.bias)
                    new_attn.qkv_proj.bias[q_s:q_s+k_s].copy_(attn.k_proj.bias)
                    new_attn.qkv_proj.bias[q_s+k_s:].copy_(attn.v_proj.bias)
            layer.self_attn = new_attn.to(device=device, dtype=dtype)
            n_attn += 1

        mlp = layer.mlp
        if hasattr(mlp, "gate_proj") and not getattr(mlp, "fuse_gate_up", False):
            config = mlp.config if hasattr(mlp, "config") else getattr(layer, "config", None)
            if config is None:
                from types import SimpleNamespace
                config = SimpleNamespace(
                    hidden_size=mlp.gate_proj.in_features,
                    intermediate_size=mlp.gate_proj.out_features,
                    hidden_act=getattr(mlp, "hidden_act", "silu"),
                )
            device, dtype = mlp.gate_proj.weight.device, mlp.gate_proj.weight.dtype
            new_mlp = Qwen3VLTextMLP(config, fuse_gate_up=True)
            new_mlp.down_proj = mlp.down_proj
            new_mlp.act_fn = mlp.act_fn
            with torch.no_grad():
                g_s = mlp.gate_proj.weight.shape[0]
                new_mlp.gate_up_proj.weight[:g_s].copy_(mlp.gate_proj.weight)
                new_mlp.gate_up_proj.weight[g_s:].copy_(mlp.up_proj.weight)
                if new_mlp.gate_up_proj.bias is not None:
                    new_mlp.gate_up_proj.bias[:g_s].copy_(mlp.gate_proj.bias)
                    new_mlp.gate_up_proj.bias[g_s:].copy_(mlp.up_proj.bias)
            layer.mlp = new_mlp.to(device=device, dtype=dtype)
            n_mlp += 1


# Apply at import time: replace Conv3d-based patch_embed with Linear version globally.
# With torch==2.9 and Blackwell architecture, the Conv3d-based patch_embed is extremely slow, so we replace it with the Linear version.
qwen3vl.Qwen3VLVisionPatchEmbed = Qwen3VLVisionPatchEmbed
