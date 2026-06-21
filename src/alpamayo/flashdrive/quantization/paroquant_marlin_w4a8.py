"""Inference loading for ParoQuant W4A8 models (INT4 weight + INT8 activation).

Reconstructs the quantized module tree (RotateLinearInt4 + Marlin W4A8 linears)
and loads pre-quantized weights from a saved checkpoint. See
``load_paroquant_pretrained``. The checkpoint-production / export path
(WQLinear → AWQ → Marlin conversion, saving) is not part of inference and has
been removed.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
from .rotation_linear import RotateLinearInt4
from .qmodule import WQLinear
from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    awq_to_marlin_zero_points,
    marlin_act_int8_process_scales,
    marlin_make_empty_g_idx,
    marlin_make_workspace_new,
    marlin_permute_scales,
)
logger = logging.getLogger(__name__)


class BF16RotateLinearWrapper(nn.Module):
    def __init__(self, rotate_linear: nn.Module):
        super().__init__()
        self.rotate_linear = rotate_linear

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        with torch.amp.autocast("cuda", enabled=False):
            out = self.rotate_linear(x.to(torch.float16))
        return out.to(input_dtype)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.rotate_linear, name)


def _get_alpamayo_layers(
    model, target="vlm",
):
    if target == "expert":
        return model.expert.layers
    return model.vlm.model.language_model.layers


def _iter_linears(module, prefix=""):
    for name, child in module.named_children():
        full = f"{prefix}.{name}" if prefix else name
        if isinstance(child, nn.Linear):
            yield full, module, name, child
        yield from _iter_linears(child, full)



class MarlinW4A8Linear(nn.Module):
    """INT4 weight + per-token INT8 activation linear via vLLM Marlin kernel.

    Lifecycle (inference):
        1. create instance (empty Marlin buffers)
        2. load pre-converted Marlin buffers from the checkpoint via
           ``load_state_dict`` (see ``_load_from_state_dict``)
        3. forward(x)  — dynamically quantises x to INT8, runs Marlin GEMM
    """

    def __init__(self, in_features: int, out_features: int,
                 group_size: int = 128):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size

        from vllm.scalar_type import scalar_types
        self.quant_type = scalar_types.uint4

        self.register_buffer("qweight", torch.empty(0, dtype=torch.int32))
        self.register_buffer("scales", torch.empty(0, dtype=torch.float16))
        self.register_buffer("qzeros", torch.empty(0, dtype=torch.int32))
        self.register_buffer("workspace", torch.empty(0, dtype=torch.int32))
        self.register_buffer("g_idx", torch.empty(0, dtype=torch.int32))
        self.register_buffer("g_idx_sort_indices", torch.empty(0, dtype=torch.int32))
        self.register_buffer("input_global_scale", torch.ones(1, dtype=torch.float32))
        self.register_buffer("bias", None)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata,
                              strict, missing_keys, unexpected_keys, error_msgs):
        """Override to allow loading Marlin buffers whose shapes differ from
        the empty(0) placeholders created in __init__."""
        handled = {}
        for name in list(self._buffers.keys()):
            key = prefix + name
            if key in state_dict:
                self._buffers[name] = state_dict.pop(key)
                handled[name] = self._buffers.pop(name)
            elif strict:
                missing_keys.append(key)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata,
            strict, missing_keys, unexpected_keys, error_msgs,
        )
        self._buffers.update(handled)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (
            apply_awq_marlin_linear,
        )
        return apply_awq_marlin_linear(
            input=x,
            weight=self.qweight,
            weight_scale=self.scales,
            weight_zp=self.qzeros,
            g_idx=self.g_idx,
            g_idx_sort_indices=self.g_idx_sort_indices,
            workspace=self.workspace,
            quant_type=self.quant_type,
            output_size_per_partition=self.out_features,
            input_size_per_partition=self.in_features,
            input_global_scale=self.input_global_scale,
            bias=self.bias,
            input_dtype=torch.int8,
        )


def _wrap_rotate_linears(model, target="vlm"):
    layers = _get_alpamayo_layers(model, target)
    for layer in layers:
        for name, child in layer.named_children():
            for sub_name, sub_child in child.named_children():
                if isinstance(sub_child, RotateLinearInt4):
                    setattr(child, sub_name, BF16RotateLinearWrapper(sub_child))


def replace_linears_with_rotate_linear(
    model,
    target="vlm",
    init_only: bool = True,
    ignore_suffix: tuple[str, ...] = ("lm_head",),
):
    layers = _get_alpamayo_layers(model, target)
    for layer in layers:
        for full_name, parent, child_name, linear in list(_iter_linears(layer)):
            if child_name in ignore_suffix:
                continue
            rotate_linear = RotateLinearInt4(
                in_feat=linear.in_features,
                out_feat=linear.out_features,
                bias=linear.bias is not None,
                dtype=torch.float16,
            )
            setattr(parent, child_name, rotate_linear)


def load_paroquant_pretrained(
    save_path: str,
    base_model_path: str,
    *,
    model_cls=None,
    mode: str = "streaming",
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    """Load a saved W4A8 model.

    Reconstructs the exact module tree (RotateLinearInt4 + MarlinW4A8Linear
    for VLM, unfused nn.Linear for expert), then fills in weights from the
    saved safetensors via ``load_state_dict``.
    """
    from pathlib import Path

    if model_cls is None:
        from alpamayo.models.alpamayo1_5 import Alpamayo1_5
        model_cls = Alpamayo1_5
    from alpamayo.flashdrive import apply_flashdrive
    from alpamayo.flashdrive.system import patch_for_torch_compile
    from .rotation_linear import RotateLinearInt4
    from .qmodule import WQLinear
    import paroquant_kernels as _pq_kernels  # noqa: F401 — registers rotation ops

    model = model_cls.from_pretrained(base_model_path, dtype=dtype)
    model = apply_flashdrive(model)
    patch_for_torch_compile(model, mode=mode, fuse_qkv=False, fuse_gate_up=False)
    replace_linears_with_rotate_linear(model, target="vlm", init_only=True)

    n_marlin = 0
    for _, mod in model.named_modules():
        if isinstance(mod, RotateLinearInt4) and isinstance(mod.qlinear, WQLinear):
            wq = mod.qlinear
            mod.qlinear = MarlinW4A8Linear(wq.in_features, wq.out_features, wq.group_size)
            n_marlin += 1

    _wrap_rotate_linears(model, target="vlm")
    model._patched_for_compile = True

    save_dir = Path(save_path)
    if not save_dir.is_dir():
        from huggingface_hub import snapshot_download
        save_dir = Path(snapshot_download(save_path))
    safetensor_files = sorted(save_dir.glob("model*.safetensors"))
    if safetensor_files:
        from safetensors.torch import load_file
        sd = {}
        for f in safetensor_files:
            sd.update(load_file(str(f), device="cpu"))
    else:
        pt_file = save_dir / "pytorch_model.bin"
        sd = torch.load(str(pt_file), map_location="cpu", weights_only=True)

    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        quant_missing = [k for k in missing if "qlinear" in k or "rotation" in k]
        if quant_missing:
            logger.warning(f"Missing quantization keys ({len(quant_missing)}): {quant_missing[:5]}")
        else:
            logger.info(f"Missing keys ({len(missing)}, all non-quant — OK)")
    if unexpected:
        logger.warning(f"Unexpected keys ({len(unexpected)}): {unexpected[:5]}")
    del sd

    model = model.to(device)
    model.eval()
    return model
