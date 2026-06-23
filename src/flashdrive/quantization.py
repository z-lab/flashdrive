"""ParoQuant W4A8 (INT4 weight + INT8 activation) quantization for inference.

Self-contained: the rotation + quantized linear modules, the surgery that swaps a
model's linears for the Marlin W4A8 path, the checkpoint weight loader, and the
top-level ``load_paroquant_pretrained`` orchestrator. Built on the external
``paroquant_kernels`` CUDA package (rotation op) and vLLM's Marlin kernels.

The checkpoint-production / export path (WQLinear -> AWQ -> Marlin conversion,
saving) is not part of inference and has been removed.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
import paroquant_kernels  # noqa: F401 - registers torch.ops.rotation.rotate

logger = logging.getLogger(__name__)


class Rotation(nn.Module):
    def __init__(
        self,
        dim,
        krot=8,
        group_size=128,
        rotation_angles=None,
        rotation_pairs=None,
        channel_scales=None,
    ):
        super().__init__()
        if krot != 8 or group_size != 128:
            raise NotImplementedError()
        assert dim % group_size == 0

        KROT = krot
        GROUP_SIZE = group_size
        num_groups = dim // GROUP_SIZE
        device = "cuda"

        if rotation_angles is None:
            rotation_angles = torch.zeros(
                KROT, dim // 2, device="cuda", dtype=torch.float16
            )

        if rotation_pairs is None:
            single_group_idx_ij = torch.randperm(
                GROUP_SIZE, dtype=torch.int, device=device
            )
            one_krot_layer_idx_ij = single_group_idx_ij.repeat(num_groups)
            rotation_pairs = one_krot_layer_idx_ij.unsqueeze(0).expand(KROT, -1)

        if channel_scales is None:
            channel_scales = torch.ones(1, dim, dtype=torch.half)

        self.register_buffer("theta", rotation_angles.clone().contiguous())
        self.register_buffer("pairs", rotation_pairs.clone().short().contiguous())
        self.register_buffer("channel_scales", channel_scales.clone().contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = torch.ops.rotation.rotate(
            x, self.pairs, self.theta, self.channel_scales, 128
        )
        return output


class WQLinear(nn.Module):
    """Transient placeholder used while building a quantized model.

    ``RotateLinearInt4`` instantiates one of these, then ``build_marlin_modules``
    reads its dimensions and swaps it for a ``MarlinW4A8Linear`` before any forward
    pass or weight load — so it only needs to carry the linear's shape. (The original
    AWQ-GEMM forward path lived here but is unreachable at inference.)
    """

    def __init__(self, w_bit, group_size, in_features, out_features, bias, dtype=torch.float16):
        super().__init__()
        if w_bit != 4:
            raise NotImplementedError("Only 4-bit weights are supported.")
        self.in_features = in_features
        self.out_features = out_features
        self.w_bit = w_bit
        self.group_size = group_size if group_size != -1 else in_features
        self.bias = None


class RotateLinearInt4(nn.Module):

    def __init__(
        self,
        in_feat,
        out_feat,
        bias,
        dtype,
        rotation_angles=None,
        rotation_pairs=None,
        channel_scales=None,
    ):
        super().__init__()
        self.in_features = in_feat
        self.out_features = out_feat
        self.rotation = Rotation(
            in_feat,
            rotation_angles=rotation_angles,
            rotation_pairs=rotation_pairs,
            channel_scales=channel_scales,
        )
        self.qlinear = WQLinear(
            4, 128, self.in_features, self.out_features, bias, dtype=dtype
        )

    @torch.no_grad()
    def forward(self, x):
        x = self.rotation(x)
        x = self.qlinear(x)
        return x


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


class MarlinW4A8Linear(nn.Module):
    """INT4 weight + per-token INT8 activation linear via vLLM Marlin kernel.

    Lifecycle (inference):
        1. create instance (empty Marlin buffers)
        2. load pre-converted Marlin buffers from the checkpoint via
           ``load_state_dict`` (see ``_load_from_state_dict``)
        3. forward(x)  — dynamically quantises x to INT8, runs Marlin GEMM
    """

    def __init__(self, in_features: int, out_features: int, group_size: int = 128):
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


def _get_alpamayo_layers(model, target="vlm"):
    if target == "expert":
        return model.expert.layers
    return model.vlm.model.language_model.layers


def _iter_linears(module, prefix=""):
    for name, child in module.named_children():
        full = f"{prefix}.{name}" if prefix else name
        if isinstance(child, nn.Linear):
            yield full, module, name, child
        yield from _iter_linears(child, full)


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


def build_marlin_modules(model, target: str = "vlm") -> int:
    """Replace ``target`` linears with RotateLinearInt4 + MarlinW4A8Linear (structure only).

    The model is expected to be already prepared by the caller (e.g. flashdrive-applied
    and compile-patched). Returns the number of Marlin layers created.
    """
    replace_linears_with_rotate_linear(model, target=target)

    n_marlin = 0
    for _, mod in model.named_modules():
        if isinstance(mod, RotateLinearInt4) and isinstance(mod.qlinear, WQLinear):
            wq = mod.qlinear
            mod.qlinear = MarlinW4A8Linear(wq.in_features, wq.out_features, wq.group_size)
            n_marlin += 1

    _wrap_rotate_linears(model, target=target)
    return n_marlin


def load_marlin_state_dict(model, save_path: str) -> None:
    """Fill a Marlin-structured model with weights from a saved checkpoint dir/repo."""
    from pathlib import Path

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


def load_paroquant_pretrained(
    save_path: str,
    base_model_path: str,
    *,
    model_cls=None,
    mode: str = "streaming",
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
):
    """Load a saved W4A8 (PARO Marlin) Alpamayo model, FlashDrive-applied and ready.

    Applies FlashDrive + the torch.compile patches to the base model, then swaps in
    the quantized modules and loads the weights from ``save_path`` (a local dir or HF
    repo). Reconstructs the exact module tree (RotateLinearInt4 + MarlinW4A8Linear for
    the VLM, unfused nn.Linear for the expert).
    """
    from flashdrive import apply_flashdrive
    from flashdrive._patches import patch_for_torch_compile

    if model_cls is None:
        from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
        model_cls = Alpamayo1_5

    model = model_cls.from_pretrained(base_model_path, dtype=dtype)
    model = apply_flashdrive(model)
    patch_for_torch_compile(model, mode=mode, fuse_qkv=False, fuse_gate_up=False)

    build_marlin_modules(model, target="vlm")
    model._patched_for_compile = True

    load_marlin_state_dict(model, save_path)

    model = model.to(device)
    model.eval()
    return model


__all__ = ["build_marlin_modules", "load_marlin_state_dict", "load_paroquant_pretrained"]
