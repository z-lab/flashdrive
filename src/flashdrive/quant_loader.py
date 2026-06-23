# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Loader for PARO W4A8-quantized Alpamayo checkpoints.

This is the orchestrator that ties FlashDrive together with the quantization
primitives: it applies FlashDrive + the torch.compile patches to a base model,
then uses the Marlin backend to swap in the quantized modules and load the saved
weights. The quantization mechanics themselves live in
:mod:`flashdrive.quantization` (built on the external ``paroquant_kernels`` CUDA
package); this module only sequences them.
"""

import logging

import torch

logger = logging.getLogger(__name__)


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

    Reconstructs the exact module tree (RotateLinearInt4 + MarlinW4A8Linear for the
    VLM, unfused nn.Linear for the expert) and fills in weights from the saved
    checkpoint at ``save_path``.
    """
    from flashdrive import apply_flashdrive
    from flashdrive._patches import patch_for_torch_compile
    from flashdrive.quantization import build_marlin_modules, load_marlin_state_dict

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
