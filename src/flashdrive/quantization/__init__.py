"""W4A8 Marlin quantization backend (rotation + INT4 weight, INT8 activation).

Loads PARO-rotated checkpoints saved in the ``paroquant_marlin_w4a8`` format and
runs them through vLLM's Marlin kernels, on top of the external ``paroquant_kernels``
CUDA package (the rotation op). Split into structure + weights so the loader in
:mod:`flashdrive.quant_loader` can sequence FlashDrive application around them:

- ``build_marlin_modules``: swap a model's linears for the rotated INT4 Marlin
  modules (structure only).
- ``load_marlin_state_dict``: fill that structure from a saved checkpoint.
"""
from .paroquant_marlin_w4a8 import build_marlin_modules, load_marlin_state_dict

__all__ = ["build_marlin_modules", "load_marlin_state_dict"]
