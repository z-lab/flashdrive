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

"""Backwards-compatibility shim.

The former monolithic ``flashdrive.py`` was split into focused, per-feature
patch modules:

* :mod:`flashdrive.base` — shared rollout scaffold
* :mod:`flashdrive.streaming_patch` — streaming inference
* :mod:`flashdrive.dflash_patch` — speculative decoding
* :mod:`flashdrive.paroquant_patch` — W4A8 quantization entry
* :mod:`flashdrive.apply` — ``apply_flashdrive`` composition

This module re-exports the public API so existing
``from flashdrive.flashdrive import apply_flashdrive`` imports keep
working.
"""

from flashdrive.apply import apply_flashdrive, FlashDriveMixin

__all__ = ["apply_flashdrive", "FlashDriveMixin"]
