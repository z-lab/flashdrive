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

"""W4A8 ParoQuant quantization patch entry for FlashDrive.

Unlike the streaming and dflash patches (runtime mixins), ParoQuant is applied
as model surgery — quantized Marlin W4A8 linears replace the original linear
layers when the checkpoint is loaded. The heavy kernels and conversion logic
live in :mod:`alpamayo.flashdrive.quantization`; this module is the single,
parallel integration entry point so each FlashDrive feature (dflash, paroquant,
streaming) has one clear patch file.
"""

from alpamayo.flashdrive.quantization import load_paroquant_pretrained

__all__ = ["load_paroquant_pretrained"]
