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

# Backward-compatible re-exports — canonical location is alpamayo.models.token_utils
from alpamayo.models.token_utils import (
    StopAfterEOS,
    extract_between_special_tokens,
    extract_text_tokens,
    extract_traj_tokens,
    replace_padding_after_eos,
    to_special_token,
)

__all__ = [
    "to_special_token",
    "extract_traj_tokens",
    "extract_between_special_tokens",
    "extract_text_tokens",
    "replace_padding_after_eos",
    "StopAfterEOS",
]
