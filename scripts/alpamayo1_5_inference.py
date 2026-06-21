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

# End-to-end example script for the inference pipeline:
# This script loads a dataset, runs inference, and computes the minADE.
# It can be used to test the inference pipeline.
import argparse
import logging
import time
import torch
import numpy as np
import sys
import alpamayo
sys.modules["alpamayo1_5"] = alpamayo

# Fix the slow Conv3D kernel in torch 2.9
import alpamayo.flashdrive.system.patches

from alpamayo.models.alpamayo1_5 import Alpamayo1_5
from alpamayo import helper
from alpamayo.load_physical_aiavdataset import load_physical_aiavdataset


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def create_non_streaming_inputs(
    processor,
    num_windows: int,
    clip_id: str,
    t0_us: int = 5_100_000,
    time_step_us: int = 100_000,  # 0.1s = 100_000 us
):
    """
    Create sliding window inputs for streaming inference.

    For streaming:
    - Window 0 (prefill): 4 cameras × 4 frames = 16 frames
    - Window 1+: 4 cameras × 1 new frame = 4 frames (to be appended)

    Args:
        num_windows: Total number of windows (1 prefill + (num_windows-1) streaming steps)
        clip_id: Clip ID to load data from
        t0_us: Initial timestamp in microseconds
        time_step_us: Time step between frames (100_000 us = 0.1s)

    Returns:
        List of (model_inputs, is_prefill) tuples
    """
    non_streaming_inputs = []
    avdi = helper.create_avdi()

    for window_idx in range(num_windows):
        # Calculate t0 for this window
        # Window 0: t0_us (frames at t0-0.3s, t0-0.2s, t0-0.1s, t0)
        # Window 1: t0_us + 100_000 (need frame at t0+0.1s)
        # Window 2: t0_us + 200_000 (need frame at t0+0.2s)
        current_t0 = t0_us + window_idx * time_step_us

        data = load_physical_aiavdataset(clip_id, t0_us=current_t0, num_frames=4, avdi=avdi)
        frames = data["image_frames"].flatten(0, 1)  # (4, 4, C, H, W) -> (16, C, H, W)

        messages = helper.create_message(frames, camera_indices=data["camera_indices"])
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            continue_final_message=True,
            return_dict=True,
            return_tensors="pt",
        )

        model_inputs = {
            "tokenized_data": inputs,
            "ego_history_xyz": data["ego_history_xyz"],
            "ego_history_rot": data["ego_history_rot"],
            "ego_future_xyz": data["ego_future_xyz"],
            "ego_future_rot": data["ego_future_rot"],
        }
        non_streaming_inputs.append(model_inputs)

    return non_streaming_inputs


def calc_minADE(gt_future_xyz, pred_xyz):
    gt_xy = gt_future_xyz.cpu()[0, 0, :, :2].T.numpy()
    pred_xy = pred_xyz.cpu().numpy()[0, 0, :, :, :2].transpose(0, 2, 1)
    diff = np.linalg.norm(pred_xy - gt_xy[None, ...], axis=1).mean(-1)
    min_ade = diff.min()
    min_ade_idx = diff.argmin()
    return min_ade, min_ade_idx


@torch.inference_mode()
def run_inference(args, model, model_inputs, _logging: bool = True):
    """
    Run non-streaming inference with sliding window inputs.
    """
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred_xyz, pred_rot, extra = model.sample_trajectories_from_data_with_vlm_rollout(
            data=helper.to_device(model_inputs, "cuda"),
            num_traj_samples=args.num_traj_samples,
            return_extra=True,
        )
        min_ade, min_ade_idx = calc_minADE(model_inputs["ego_future_xyz"], pred_xyz)
        cot = extra["cot"][0][0][min_ade_idx]

    if _logging:
        logger.info("Chain-of-Causation:\n%s", cot)
        logger.info(f"MinADE: {min_ade}")
    
    return float(min_ade), cot


def warmup_model(args, model, processor, all_inputs):
    """Warmup the model."""
    warmup_steps = args.warmup_steps
    for i in range(warmup_steps):
        model_inputs = all_inputs[i]
        run_inference(args, model, model_inputs, _logging=False)
    logger.info("Warmup completed")


def alpamayo1_5_inference(args, model, processor):
    logger.info("Loading inputs...")
    all_inputs = create_non_streaming_inputs(
        processor=processor,
        num_windows=args.num_steps,
        clip_id=args.clip_id,
        t0_us=args.t0_us,
        time_step_us=args.time_step_us,
    )
    logger.info("Warming up model...")
    warmup_steps = args.warmup_steps
    warmup_model(args, model, processor, all_inputs)

    minADE_list = []
    latencies = []
    for i, model_inputs in enumerate(all_inputs[warmup_steps:]):
        torch.cuda.synchronize()
        _t0 = time.perf_counter()
        minADE, _ = run_inference(args, model, model_inputs, _logging=True)
        torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - _t0) * 1000.0
        latencies.append(lat_ms)
        minADE_list.append(minADE)
        logger.info(f"Step {i+1+warmup_steps}/{len(all_inputs)} completed | Latency: {lat_ms:.1f} ms")
    logger.info(f"Average MinADE: {np.mean(minADE_list)}")
    logger.info(
        f"LATENCY_SUMMARY ms: mean={np.mean(latencies):.1f} median={np.median(latencies):.1f} "
        f"min={np.min(latencies):.1f} p90={np.percentile(latencies, 90):.1f} n={len(latencies)}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="nvidia/Alpamayo-1.5-10B")
    parser.add_argument("--warmup_steps", type=int, default=3)
    parser.add_argument("--num_steps", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_traj_samples", type=int, default=1)
    parser.add_argument("--clip_id", type=str, default="87147a1b-3eef-4c25-94d2-ec7718a49a7a")
    parser.add_argument("--t0_us", type=int, default=1_700_000)
    parser.add_argument("--time_step_us", type=int, default=100_000)
    parser.add_argument("--device", type=str, default="cuda")
    
    args = parser.parse_args()
    model = Alpamayo1_5.from_pretrained(args.model_path, dtype=torch.bfloat16)
    model = model.to(args.device)
    model.eval()
    processor = helper.get_processor(model.tokenizer)

    alpamayo1_5_inference(args, model, processor)