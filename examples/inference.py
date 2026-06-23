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

# End-to-end inference example: loads a dataset, runs the model, reports minADE +
# per-step latency. Works for both Alpamayo 1 (R1, --version v1) and Alpamayo 1.5
# (--version v1p5), and for both the optimized FlashDrive path (default; streaming +
# DFlash + W4A8 + compile) and the stock model (--baseline), for before/after timing.
import argparse
import logging
import time

import numpy as np
import torch

from flashdrive import apply_flashdrive, data_utils, load_paroquant_pretrained
from flashdrive.dflash import setup_dflash_for_model
# Imports flashdrive._patches for fuse_expert_projections and, as a side effect, the
# torch 2.9 Conv3D fix used by the baseline path too.
from flashdrive._patches import fuse_expert_projections

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Enable TF32 matmul for better perf on Ampere+ GPUs.
torch.set_float32_matmul_precision("high")

# Version-specific Alpamayo package wiring, populated by _setup_version().
helper = None
load_physical_aiavdataset = None
Alpamayo = None
IS_V1P5 = False

DEFAULTS = {
    "v1": {
        "model_path": "z-lab/Alpamayo-R1-10B-finetuned",
        "draft_model_path": "z-lab/Alpamayo-R1-DFlash",
        "quantized_model_path": "z-lab/Alpamayo-R1-10B-finetuned-PARO",
        "num_traj_samples": 1,
    },
    "v1p5": {
        "model_path": "z-lab/Alpamayo-1.5-10B-finetuned",
        "draft_model_path": "z-lab/Alpamayo-1.5-DFlash",
        "quantized_model_path": "z-lab/Alpamayo-1.5-10B-finetuned-PARO",
        "num_traj_samples": 6,
    },
}


def _setup_version(version: str):
    """Import the Alpamayo model package for the requested version."""
    global helper, load_physical_aiavdataset, Alpamayo, IS_V1P5
    IS_V1P5 = version == "v1p5"
    if IS_V1P5:
        from alpamayo1_5 import helper as _helper
        from alpamayo1_5.load_physical_aiavdataset import load_physical_aiavdataset as _load
        from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5 as _Model
    else:
        from alpamayo_r1 import helper as _helper
        from alpamayo_r1.load_physical_aiavdataset import load_physical_aiavdataset as _load
        from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1 as _Model
    helper, load_physical_aiavdataset, Alpamayo = _helper, _load, _Model


def _create_message(frames, dataset):
    """v1.5 conditions the prompt on camera indices; v1 does not."""
    if IS_V1P5:
        return helper.create_message(frames, camera_indices=dataset["camera_indices"])
    return helper.create_message(frames)


def create_inputs(processor, num_windows, clip_id, t0_us, time_step_us, streaming):
    """Build per-window model inputs.

    For ``streaming``, window 0 is the full 16-frame prefill and windows 1+ are
    converted to the 4-frame streaming form; otherwise every window is a full
    16-frame input.
    """
    inputs_list = []
    avdi = data_utils.create_avdi()
    if streaming:
        vision_start_token_id = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
        vision_end_token_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")

    for window_idx in range(num_windows):
        current_t0 = t0_us + window_idx * time_step_us
        data = load_physical_aiavdataset(clip_id, t0_us=current_t0, num_frames=4, avdi=avdi)
        frames = data["image_frames"].flatten(0, 1)  # (4, 4, C, H, W) -> (16, C, H, W)

        messages = _create_message(frames, data)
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
        if streaming and window_idx > 0:
            model_inputs = data_utils.convert_to_streaming_window(
                model_inputs, vision_start_token_id, vision_end_token_id
            )
        inputs_list.append(model_inputs)

    return inputs_list


def calc_minADE(gt_future_xyz, pred_xyz):
    gt_xy = gt_future_xyz.cpu()[0, 0, :, :2].T.numpy()
    pred_xy = pred_xyz.cpu().numpy()[0, 0, :, :, :2].transpose(0, 2, 1)
    diff = np.linalg.norm(pred_xy - gt_xy[None, ...], axis=1).mean(-1)
    return diff.min(), diff.argmin()


@torch.inference_mode()
def run_inference(args, model, model_inputs, streaming, _logging=True):
    """Run one trajectory rollout — stock VLM (baseline) or FlashDrive."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if args.baseline:
            pred_xyz, pred_rot, extra = model.sample_trajectories_from_data_with_vlm_rollout(
                data=helper.to_device(model_inputs, "cuda"),
                num_traj_samples=args.num_traj_samples,
                return_extra=True,
            )
        else:
            pred_xyz, pred_rot, extra = model.sample_trajectories_from_flashdrive(
                data=helper.to_device(model_inputs, "cuda"),
                streaming=streaming,
                dflash=not args.disable_dflash,
                torch_compile=args.torch_compile,
                num_traj_samples=args.num_traj_samples,
                max_new_tokens=128,
                return_extra=True,
                fuse_qkv=args.fuse_qkv,
                fuse_gate_up=args.fuse_gate_up,
                diffusion_kwargs={
                    "inference_step": args.diffusion_steps,
                    "cache_steps": args.cache_steps,
                    "int_method": "euler" if args.cache_steps is None else "euler_with_cache",
                },
            )
        if pred_xyz is None:
            return float("inf"), None
        min_ade, min_ade_idx = calc_minADE(model_inputs["ego_future_xyz"], pred_xyz)
        cot = extra["cot"][0][0][min_ade_idx]

    if _logging:
        logger.info("Chain-of-Causation:\n%s", cot)
        logger.info(f"MinADE: {min_ade}")
    return float(min_ade), cot


def run(args, model, processor):
    # The baseline always runs the stock non-streaming rollout.
    streaming = not args.baseline and not args.disable_streaming

    logger.info("Loading inputs...")
    all_inputs = create_inputs(
        processor=processor, num_windows=args.num_steps, clip_id=args.clip_id,
        t0_us=args.t0_us, time_step_us=args.time_step_us, streaming=streaming,
    )

    logger.info("Warmup")
    for model_inputs in all_inputs[: args.warmup_steps]:
        run_inference(args, model, model_inputs, streaming, _logging=False)
    logger.info("Warmup completed")

    minADE_list, latencies = [], []
    for i, model_inputs in enumerate(all_inputs[args.warmup_steps:]):
        torch.cuda.synchronize()
        _t0 = time.perf_counter()
        minADE, _ = run_inference(args, model, model_inputs, streaming, _logging=True)
        torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - _t0) * 1000.0
        latencies.append(lat_ms)
        minADE_list.append(minADE)
        logger.info(f"Step {i+1+args.warmup_steps}/{len(all_inputs)} completed | Latency: {lat_ms:.1f} ms")

    logger.info(f"Average MinADE: {np.mean(minADE_list)}")
    logger.info(
        f"LATENCY_SUMMARY ms: mean={np.mean(latencies):.1f} median={np.median(latencies):.1f} "
        f"min={np.min(latencies):.1f} p90={np.percentile(latencies, 90):.1f} n={len(latencies)}"
    )


def build_model(args):
    """Construct the model: stock (baseline) or FlashDrive-applied (optionally W4A8)."""
    if args.baseline:
        model = Alpamayo.from_pretrained(args.model_path, dtype=torch.bfloat16).to(args.device)
        model.eval()
        return model

    if args.disable_w4a8:
        model = Alpamayo.from_pretrained(args.model_path, dtype=torch.bfloat16)
        model = apply_flashdrive(model).to(args.device)
        model.eval()
    else:
        model = load_paroquant_pretrained(
            base_model_path=args.model_path,
            save_path=args.quantized_model_path,
            model_cls=Alpamayo,
            mode="streaming" if not args.disable_streaming else "non-streaming",
            device=args.device,
        )
        fuse_expert_projections(model)

    if not args.disable_dflash:
        setup_dflash_for_model(model, args.draft_model_path)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=["v1", "v1p5"], default="v1",
                        help="v1 = Alpamayo 1 (R1, Qwen3-VL), v1p5 = Alpamayo 1.5 (Cosmos)")
    parser.add_argument("--baseline", action="store_true", default=False,
                        help="Run the stock model (no FlashDrive) for before/after comparison.")
    # Version-specific defaults are filled from DEFAULTS when left unset.
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--draft_model_path", type=str, default=None)
    parser.add_argument("--quantized_model_path", type=str, default=None)
    parser.add_argument("--num_traj_samples", type=int, default=None)
    parser.add_argument("--warmup_steps", type=int, default=3)
    parser.add_argument("--num_steps", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clip_id", type=str, default="87147a1b-3eef-4c25-94d2-ec7718a49a7a")
    parser.add_argument("--t0_us", type=int, default=1_700_000)
    parser.add_argument("--time_step_us", type=int, default=100_000)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--disable_compile", action="store_true", default=False)
    parser.add_argument("--disable_streaming", action="store_true", default=False)
    parser.add_argument("--disable_dflash", action="store_true", default=False)
    parser.add_argument("--disable_w4a8", action="store_true", default=False)
    parser.add_argument("--diffusion_steps", type=int, default=8)
    parser.add_argument("--cache_steps", type=int, nargs="*", default=[3, 4, 5, 6])
    parser.add_argument("--torch_compile", type=str, default="max-autotune")
    parser.add_argument("--fuse_qkv", action="store_true", default=False)
    parser.add_argument("--fuse_gate_up", action="store_true", default=False)
    args = parser.parse_args()

    # Fill version-specific defaults for any checkpoint/sample args left unset.
    for key, value in DEFAULTS[args.version].items():
        if getattr(args, key) is None:
            setattr(args, key, value)

    _setup_version(args.version)
    model = build_model(args)
    processor = helper.get_processor(model.tokenizer)
    run(args, model, processor)
