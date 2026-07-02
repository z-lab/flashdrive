# End-to-end inference: load a clip, run the model, report minADE + per-step latency.
# Two modes only: optimized FlashDrive (default; streaming + DFlash + W4A8 + expert
# fusion + action caching + compile) or the stock model (--baseline), for before/after
# timing. Works for Alpamayo 1 (--version v1) and Alpamayo 1.5 (--version v1p5).
import argparse
import importlib
import logging
import time

import numpy as np
import torch

from flashdrive import load_flashdrive_model
from flashdrive.streaming import convert_to_streaming_window

# Importing flashdrive applies, as a side effect, the torch 2.9 Conv3D->Linear fix
# (in flashdrive._patches) that the baseline path relies on too.

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Enable TF32 matmul for better perf on Ampere+ GPUs.
torch.set_float32_matmul_precision("high")

# Per-version registry. Adding a new Alpamayo release is one entry here — everything
# version-specific (the model package, base checkpoint, sampling, prompt format) lives
# in the config rather than in scattered version flags. The DFlash (draft) and PARO
# (W4A8) checkpoints are derived from the base by suffix (-DFlash / -PARO).
VERSIONS = {
    "v1": {
        "model_path": "z-lab/Alpamayo-R1-10B",
        "num_traj_samples": 1,
        "package": "alpamayo_r1",
        "model_module": "alpamayo_r1.models.alpamayo_r1",
        "model_cls": "AlpamayoR1",
        "camera_conditioned": False,
    },
    "v1p5": {
        "model_path": "z-lab/Alpamayo-1.5-10B",
        "num_traj_samples": 6,
        "package": "alpamayo1_5",
        "model_module": "alpamayo1_5.models.alpamayo1_5",
        "model_cls": "Alpamayo1_5",
        "camera_conditioned": True,
    },
}

# Fixed optimized-path configuration.
MAX_NEW_TOKENS = 128
DIFFUSION_STEPS = 8
CACHE_STEPS = [3, 4, 5, 6]

# Active version config + the Alpamayo package objects, populated by _setup_version().
cfg = None
helper = None
load_physical_aiavdataset = None
Alpamayo = None


def _setup_version(version: str):
    """Import the Alpamayo model package for the requested version (per VERSIONS)."""
    global cfg, helper, load_physical_aiavdataset, Alpamayo
    cfg = VERSIONS[version]
    pkg = cfg["package"]
    helper = importlib.import_module(f"{pkg}.helper")
    load_physical_aiavdataset = importlib.import_module(
        f"{pkg}.load_physical_aiavdataset"
    ).load_physical_aiavdataset
    Alpamayo = getattr(importlib.import_module(cfg["model_module"]), cfg["model_cls"])


def _create_message(frames, dataset):
    """Some versions condition the prompt on camera indices; others do not."""
    if cfg["camera_conditioned"]:
        return helper.create_message(frames, camera_indices=dataset["camera_indices"])
    return helper.create_message(frames)


def create_inputs(processor, num_windows, clip_id, t0_us, time_step_us, streaming):
    """Build per-window model inputs.

    For ``streaming``, window 0 is the full 16-frame prefill and windows 1+ are
    converted to the 4-frame streaming form; otherwise every window is a full
    16-frame input.
    """
    import physical_ai_av

    inputs_list = []
    avdi = physical_ai_av.PhysicalAIAVDatasetInterface()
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
            model_inputs = convert_to_streaming_window(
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
    """Run one trajectory rollout — stock VLM (baseline) or optimized FlashDrive."""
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
                num_traj_samples=args.num_traj_samples,
                max_new_tokens=MAX_NEW_TOKENS,
                return_extra=True,
                diffusion_kwargs={
                    "inference_step": DIFFUSION_STEPS,
                    "cache_steps": CACHE_STEPS,
                    "int_method": "euler_with_cache",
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
    # Optimized runs streaming; the baseline runs the stock non-streaming rollout.
    streaming = not args.baseline

    logger.info("Loading inputs...")
    all_inputs = create_inputs(
        processor=processor,
        num_windows=args.num_steps,
        clip_id=args.clip_id,
        t0_us=args.t0_us,
        time_step_us=args.time_step_us,
        streaming=streaming,
    )

    logger.info("Warmup")
    for model_inputs in all_inputs[: args.warmup_steps]:
        run_inference(args, model, model_inputs, streaming, _logging=False)
    logger.info("Warmup completed")

    minADE_list, latencies = [], []
    for i, model_inputs in enumerate(all_inputs[args.warmup_steps :]):
        torch.cuda.synchronize()
        _t0 = time.perf_counter()
        minADE, _ = run_inference(args, model, model_inputs, streaming, _logging=True)
        torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - _t0) * 1000.0
        latencies.append(lat_ms)
        minADE_list.append(minADE)
        logger.info(
            f"Step {i + 1 + args.warmup_steps}/{len(all_inputs)} completed | Latency: {lat_ms:.1f} ms"
        )

    logger.info(f"Average MinADE: {np.mean(minADE_list)}")
    logger.info(
        f"LATENCY_SUMMARY ms: mean={np.mean(latencies):.1f} median={np.median(latencies):.1f} "
        f"min={np.min(latencies):.1f} p90={np.percentile(latencies, 90):.1f} n={len(latencies)}"
    )


def build_model(args):
    """Construct the model: stock (baseline) or the full optimized FlashDrive stack."""
    if args.baseline:
        model = Alpamayo.from_pretrained(args.model_path, dtype=torch.bfloat16).to(args.device)
        model.eval()
        return model

    # Optimized: W4A8 (PARO) + FlashDrive patches + expert fusion + DFlash drafting,
    # all wired up in one call.
    return load_flashdrive_model(
        base_model_path=args.model_path,
        paro_path=args.quantized_model_path,
        dflash_path=args.draft_model_path,
        model_cls=Alpamayo,
        device=args.device,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--version",
        choices=list(VERSIONS),
        default="v1",
        help="v1 = Alpamayo 1 (R1, Qwen3-VL), v1p5 = Alpamayo 1.5 (Cosmos)",
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        default=False,
        help="Run the stock model instead of optimized FlashDrive.",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Base checkpoint repo; -DFlash/-PARO are derived from it. "
        "Defaults to the z-lab release for the chosen version.",
    )
    parser.add_argument("--num_steps", type=int, default=120)
    parser.add_argument("--warmup_steps", type=int, default=3)
    parser.add_argument(
        "--num_traj_samples",
        type=int,
        default=None,
        help="Override the per-version trajectory sample count (for benchmarking). "
        "Defaults to the version's native count (v1=1, v1.5=6).",
    )
    parser.add_argument("--clip_id", type=str, default="87147a1b-3eef-4c25-94d2-ec7718a49a7a")
    parser.add_argument("--t0_us", type=int, default=1_700_000)
    parser.add_argument("--time_step_us", type=int, default=100_000)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    # Per-version base checkpoint + sample count; derive the DFlash/PARO variants.
    version_cfg = VERSIONS[args.version]
    if args.model_path is None:
        args.model_path = version_cfg["model_path"]
    if args.num_traj_samples is None:
        args.num_traj_samples = version_cfg["num_traj_samples"]
    args.draft_model_path = f"{args.model_path}-DFlash"
    args.quantized_model_path = f"{args.model_path}-PARO"

    _setup_version(args.version)
    model = build_model(args)
    processor = helper.get_processor(model.tokenizer)
    run(args, model, processor)
