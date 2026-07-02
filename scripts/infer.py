"""End-to-end inference: load a clip, run the model, report minADE + per-step latency.

The checkpoint org selects the mode: z-lab checkpoints run the optimized FlashDrive
stack (streaming + DFlash + W4A8 + expert fusion + action caching + compile), while
upstream (nvidia) checkpoints run the stock model, for before/after timing. The
Alpamayo version (1 vs 1.5) is inferred from the checkpoint name.
"""

import argparse
import importlib
import logging
import time
from typing import Any, NamedTuple

import numpy as np
import torch

# Importing flashdrive also applies, as a side effect, the torch 2.9 Conv3D->Linear
# fix (in flashdrive._patches) that the stock baseline path relies on too.
from flashdrive import load_flashdrive_model
from flashdrive.streaming import convert_to_streaming_window

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Enable TF32 matmul for better perf on Ampere+ GPUs.
torch.set_float32_matmul_precision("high")

# Per-version registry. Adding a new Alpamayo release is one entry here. The version is
# inferred from the checkpoint name via ``match``; the DFlash (draft) and PARO (W4A8)
# variants are derived from the base by suffix (-DFlash / -PARO).
VERSIONS = {
    "v1": {
        "match": "r1",
        "num_traj_samples": 1,
        "package": "alpamayo_r1",
        "model_module": "alpamayo_r1.models.alpamayo_r1",
        "model_cls": "AlpamayoR1",
        "camera_conditioned": False,
    },
    "v1p5": {
        "match": "1.5",
        "num_traj_samples": 6,
        "package": "alpamayo1_5",
        "model_module": "alpamayo1_5.models.alpamayo1_5",
        "model_cls": "Alpamayo1_5",
        "camera_conditioned": True,
    },
}

# Optimized checkpoints live under the z-lab org; upstream (nvidia) ones are stock.
DEFAULT_MODEL_PATH = "z-lab/Alpamayo-1.5-10B"
OPTIMIZED_ORG = "z-lab"

# Fixed optimized-path diffusion config.
MAX_NEW_TOKENS = 128
DIFFUSION_STEPS = 8
CACHE_STEPS = [3, 4, 5, 6]


class Version(NamedTuple):
    """Resolved handles for one Alpamayo release, built by :func:`load_version`."""

    cfg: dict
    helper: Any  # the release's ``helper`` module
    load_dataset: Any  # its ``load_physical_aiavdataset`` function
    model_cls: type  # the Alpamayo model class


def _is_optimized(model_path: str) -> bool:
    """True for a z-lab (optimized) checkpoint; False for a stock baseline."""
    return model_path.split("/", 1)[0].lower() == OPTIMIZED_ORG


def _detect_version(model_path: str) -> str:
    """Infer the Alpamayo version key from a checkpoint name (e.g. 'R1' -> v1)."""
    name = model_path.lower()
    matches = [v for v, c in VERSIONS.items() if c["match"] in name]
    if len(matches) != 1:
        expected = ", ".join(f"{c['match']!r} ({v})" for v, c in VERSIONS.items())
        raise ValueError(
            f"Cannot infer the Alpamayo version from {model_path!r}; "
            f"the name must contain exactly one of: {expected}."
        )
    return matches[0]


def load_version(model_path: str) -> Version:
    """Import the Alpamayo package matching ``model_path`` and return its handles."""
    cfg = VERSIONS[_detect_version(model_path)]
    pkg = cfg["package"]
    helper = importlib.import_module(f"{pkg}.helper")
    load_dataset = importlib.import_module(
        f"{pkg}.load_physical_aiavdataset"
    ).load_physical_aiavdataset
    model_cls = getattr(importlib.import_module(cfg["model_module"]), cfg["model_cls"])
    return Version(cfg, helper, load_dataset, model_cls)


def create_inputs(version: Version, args, processor):
    """Build per-window model inputs.

    Optimized (streaming) runs keep window 0 as the full 16-frame prefill and convert
    windows 1+ to the 4-frame streaming form; the stock baseline uses full windows.
    """
    import physical_ai_av

    streaming = not args.baseline
    avdi = physical_ai_av.PhysicalAIAVDatasetInterface()
    if streaming:
        vision_start_id = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
        vision_end_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")

    inputs_list = []
    for window_idx in range(args.num_steps):
        t0 = args.t0_us + window_idx * args.time_step_us
        data = version.load_dataset(args.clip_id, t0_us=t0, num_frames=4, avdi=avdi)
        frames = data["image_frames"].flatten(0, 1)  # (4, 4, C, H, W) -> (16, C, H, W)

        # Some releases condition the prompt on camera indices; others do not.
        if version.cfg["camera_conditioned"]:
            messages = version.helper.create_message(frames, camera_indices=data["camera_indices"])
        else:
            messages = version.helper.create_message(frames)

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
            model_inputs = convert_to_streaming_window(model_inputs, vision_start_id, vision_end_id)
        inputs_list.append(model_inputs)

    return inputs_list


def calc_min_ade(gt_future_xyz, pred_xyz):
    """Return (min ADE, sample index) of the predicted trajectories vs ground truth."""
    gt_xy = gt_future_xyz.cpu()[0, 0, :, :2].T.numpy()
    pred_xy = pred_xyz.cpu().numpy()[0, 0, :, :, :2].transpose(0, 2, 1)
    diff = np.linalg.norm(pred_xy - gt_xy[None, ...], axis=1).mean(-1)
    return diff.min(), diff.argmin()


@torch.inference_mode()
def run_inference(version: Version, args, model, model_inputs, log=True):
    """Run one rollout (stock baseline or optimized FlashDrive); return its minADE."""
    data = version.helper.to_device(model_inputs, "cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if args.baseline:
            pred_xyz, _, extra = model.sample_trajectories_from_data_with_vlm_rollout(
                data=data,
                num_traj_samples=args.num_traj_samples,
                return_extra=True,
            )
        else:
            pred_xyz, _, extra = model.sample_trajectories_from_flashdrive(
                data=data,
                num_traj_samples=args.num_traj_samples,
                max_new_tokens=MAX_NEW_TOKENS,
                return_extra=True,
                diffusion_kwargs={
                    "inference_step": DIFFUSION_STEPS,
                    "cache_steps": CACHE_STEPS,
                    "int_method": "euler_with_cache",
                },
            )
        if pred_xyz is None:  # streaming first prefill only caches KV
            return float("inf")
        min_ade, min_ade_idx = calc_min_ade(model_inputs["ego_future_xyz"], pred_xyz)

    if log:
        logger.info("Chain-of-Causation:\n%s", extra["cot"][0][0][min_ade_idx])
        logger.info(f"MinADE: {min_ade}")
    return float(min_ade)


def run(version: Version, args, model, processor):
    logger.info("Loading inputs...")
    all_inputs = create_inputs(version, args, processor)

    logger.info("Warmup")
    for model_inputs in all_inputs[: args.warmup_steps]:
        run_inference(version, args, model, model_inputs, log=False)
    logger.info("Warmup completed")

    min_ades, latencies = [], []
    for step, model_inputs in enumerate(all_inputs[args.warmup_steps :], args.warmup_steps + 1):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        min_ades.append(run_inference(version, args, model, model_inputs))
        torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)
        logger.info(f"Step {step}/{len(all_inputs)} completed | Latency: {latencies[-1]:.1f} ms")

    logger.info(f"Average MinADE: {np.mean(min_ades)}")
    logger.info(
        f"LATENCY_SUMMARY ms: mean={np.mean(latencies):.1f} median={np.median(latencies):.1f} "
        f"min={np.min(latencies):.1f} p90={np.percentile(latencies, 90):.1f} n={len(latencies)}"
    )


def build_model(version: Version, args):
    """Construct the model: stock baseline or the full optimized FlashDrive stack."""
    if args.baseline:
        model = version.model_cls.from_pretrained(args.model_path, dtype=torch.bfloat16)
        return model.to(args.device).eval()

    # W4A8 (PARO) + FlashDrive patches + expert fusion + DFlash drafting, in one call.
    return load_flashdrive_model(
        base_model_path=args.model_path,
        paro_path=f"{args.model_path}-PARO",
        dflash_path=f"{args.model_path}-DFlash",
        model_cls=version.model_cls,
        device=args.device,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model_path",
        default=DEFAULT_MODEL_PATH,
        help="Base checkpoint. A z-lab checkpoint runs optimized FlashDrive; an upstream "
        "(nvidia) checkpoint runs the stock model. The version is inferred from the name "
        "('R1' -> Alpamayo 1, '1.5' -> Alpamayo 1.5); -PARO/-DFlash are derived from it.",
    )
    parser.add_argument("--num_steps", type=int, default=120)
    parser.add_argument("--warmup_steps", type=int, default=3)
    parser.add_argument(
        "--num_traj_samples",
        type=int,
        help="Override the trajectory sample count (benchmarking). Default: the version's "
        "native count (Alpamayo 1=1, Alpamayo 1.5=6).",
    )
    parser.add_argument("--clip_id", default="87147a1b-3eef-4c25-94d2-ec7718a49a7a")
    parser.add_argument("--t0_us", type=int, default=1_700_000)
    parser.add_argument("--time_step_us", type=int, default=100_000)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    args.baseline = not _is_optimized(args.model_path)
    version = load_version(args.model_path)
    if args.num_traj_samples is None:
        args.num_traj_samples = version.cfg["num_traj_samples"]

    model = build_model(version, args)
    processor = version.helper.get_processor(model.tokenizer)
    run(version, args, model, processor)


if __name__ == "__main__":
    main()
