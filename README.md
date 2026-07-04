# FlashDrive

**Flash Vision-Language-Action Inference for Autonomous Driving**

<p align="center">
  <img src="https://img.shields.io/badge/arXiv-coming%20soon-b31b1b.svg" alt="Paper">
  <a href="https://z-lab.ai/projects/flashdrive/"><img src="https://img.shields.io/badge/Blog-FlashDrive-blue" alt="Blog"></a>
  <a href="https://huggingface.co/collections/z-lab/flashdrive"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Models-yellow" alt="Models"></a>
</p>

**FlashDrive** is an algorithm-system co-design inference framework for [Alpamayo 1.5](https://huggingface.co/nvidia/Alpamayo-1.5-10B) and [Alpamayo 1](https://huggingface.co/nvidia/Alpamayo-R1-10B), NVIDIA's 10B-parameter Vision-Language-Action models for autonomous driving. It reaches a **4.6× lower per-window latency without losing accuracy** by combining five techniques, no single one of which is sufficient on its own:

- **Streaming VLM inference** — the KV cache of earlier camera frames is reused across
  windows, so each new window only prefills its latest frames.
- **Speculative reasoning with [DFlash](https://github.com/z-lab/dflash)**
  ([paper](https://arxiv.org/abs/2602.06036)) — a lightweight block-diffusion draft proposes
  8-token blocks that the target model verifies in a single forward, preserving its output
  distribution.
- **W4A8 quantization with [ParoQuant](https://github.com/z-lab/paroquant)**
  ([paper](https://arxiv.org/abs/2511.10645)) — pairwise-rotation INT4 weights + INT8
  activations for the language model via vLLM's Marlin kernels; the action expert stays bf16.
- **Adaptive action caching** — diffusion steps reuse the predicted velocity on configured
  steps, skipping action-expert forwards.
- **System optimizations** — a static KV cache, fused expert projections, a
  single-graph speculative-decode step, and `torch.compile` with CUDA graphs.
<br>

<p align="center">
  <a href="https://youtu.be/SVlBpuWcJEI">
    <img src="https://img.youtube.com/vi/SVlBpuWcJEI/maxresdefault.jpg" width="100%">
  </a>
</p>

## 📊 Performance

Measured end-to-end with `scripts/infer.py` on a single RTX PRO 6000, over a full
PhysicalAI-AV clip (117 timed windows, one trajectory sample per step, sampled
decoding). Every stage contributes to the speedup, and minADE improves on both models.

| Model | Config | minADE ↓ | Latency (median / window) | Speedup |
|---|---|---|---|---|
| Alpamayo 1.5 | stock | 2.311 | 920 ms | 1.0× |
| Alpamayo 1.5 | **FlashDrive** | **2.060** | **198 ms** | **4.6×** |
| Alpamayo 1 (R1) | stock | 1.913 | 824 ms | 1.0× |
| Alpamayo 1 (R1) | **FlashDrive** | **1.850** | **211 ms** | **3.9×** |

On other consumer-grade GPU devices, FlashDrive reaches speedups of up to 5.7×.

<div align="center">
  <img src="assets/cross_device.png" alt="FlashDrive v.s. Alpamayo 1.5" width="100%">
</div>

## 🚀 Quick Start

### ⚙️ Supported Configuration

| | |
|---|---|
| **OS / Arch** | Linux x86_64 |
| **Python** | 3.12 |
| **CUDA / Driver** | CUDA 12.8, NVIDIA driver >= 580.x |
| **GPU** | Any NVIDIA GPU with compute capability >= 8.0 |

The install targets **CUDA 12.8**, which works on Jetson Thor, RTX 30/40 series, RTX PRO 6000, and Blackwell.

### 🔧 Install with uv

```bash
uv venv --python 3.12
source .venv/bin/activate

uv sync
uv pip install --no-build-isolation flash-attn
```

`uv sync` installs everything (including the `paroquant` rotation kernel, which
JIT-builds on first use); only `flash-attn` needs the out-of-band step above.

### 💻 Inference

Two modes, selected by the checkpoint's org: a **z-lab** checkpoint runs optimized
FlashDrive, while an upstream **nvidia** checkpoint runs the stock model (for
before/after timing). The Alpamayo release (1 vs 1.5) is resolved from the checkpoint's config.

Optimized FlashDrive (Alpamayo 1.5, the default checkpoint):
```bash
python scripts/infer.py
```

Baseline / stock model (upstream org):
```bash
python scripts/infer.py --model_path nvidia/Alpamayo-1.5-10B
```

Run Alpamayo 1 (R1) by pointing at its checkpoint (z-lab = optimized, nvidia = stock):
```bash
python scripts/infer.py --model_path z-lab/Alpamayo-R1-10B
```

`--model_path` is the base checkpoint (default `z-lab/Alpamayo-1.5-10B`); the W4A8
(`-PARO`) and DFlash (`-DFlash`) variants are derived from it by suffix.

### 🤗 Checkpoints

| Model | Base | W4A8 ([ParoQuant](https://github.com/z-lab/paroquant)) | Draft ([DFlash](https://github.com/z-lab/dflash)) |
|---|---|---|---|
| Alpamayo 1.5 | [z-lab/Alpamayo-1.5-10B](https://huggingface.co/z-lab/Alpamayo-1.5-10B) | [-PARO](https://huggingface.co/z-lab/Alpamayo-1.5-10B-PARO) | [-DFlash](https://huggingface.co/z-lab/Alpamayo-1.5-10B-DFlash) |
| Alpamayo 1 (R1) | [z-lab/Alpamayo-R1-10B](https://huggingface.co/z-lab/Alpamayo-R1-10B) | [-PARO](https://huggingface.co/z-lab/Alpamayo-R1-10B-PARO) | [-DFlash](https://huggingface.co/z-lab/Alpamayo-R1-10B-DFlash) |

The base repositories mirror NVIDIA's weights (and inherit their
[non-commercial license](https://huggingface.co/nvidia/Alpamayo-1.5-10B/blob/main/LICENSE));
the companions hold the quantized language model and the speculative-decoding draft.
Only the base path ever appears in code — everything else is derived.

### 📦 Library use

```python
from flashdrive import load_flashdrive_model

model = load_flashdrive_model("z-lab/Alpamayo-1.5-10B")

pred_xyz, pred_rot = model.sample_trajectories_streaming(data)
```

The first call per stream only prefills the KV cache and returns `(None, None)`;
every later window returns trajectories. See `scripts/infer.py` for building
`data` from a PhysicalAI-AV clip.

## 📝 Citation

```bibtex
@article{li2026flashdrive,
      title={FlashDrive: Flash Vision-Language-Action Inference For Autonomous Driving},
      author={Zekai Li, Yihao Liang, Hongfei Zhang, Jian Chen, Yesheng Liang, Zhijian Liu},
      year={2026}
}
```

FlashDrive builds on DFlash and ParoQuant; please consider citing them as well:

```bibtex
@article{chen2026dflash,
  title   = {{DFlash: Block Diffusion for Flash Speculative Decoding}},
  author  = {Chen, Jian and Liang, Yesheng and Liu, Zhijian},
  journal = {arXiv preprint arXiv:2602.06036},
  year    = {2026}
}

@inproceedings{liang2026paroquant,
  title     = {{ParoQuant: Pairwise Rotation Quantization for Efficient Reasoning LLM Inference}},
  author    = {Liang, Yesheng and Chen, Haisheng and Zhang, Zihan and Han, Song and Liu, Zhijian},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026}
}
```
