# FlashDrive: Flash Vision-Language-Action Inference For Autonomous Driving
[![Blog](https://img.shields.io/badge/Blog-z--lab.ai-blue)](https://z-lab.ai/projects/flashdrive/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-yellow)](https://huggingface.co/nvidia/Alpamayo-R1-10B)
[![arXiv](https://img.shields.io/badge/arXiv-coming%20soon-b31b1b)]()

**FlashDrive** is algorithm-system co-design inference framework for [Alpamayo 1.5](https://huggingface.co/nvidia/Alpamayo-1.5-10B) and [Alpamayo 1](https://huggingface.co/nvidia/Alpamayo-R1-10B), NVIDIA's 10B-parameter Vision-Language-Action models for autonomous driving. It combines streaming inference, speculative reasoning, adaptive action caching, W4A8 quantization and system optimization to accelerate inference while preserving accuracy.
<br>

<p align="center">
  <a href="https://youtu.be/SVlBpuWcJEI">
    <img src="https://img.youtube.com/vi/SVlBpuWcJEI/maxresdefault.jpg" width="100%">
  </a>
</p>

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

### 📊 Performance
We evaluate FlashDrive on Alpamayo 1.5 running on an RTX PRO 6000. Every stage of the pipeline contributes to the overall speedup; no single optimization would have been sufficient on its own. With FlashDrive, latency drops further to 159ms, a 4.5× speedup, while ADE even improves.

<div align="center">
  <img src="assets/performance.png" alt="FlashDrive v.s. Alpamayo 1.5" width="100%">
</div>

On other consumer-grade GPU devices, FlashDrive can achieve higher speedup up to 5.7x.

<div align="center">
  <img src="assets/cross_device.png" alt="FlashDrive v.s. Alpamayo 1.5" width="100%">
</div>

## 📝 Citation

```bibtex
@article{li2026flashdrive,
      title={FlashDrive: Flash Vision-Language-Action Inference For Autonomous Driving},
      author={Zekai Li, Yihao Liang, Hongfei Zhang, Jian Chen, Yesheng Liang, Zhijian Liu},
      year={2026}
}
```
