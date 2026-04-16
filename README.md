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

The default install targets **CUDA 12.8**, which works on Jetson Thor, RTX 30/40 series, and RTX PRO 6000. For **Blackwell GPUs using CUDA>=13** (e.g. RTX 5090), use the `cu13` extra as noted below.

### 🔧 Install with uv

```bash
uv venv --python 3.12
source .venv/bin/activate

uv sync
uv pip install --no-build-isolation flash-attn

cd kernels
uv pip install --no-build-isolation .
```

For Blackwell GPUs with CUDA 13, replace `uv sync` with:
```bash
uv sync --extra cu13
```

### 🔧 Install with conda + pip

```bash
conda create -n flashdrive python=3.12
conda activate flashdrive

cd kernels
pip install --no-build-isolation .
cd ..

pip install -e .
pip install --no-build-isolation flash-attn
```

For Blackwell GPUs with CUDA 13, replace `pip install -e .` with:
```bash
pip install -e ".[cu13]"
```


### 💻 Inference

Baseline inference (Alpamayo 1.5):
```bash
python scripts/alpamayo1_5_inference.py --model_path nvidia/Alpamayo-1.5-10B
```

Baseline inference (Alpamayo 1):
```bash
python scripts/alpamayo1_inference.py --model_path nvidia/Alpamayo-R1-10B
```

FlashDrive inference (Alpamayo 1.5):
```bash
python scripts/flashdrive_inference_v1p5.py \
    --model_path FlashDriveVLA/Alpamayo-1.5-10B-finetuned \
    --draft_model_path FlashDriveVLA/Alpamayo-1.5-10B-DFlash \
    --quantized_model_path FlashDriveVLA/Alpamayo-1.5-10B-finetuned-PARO
```

FlashDrive inference (Alpamayo 1):
```bash
python scripts/flashdrive_inference_v1.py \
    --model_path FlashDriveVLA/Alpamayo-R1-10B-finetuned \
    --draft_model_path FlashDriveVLA/Alpamayo-R1-10B-DFlash-B8 \
    --quantized_model_path FlashDriveVLA/Alpamayo-R1-10B-finetuned-PARO
```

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
      author={Zekai Li, Yihao Liang, Hongfei Zhang, Jian Chen, Zhijian Liu},
      year={2026}
}
```
