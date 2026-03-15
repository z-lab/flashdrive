# FlashDrive: Flash Vision-Language-Action Inference For Autonomous Driving
[**Blog**](https://z-lab.ai/projects/flashdrive/) | [**Model**](https://huggingface.co/nvidia/Alpamayo-R1-10B) | [**Paper (coming soon)**]()

**FlashDrive** is algorithm-system co-design inference framework for [Alpamayo 1](https://huggingface.co/nvidia/Alpamayo-R1-10B), a 10B-parameter Vision-Language-Action model for autonomous driving. It combines streaming inference, speculative reasoning, adaptive action caching, W4A8 quantization and system optimization to accelerate inference while preserving accuracy.
<br>

<p align="center">
  <a href="https://youtu.be/ML7dHrngoKc">
    <img src="https://img.youtube.com/vi/ML7dHrngoKc/maxresdefault.jpg" width="100%">
  </a>
</p>

## Quick Start

### Install with uv

```bash
uv venv --python 3.12
source .venv/bin/activate

uv sync
uv pip install flash-attn --no-build-isolation

cd kernels
uv pip install --no-build-isolation .
```

### Install with conda + pip

```bash
conda create -n flashdrive python=3.12
conda activate flashdrive

pip install -e .
pip install flash-attn --no-build-isolation

cd kernels
pip install --no-build-isolation .
```

### Inference

```bash
python src/alpamayo_r1/test_inference.py
```

### Evaluation
We evaluate FlashDrive on Alpamayo 1 running on an RTX PRO 6000. Every stage of the pipeline contributes to the overall speedup; no single optimization would have been sufficient on its own. With FlashDrive, latency drops further to 153ms (4.6×) while ADE even improves.

<div align="center">
  <img src="assets/speedup.png" alt="FlashDrive v.s. Alpamayo1" width="100%">
</div>

## Citation

```bibtex
@article{li2026flashdrive,
      title={FlashDrive: Flash Vision-Language-Action Inference For Autonomous Driving},
      author={Zekai Li, Yihao Liang, Hongfei Zhang, Jian Chen, Zhijian Liu},
      year={2026}
}
```
