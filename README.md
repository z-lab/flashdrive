# FlashDrive: Flash Vision-Language-Action Inference For Autonomous Driving
[**Blog**](https://arxiv.org/abs/2511.00088) | [**Model**](https://huggingface.co/nvidia/Alpamayo-R1-10B) | [**Paper (coming soon)**]()

**FlashDrive** is algorithm-system co-design inference framework for [Alpamayo 1](https://huggingface.co/nvidia/Alpamayo-R1-10B), a 10B-parameter Vision-Language-Action model for autonomous driving. It combines streaming inference, speculative reasoning, adaptive action caching, W4A8 quantization and system optimization to accelerate inference while preserving accuracy.
<br>

<div align="center">
  <img src="assets/sppedup.png" alt="FlashDrive v.s. Alpamayo1" width="100%">
</div>



## Quick Start

### Installation

```bash
conda create -n flashdrive python=3.12
conda activate flashdrive

pip install -e .
pip install flash-attn --no-build-isolation

cd kernels
pip install --no-build-isolation .
```

### Download Models

The model require HuggingFace access. Request access, then log in:

```bash
hf auth login
```

- [FlashDrive Weight](https://huggingface.co/nvidia/Alpamayo-R1-10B)
- [FlashDrive Draft Model Weight](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)
- [FlashDrive ParoQuant Weight]()

### Inference

```bash
python src/alpamayo_r1/test_inference.py
```

<br>


## Citation

```bibtex
@article{li2026flashdrive,
      title={FlashDrive: Flash Vision-Language-Action Inference For Autonomous Driving},
      author={Zekai Li, Yihao Liang, Hongfei Zhang, Jian Chen, Zhijian Liu},
      year={2026}
}
```
