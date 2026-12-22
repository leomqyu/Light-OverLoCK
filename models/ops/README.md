# Accelerated version with lower latency

We implement an accelerated version of LOL for inference with lower GFLOPs and latency.

| Model | 224×224 GPU<br>GFLOPs | GPU<br>ms/batch | 224×224 CPU<br>GFLOPs | CPU<br>ms/image | 512×512 GPU<br>GFLOPs | GPU<br>ms/batch |
|:------|---------------------:|----------------:|---------------------:|----------------:|---------------------:|----------------:|
| LOL-T | 0.830432 | 35.39 | 0.842484 |  7.94 | 4.449705 | 83.55 |
| LOL-S | 1.438544 | 44.36 | 1.412716 | 11.93 | 7.648834 | 98.28 |
| LOL-B | 2.237733 | 72.78 | 2.224277 | 18.55 | 11.747540 | 170.31 |

- **GPU** — NVIDIA H100 80 GB, batch 512 at 224×224 and batch 128 at 512×512. We report the mean of 30 CUDA Graph replays after 10 warm-ups.
- **CPU** — Intel Xeon CPU Max 9468, batch 1. We report the mean of 100 runs after 30 warm-ups.

## Single-image classification

Place the [pretrained weights](https://github.com/leomqyu/Light-OverLoCK/releases/tag/v1) in `weights/` or pass `--weights /path/to/LOL-T.safetensors`. Run from the repository root on Linux. Replace `T` with `S` or `B` to select another model. The first run compiles and caches the kernels. Each command prints the five most likely ImageNet classes and their probabilities.

### GPU

Tested on Hopper (sm_90) with PyTorch 2.6.0+cu124, torchvision 0.21, safetensors, fvcore, Triton 3.2 and CUDA Toolkit 12.5 (`nvcc`).

```bash
python scripts/inference.py gpu T path/to/image.jpg
```

### CPU

Tested on Sapphire Rapids with PyTorch 2.6.0, torchvision 0.21, safetensors, GCC 11, OpenMP and glibc 2.35.

```bash
python scripts/inference.py cpu T path/to/image.jpg
```
