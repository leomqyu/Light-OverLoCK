# [[AAAI 2027] LOL: A Lightweight Vision Backbone with Overview-Guided Context Integration](https://arxiv.org/abs/2612.11260)

**Muquan Yu**<sup>∗</sup>, **Meng Lou**<sup>∗</sup>, **Yizhou Yu**  
School of Computing and Data Science, The University of Hong Kong

[**arXiv**](https://arxiv.org/abs/2612.11260) · [**PDF**](https://arxiv.org/pdf/2612.11260) · [**ImageNet-1K**](#image-classification) · [**COCO & ADE20K**](#dense-predictions) · [**Citation**](#citation)

## Introduction

Under limited computational budgets such as constraints on latency and trainable parameters, it remains challenging to embed sufficient representation capacity into lightweight vision backbones, making it difficult to simultaneously preserve object-level context and fine spatial details throughout the network. Existing methods primarily focus on improving feature representations through micro-level module designs, while leveraging architecture-level improvements in lightweight models remains largely unexplored.

In this work, we introduce LOL, a two-stage vision backbone that first captures a coarse overview perception as contextual guidance, which is subsequently used to drive finer-grained semantic refinement. This design effectively boosts representation capacity while adhering to strict computational constraints.

Our method features a novel Overview-Focus Joint Attention (OFJA) module that establishes bidirectional interactions between overview features and spatially detailed features over a subset of channels. Additionally, a Memory-Key Attention (MKA) mechanism strengthens overview formation using learnable, image-independent memory priors.

<p align="center">
  <a href="image/2_archi.png">
    <img src="image/2_archi.png" width="100%" alt="LOL architecture showing how Base-Net feeds Overview-Net and Focus-Net, with the building blocks and token mixers used in each branch">
  </a>
</p>

## Image Classification

### 1. Data Preparation

Prepare [ImageNet-1K](https://image-net.org/) with one folder per class.

```text
imagenet/
├── train/
│   ├── n01440764/
│   └── ...
└── val/
    ├── n01440764/
    └── ...
```

### 2. ImageNet-1K Results

We train all three models from scratch for 300 epochs at 224 × 224 resolution.

| Model | FLOPs (G) | Params (M) | GPU (ms/batch) | CPU (ms/image) | Top-1 (%) | Download |
|:------|----------:|-----------:|---------------:|---------------:|----------:|:--------|
| LOL-T | 0.8 | 7.6 | 53 | 10 | **79.2** | [model](https://github.com/leomqyu/Light-OverLoCK/releases/download/v1/LOL-T.safetensors) |
| LOL-S | 1.4 | 13.0 | 71 | 15 | **81.2** | [model](https://github.com/leomqyu/Light-OverLoCK/releases/download/v1/LOL-S.safetensors) |
| LOL-B | 2.2 | 19.6 | 108 | 22 | **82.5** | [model](https://github.com/leomqyu/Light-OverLoCK/releases/download/v1/LOL-B.safetensors) |

GPU latency is measured on an NVIDIA H800 with a batch size of 512. CPU latency is measured with ONNX Runtime on an Intel Xeon CPU Max 9468 with a batch size of 1.

### 3. Train

Train [LOL](models/lol.py) on ImageNet-1K with the [training configurations](scripts/recipes.json).

```bash
bash scripts/train_t_model.sh /path/to/imagenet/train
bash scripts/train_s_model.sh /path/to/imagenet/train
bash scripts/train_b_model.sh /path/to/imagenet/train
```

### 4. GPU Validation

Place the pretrained weights in `weights/` and evaluate on ImageNet-1K.

```bash
python validate.py T weights/LOL-T.safetensors /path/to/imagenet/val --device cuda
python validate.py S weights/LOL-S.safetensors /path/to/imagenet/val --device cuda
python validate.py B weights/LOL-B.safetensors /path/to/imagenet/val --device cuda
```

## Dense Predictions

### Object Detection and Instance Segmentation on COCO 2017

We initialize Mask R-CNN with ImageNet-1K pretrained backbones and train for 12 epochs (1× schedule). Results are reported on COCO val2017.

| Backbone | Box AP | Box AP₅₀ | Box AP₇₅ | Mask AP | Mask AP₅₀ | Mask AP₇₅ |
|:---------|-------:|---------:|---------:|--------:|----------:|----------:|
| LOL-T | **41.3** | 63.7 | 44.8 | **38.4** | 60.9 | 41.3 |
| LOL-S | **43.9** | 66.2 | 47.9 | **40.3** | 63.2 | 43.3 |
| LOL-B | **44.7** | 67.7 | 48.8 | **41.1** | 64.3 | 44.2 |

### Semantic Segmentation

We initialize Semantic FPN with ImageNet-1K pretrained backbones and train for 40K iterations using 512 × 512 crops. We report single-scale mIoU on the ADE20K validation set.

| Backbone | ADE20K mIoU (%) |
|:---------|----------------:|
| LOL-T | **41.9** |
| LOL-S | **44.8** |
| LOL-B | **46.1** |
| LOL-B-Downsample | **43.7** |

## Acknowledgments

We thank the authors of [OverLoCK](https://github.com/LMMMEng/OverLoCK), [timm](https://github.com/huggingface/pytorch-image-models), [MMDetection](https://github.com/open-mmlab/mmdetection), and [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) for sharing their work.

## Citation

If you find LOL useful in your research, please consider citing our paper.

```bibtex
@inproceedings{yu2027lol,
  title     = {{LOL}: A Lightweight Vision Backbone with Overview-Guided Context Integration},
  author    = {Yu, Muquan and Lou, Meng and Yu, Yizhou},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  url       = {https://arxiv.org/abs/2612.11260}
}
```
