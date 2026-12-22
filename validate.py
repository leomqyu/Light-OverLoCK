import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

from models import ARCH, load_classifier


def validation_transform(crop_pct):
    return transforms.Compose([
        transforms.Resize(int(224 / crop_pct), interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def validation_dataset(folder, variant):
    recipes = Path(__file__).resolve().parent / "scripts" / "recipes.json"
    crop_pct = json.loads(recipes.read_text())[variant]["crop_pct"]
    return datasets.ImageFolder(folder, validation_transform(crop_pct)), crop_pct


@torch.inference_mode()
def evaluate(model, loader, device):
    counts = torch.zeros(2, dtype=torch.int64, device=device)
    for images, target in loader:
        logits = model(images.to(device))
        matches = logits.topk(5, dim=1).indices.eq(target.to(device)[:, None])
        counts[0] += matches[:, 0].sum()
        counts[1] += matches.any(1).sum()
    return counts.tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=ARCH)
    parser.add_argument("weights", type=Path)
    parser.add_argument("val", type=Path, help="Validation directory with one folder per class")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    dataset, crop_pct = validation_dataset(args.val, args.variant)
    if len(dataset.classes) != 1000 or len(dataset) != 50000:
        parser.error("Expected 50,000 ImageNet-1K validation images across 1,000 classes.")
    model = load_classifier(args.variant, args.weights)
    model.reparameterize_model().to(args.device)
    if args.device == "cpu":
        for layer in model.modules():
            if isinstance(layer, torch.nn.Conv2d):
                layer.to(memory_format=torch.channels_last)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers)
    a, b = evaluate(model, loader, args.device)
    print(f"LOL-{args.variant}  crop={crop_pct}  n={len(dataset)}  "
          f"Top-1={100*a/len(dataset):.3f}%  Top-5={100*b/len(dataset):.3f}%")


if __name__ == "__main__":
    main()
