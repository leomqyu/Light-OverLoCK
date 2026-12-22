import argparse
import json
from pathlib import Path
import sys

import torch
from PIL import Image
from torchvision.models import ResNet50_Weights

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models import ARCH
from validate import validation_transform


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Classify an image with accelerated LOL inference.")
    parser.add_argument("device", choices=("cpu", "gpu"))
    parser.add_argument("variant", choices=ARCH)
    parser.add_argument("image", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--threads", type=int, default=4, help="CPU threads (default: 4)")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    weights = args.weights or ROOT / "weights" / f"LOL-{args.variant}.safetensors"
    for path in (weights, args.image):
        if not path.is_file():
            parser.error(f"File not found: {path}")

    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    recipes = json.loads((ROOT / "scripts" / "recipes.json").read_text())
    transform = validation_transform(recipes[args.variant]["crop_pct"])
    with Image.open(args.image) as image:
        x = transform(image.convert("RGB")).unsqueeze(0)

    if args.device == "cpu":
        from models.ops.cpu.strict import FP32Classifier

        logits = FP32Classifier(args.variant, weights)(x)
    else:
        from models.ops.gpu.cuda.operators import gpu_session

        with gpu_session(args.variant, weights) as (classifier, _):
            logits = classifier(x.to("cuda", memory_format=torch.channels_last)).cpu()

    labels = ResNet50_Weights.DEFAULT.meta["categories"]
    scores, indices = logits[0].float().softmax(0).topk(5)
    for idx, score in zip(indices.tolist(), scores.tolist()):
        print(f"{idx:3d}  {labels[idx]:25s}  {score:.2%}")


if __name__ == "__main__":
    main()
