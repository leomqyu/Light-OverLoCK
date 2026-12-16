import argparse
import json
import math
import os
from copy import deepcopy
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file
from timm.data import FastCollateMixup, ImageDataset, create_loader
from timm.optim import create_optimizer_v2
from timm.utils import ModelEmaV2, random_seed

from models import ARCH, LOL


def lr_at(epoch, cfg):
    if epoch < cfg["warmup_epochs"]:
        return cfg["warmup_lr"] + (cfg["lr"] - cfg["warmup_lr"]) * epoch / cfg["warmup_epochs"]
    phase = min(epoch / cfg["epochs"], 1.0)
    return cfg["min_lr"] + (cfg["lr"] - cfg["min_lr"]) * (1 + math.cos(math.pi * phase)) / 2


def training_data(folder, cfg, device, distributed, workers):
    collate = None
    if cfg["mixup"] or cfg["cutmix"]:
        collate = FastCollateMixup(mixup_alpha=cfg["mixup"], cutmix_alpha=cfg["cutmix"],
                                  label_smoothing=cfg["smoothing"], num_classes=1000)
    return create_loader(
        ImageDataset(str(folder)), input_size=(3, 224, 224), is_training=True,
        batch_size=cfg["batch_per_gpu"], interpolation="random", hflip=0.5,
        scale=(0.08, 1.0), ratio=(0.75, 4 / 3), auto_augment=cfg["auto_augment"],
        color_jitter=cfg["color_jitter"], re_prob=cfg["erase_prob"], re_mode="pixel",
        collate_fn=collate, use_prefetcher=True, device=device, num_workers=workers,
        distributed=distributed, persistent_workers=workers > 0,
    )


def objective(net, teacher, x, labels, epoch, cfg):
    out = net(x)
    smoothing = cfg["smoothing"] if labels.ndim == 1 else 0.0
    loss = F.cross_entropy(out["main"], labels, label_smoothing=smoothing)
    loss += cfg["aux_weight"] * F.cross_entropy(out["aux"], labels, label_smoothing=smoothing)
    if cfg["mesa"] and epoch >= cfg["mesa_start_epoch"]:
        with torch.no_grad():
            target = teacher(x).softmax(dim=-1)
        loss += cfg["mesa"] * F.cross_entropy(out["main"], target)
    return loss


@torch.no_grad()
def export(model, path):
    if path.exists():
        raise FileExistsError(path)
    inference = deepcopy(model).cpu().eval()
    if hasattr(inference, "aux_ctx_head"):
        del inference.aux_ctx_head
    inference.reparameterize_model()
    tensors = {name: p.detach().contiguous() for name, p in inference.named_parameters()}
    if not all(torch.isfinite(p).all() for p in tensors.values()):
        raise ValueError("Non-finite parameters")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=ARCH)
    parser.add_argument("train", type=Path, help="ImageNet training folder")
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    recipes = Path(__file__).resolve().parent / "scripts" / "recipes.json"
    settings = json.loads(recipes.read_text())
    cfg = {**settings["shared"], **settings[args.variant]}
    output = args.output / f"LOL-{args.variant}.safetensors"
    if output.exists():
        parser.error(f"{output} already exists")
    if not 0 <= cfg["epoch"] < cfg["epochs"] + cfg["cooldown_epochs"]:
        parser.error("Export epoch outside the training schedule")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    random_seed(cfg["seed"], rank)
    net = LOL(args.variant, auxiliary=True, drop_path_rate=cfg["drop_path"]).to(device)
    if world > 1:
        net = nn.SyncBatchNorm.convert_sync_batchnorm(net)
    optimizer = create_optimizer_v2(net, opt="adamw", lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    net = nn.parallel.DistributedDataParallel(net, device_ids=[device.index])
    ema = ModelEmaV2(net.module, decay=cfg["ema_decay"])
    scaler = torch.amp.GradScaler("cuda")
    loader = training_data(args.train, cfg, device, world > 1, args.workers)
    if len(loader) == 0:
        raise ValueError("Training data must fill at least one global batch")
    wd_steps = cfg["epochs"] * len(loader.dataset) // (world * cfg["batch_per_gpu"])
    decayed = [g for g in optimizer.param_groups if g["weight_decay"] > 0]
    for epoch in range(cfg["epochs"] + cfg["cooldown_epochs"]):
        if world > 1:
            loader.sampler.set_epoch(epoch)
        net.train()
        for group in optimizer.param_groups:
            group["lr"] = lr_at(epoch, cfg)
        for i, (images, labels) in enumerate(loader):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = objective(net, ema.module, images, labels, epoch, cfg)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(net.parameters(), cfg["clip_grad"])
            scaler.step(optimizer)
            scaler.update()
            ema.update(net.module)
            step = epoch * len(loader) + i
            for group in decayed:
                group["weight_decay"] = cfg["weight_decay"] * (
                    0.55 + 0.45 * math.cos(math.pi * step / wd_steps))
        if rank == 0:
            print(f"epoch={epoch} lr={lr_at(epoch, cfg):.7g} last_loss={loss.item():.4f}", flush=True)
            if epoch == cfg["epoch"]:
                chosen = ema.module if cfg["weights"] == "ema" else net.module
                export(chosen, output)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
