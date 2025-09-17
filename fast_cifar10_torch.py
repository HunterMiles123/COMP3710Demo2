#!/usr/bin/env python
"""
Fast CIFAR-10 classifier (PyTorch) inspired by DAWNBench-style setups
- Custom WideResNet implementation (no torchvision pre-built models)
- Mixed precision (AMP), cosine LR with warmup, label smoothing, EMA
- Optional RandAugment, CutMix/MixUp, Cutout
- DDP support via torchrun / SLURM

Typical >93% accuracy recipe (single GPU, e.g. A100/L4/4090):
    python fast_cifar10_torch.py \
        --epochs 120 --widen 2 --batch-size 512 --amp 1 \
        --randaugment 1 --cutout 16 --cutmix 1 --ema 1 \
        --workers 8 --channels-last 1

Demo (single quick epoch for cluster demo):
    python fast_cifar10_torch.py --epochs 1 --demo --amp 1

DDP (2 GPUs on one node):
    torchrun --nproc_per_node=2 fast_cifar10_torch.py --epochs 120 --amp 1 --ema 1

Author: You (custom architecture; no pre-built model usage)
"""
from __future__ import annotations
import os, math, time, random, argparse
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from torchvision import datasets, transforms

# ------------------------- Utilities -------------------------

def setup_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def print_rank0(*args, **kwargs):
    if not is_distributed() or dist.get_rank() == 0:
        print(*args, **kwargs)


# ------------------------- Model: WideResNet (CIFAR) -------------------------
# Minimal, clean, custom implementation (no torchvision.models)

class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride, drop_rate=0.0):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.dropout = nn.Dropout(p=drop_rate) if drop_rate > 0 else nn.Identity()
        self.equal_in_out = (in_ch == out_ch)
        self.shortcut = nn.Identity() if self.equal_in_out else nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)

    def forward(self, x):
        out = F.relu(self.bn1(x), inplace=True)
        out = self.conv1(out)
        out = F.relu(self.bn2(out), inplace=True)
        out = self.dropout(out)
        out = self.conv2(out)
        res = x if self.equal_in_out else self.shortcut(x)
        return out + res


class NetworkBlock(nn.Module):
    def __init__(self, nb_layers, in_ch, out_ch, block, stride, drop_rate):
        super().__init__()
        layers = []
        for i in range(nb_layers):
            s = stride if i == 0 else 1
            layers.append(block(in_ch if i == 0 else out_ch, out_ch, s, drop_rate))
        self.layer = nn.Sequential(*layers)

    def forward(self, x):
        return self.layer(x)


class WideResNet(nn.Module):
    def __init__(self, depth=28, widen_factor=2, num_classes=10, drop_rate=0.0):
        super().__init__()
        assert (depth - 4) % 6 == 0, "depth should be 6n+4"
        n = (depth - 4) // 6
        k = widen_factor
        n_stages = [16, 16*k, 32*k, 64*k]

        self.conv1 = nn.Conv2d(3, n_stages[0], 3, padding=1, bias=False)
        self.block1 = NetworkBlock(n, n_stages[0], n_stages[1], BasicBlock, 1, drop_rate)
        self.block2 = NetworkBlock(n, n_stages[1], n_stages[2], BasicBlock, 2, drop_rate)
        self.block3 = NetworkBlock(n, n_stages[2], n_stages[3], BasicBlock, 2, drop_rate)
        self.bn = nn.BatchNorm2d(n_stages[3])
        self.fc = nn.Linear(n_stages[3], num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    def forward(self, x):
        out = self.conv1(x)
        out = self.block1(out)
        out = self.block2(out)
        out = self.block3(out)
        out = F.relu(self.bn(out), inplace=True)
        out = F.adaptive_avg_pool2d(out, 1).squeeze(-1).squeeze(-1)
        return self.fc(out)


# ------------------------- Data Augmentation -------------------------
class Cutout(object):
    def __init__(self, mask_size: int):
        self.mask_size = mask_size

    def __call__(self, img):
        # img: tensor CxHxW in [0,1]
        if self.mask_size <= 0:
            return img
        c, h, w = img.shape
        y = random.randint(0, h - 1)
        x = random.randint(0, w - 1)
        y1 = max(0, y - self.mask_size // 2)
        y2 = min(h, y + self.mask_size // 2)
        x1 = max(0, x - self.mask_size // 2)
        x2 = min(w, x + self.mask_size // 2)
        img[:, y1:y2, x1:x2] = 0
        return img


def get_transforms(args):
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    train_list = [
        transforms.RandomCrop(32, padding=4, padding_mode='reflect'),
        transforms.RandomHorizontalFlip(),
    ]
    if args.randaugment:
        # (N, M) default to (2, 9) which works well on CIFAR-10
        train_list.append(transforms.RandAugment(num_ops=2, magnitude=9))
    train_list += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    if args.cutout > 0:
        train_list.append(Cutout(args.cutout))

    test_tfms = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    train_tfms = transforms.Compose(train_list)
    return train_tfms, test_tfms


# ------------------------- MixUp / CutMix -------------------------
@dataclass
class MixArgs:
    mixup_alpha: float = 0.2
    cutmix_alpha: float = 1.0
    mix_p: float = 0.5  # probability to apply either mixup or cutmix


def rand_bbox(size, lam):
    # size: (B, C, H, W)
    W = size[3]
    H = size[2]
    cut_rat = math.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    cx = random.randint(0, W - 1)
    cy = random.randint(0, H - 1)
    x1 = max(cx - cut_w // 2, 0)
    y1 = max(cy - cut_h // 2, 0)
    x2 = min(cx + cut_w // 2, W)
    y2 = min(cy + cut_h // 2, H)
    return x1, y1, x2, y2

def maybe_apply_mix(x, y, mix_args: MixArgs, device):
    if random.random() > mix_args.mix_p:
        return x, y, None  # no mix
    use_cutmix = random.random() < 0.5
    if use_cutmix and mix_args.cutmix_alpha > 0:
        lam = torch.distributions.Beta(mix_args.cutmix_alpha, mix_args.cutmix_alpha).sample([]).item()
        rand_index = torch.randperm(x.size(0), device=device)
        target_a = y
        target_b = y[rand_index]
        x1, y1, x2, y2 = rand_bbox(x.size(), lam)
        x[:, :, y1:y2, x1:x2] = x[rand_index, :, y1:y2, x1:x2]
        # adjust lambda to exactly match pixel ratio
        lam = 1 - ((x2 - x1) * (y2 - y1) / (x.size(2) * x.size(3)))
        return x, (target_a, target_b, lam), 'cutmix'
    elif mix_args.mixup_alpha > 0:
        lam = torch.distributions.Beta(mix_args.mixup_alpha, mix_args.mixup_alpha).sample([]).item()
        rand_index = torch.randperm(x.size(0), device=device)
        target_a = y
        target_b = y[rand_index]
        x = lam * x + (1 - lam) * x[rand_index, :]
        return x, (target_a, target_b, lam), 'mixup'
    else:
        return x, y, None


# ------------------------- EMA -------------------------
class ModelEMA:
    def __init__(self, model: nn.Module, decay=0.9999, device=None):
        self.ema = self._clone_model(model).to(device if device is not None else next(model.parameters()).device)
        self.ema.eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def _clone_model(self, model):
        ema = type(model)(**getattr(model, 'init_args', {})) if hasattr(model, 'init_args') else None
        if ema is None:
            # Fallback: deep copy state dict into same arch instance
            ema = type(model).__new__(type(model))
            type(model).__init__(ema, **{})
        ema.load_state_dict(model.state_dict())
        return ema

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if k in msd:
                v.copy_(v * d + msd[k] * (1. - d))


# ------------------------- Training / Eval -------------------------

def adjust_learning_rate(optimizer, epoch, step, steps_per_epoch, base_lr, warmup_epochs, total_epochs):
    if epoch < warmup_epochs:
        lr = base_lr * float(epoch * steps_per_epoch + step + 1) / float(warmup_epochs * steps_per_epoch)
    else:
        # cosine decay from base_lr to 0
        e = epoch + step / steps_per_epoch
        lr = 0.5 * base_lr * (1 + math.cos(math.pi * (e - warmup_epochs) / (total_epochs - warmup_epochs)))
    for pg in optimizer.param_groups:
        pg['lr'] = lr
    return lr


def accuracy(output, target, topk=(1,)):
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.reshape(1, -1))
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


# ------------------------- Main -------------------------

def main():
    p = argparse.ArgumentParser(description='Fast CIFAR-10 (PyTorch, custom WRN)')
    p.add_argument('--epochs', type=int, default=120)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--depth', type=int, default=28)
    p.add_argument('--widen', type=int, default=2)
    p.add_argument('--dropout', type=float, default=0.0)
    p.add_argument('--lr', type=float, default=0.2, help='Base LR for global batch 256; scaled by batch_size/256')
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--momentum', type=float, default=0.9)
    p.add_argument('--weight-decay', type=float, default=5e-4)
    p.add_argument('--label-smoothing', type=float, default=0.1)
    p.add_argument('--randaugment', type=int, default=1)
    p.add_argument('--cutout', type=int, default=16)
    p.add_argument('--mixup', type=float, default=0.2)
    p.add_argument('--cutmix', type=float, default=1.0)
    p.add_argument('--workers', type=int, default=max(2, os.cpu_count() // 2))
    p.add_argument('--amp', type=int, default=1)
    p.add_argument('--ema', type=int, default=1)
    p.add_argument('--ema-decay', type=float, default=0.9999)
    p.add_argument('--channels-last', type=int, default=1)
    p.add_argument('--compile', type=int, default=0, help='use torch.compile if available (may add startup time)')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--data', type=str, default='./data')
    p.add_argument('--output', type=str, default='./checkpoints')
    p.add_argument('--eval-only', action='store_true')
    p.add_argument('--demo', action='store_true', help='run a single fast epoch / quick verification')
    p.add_argument('--gpu-only', action='store_true', help='raise error if no GPU found')

    args = p.parse_args()

    setup_seed(args.seed)

    # Distributed init (torchrun)
    local_rank = int(os.environ.get('LOCAL_RANK', -1))
    if local_rank != -1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.gpu_only and device.type != 'cuda':
        raise RuntimeError('--gpu-only was set but CUDA device not found. Check drivers/CUDA/cuDNN.')

    torch.backends.cudnn.benchmark = True
    try:
        torch.set_float32_matmul_precision('high')
    except Exception:
        pass

    if not os.path.isdir(args.output):
        if not is_distributed() or dist.get_rank() == 0:
            os.makedirs(args.output, exist_ok=True)
    if args.demo:
        # lighter settings for quick run
        args.epochs = max(1, min(args.epochs, 1))
        args.randaugment = 0
        args.cutout = 0
        args.mixup = 0.0
        args.cutmix = 0.0

    train_tfms, test_tfms = get_transforms(args)

    # Datasets
    train_set = datasets.CIFAR10(root=args.data, train=True, download=True if (not is_distributed() or dist.get_rank()==0) else False, transform=train_tfms)
    test_set = datasets.CIFAR10(root=args.data, train=False, download=True if (not is_distributed() or dist.get_rank()==0) else False, transform=test_tfms)

    if is_distributed():
        dist.barrier()

    # Samplers & Loaders
    train_sampler = DistributedSampler(train_set, shuffle=True) if is_distributed() else None
    test_sampler = DistributedSampler(test_set, shuffle=False) if is_distributed() else None

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=min(1024, args.batch_size),
        shuffle=False,
        sampler=test_sampler,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )

    # Model
    model = WideResNet(depth=args.depth, widen_factor=args.widen, num_classes=10, drop_rate=args.dropout)
    model.init_args = dict(depth=args.depth, widen_factor=args.widen, num_classes=10, drop_rate=args.dropout)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    model.to(device)

    if args.compile and hasattr(torch, 'compile'):
        model = torch.compile(model)  # may increase startup time; often helps later

    if is_distributed():
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, broadcast_buffers=False)

    # Optimizer & loss
    effective_bs = args.batch_size * (dist.get_world_size() if is_distributed() else 1)
    base_lr = args.lr * (effective_bs / 256.0)

    optimizer = torch.optim.SGD(model.parameters(), lr=base_lr, momentum=args.momentum, weight_decay=args.weight_decay, nesterov=True)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing).to(device)

    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == 'cuda')
    ema = ModelEMA(model.module if is_distributed() else model, decay=args.ema_decay, device=device) if args.ema else None

    start_epoch = 0

    # Training
    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        model.train()
        if isinstance(model, DDP):
            net = model.module
        else:
            net = model

        mix_args = MixArgs(mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, mix_p=0.5)
        steps_per_epoch = len(train_loader)
        t0 = time.time()
        running_loss = 0.0
        running_acc = 0.0

        for step, (images, targets) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            lr_now = adjust_learning_rate(optimizer, epoch, step, steps_per_epoch, base_lr, args.warmup, args.epochs)
            #use_mix = (epoch >= args.warmup)
            #images, targets_mixed, mix_kind = (maybe_apply_mix(images, targets, mix_args, device)
                #if use_mix else (images, targets, None))
            # maybe apply mixup/cutmix
            images, targets_mixed, mix_kind = maybe_apply_mix(images, targets, mix_args, device)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=args.amp and device.type == 'cuda'):
                outputs = model(images)
                if isinstance(targets_mixed, tuple):
                    ta, tb, lam = targets_mixed
                    loss = lam * criterion(outputs, ta) + (1 - lam) * criterion(outputs, tb)
                    # accuracy computed on hard labels (ta) just for logging
                    acc1, = accuracy(outputs, targets, topk=(1,))
                else:
                    loss = criterion(outputs, targets)
                    acc1, = accuracy(outputs, targets, topk=(1,))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update(model.module if is_distributed() else model)

            running_loss += loss.item()
            running_acc += acc1.item()

        epoch_time = time.time() - t0
        if not is_distributed() or dist.get_rank() == 0:
            print(f"Epoch {epoch+1}/{args.epochs} | lr={lr_now:.5f} | loss={running_loss/steps_per_epoch:.4f} | "
                f"train@1={running_acc/steps_per_epoch:.2f}% | time={epoch_time:.1f}s")

        # quick eval each epoch (cheap on CIFAR-10)
        top1 = evaluate(ema.ema if ema is not None else (model.module if is_distributed() else model), test_loader, device)
        if not is_distributed() or dist.get_rank() == 0:
            print(f"  val@1={top1:.2f}%")

        if args.demo:
            break  # only one epoch if demo

    if not is_distributed() or dist.get_rank() == 0:
        print('Training complete.')

    if is_distributed():
        dist.barrier()


def evaluate(model: nn.Module, loader: DataLoader, device):
    model.eval()
    top1_sum = 0.0
    n = 0
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=device.type == 'cuda'):
                outputs = model(images)
            acc1, = accuracy(outputs, targets, topk=(1,))
            b = images.size(0)
            top1_sum += acc1.item() * b
            n += b
    return top1_sum / n


if __name__ == '__main__':
    main()


# Notes to self

# For training under 30minutes of >93% accuracy run:
# python fast_cifar10_torch.py --epochs 40 --widen 2 --batch-size 256 --lr 0.1 --warmup 5 --randaugment 0 --cutout 0 --mixup 0 --cutmix 0 --ema 0 --amp 1 --channels-last 0

# For training on a single epoch (run for demo), run:
# python fast_cifar10_torch.py --epochs 1 --demo --amp 1