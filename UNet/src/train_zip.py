#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Обучение сегментации филаментов прямо из ZIP-архивов (без распаковки).

Модель: компактная U-Net с bottleneck-памятью между кадрами клипа
(Temporal Memory Attention). Цели: mask.tif (канал 0) и centerline.tif (канал 1).

Примеры:
    # Быстрый smoke-тест
    python train_zip.py --data-dir data --out-dir runs/smoke --epochs 1 ^
        --batch-size 1 --clip-length 2 --image-size 128 --base-channels 8 ^
        --heads 2 --memory-slots 2 --max-train-steps 1 --max-val-steps 1

    # Обычное обучение
    python train_zip.py --data-dir data --out-dir runs/baseline --epochs 15 ^
        --batch-size 2 --clip-length 4 --image-size 256 --base-channels 32

Архивы делятся на train/val/test по последовательностям (стратифицированно
по плотности и SNR); test при обучении не используется.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from filament_data import (
    ZipFilamentDataset,
    discover_sequences,
    make_kfold_splits,
    make_splits,
    print_split_summary,
    split_to_json,
)
from filament_model import FilamentUNetMemory, SegmentationLoss, build_model

HISTORY_FIELDS = [
    "epoch", "train_loss", "train_mask", "train_center",
    "val_loss", "val_dice_mask", "val_dice_center",
    "val_iou_mask", "val_iou_center", "lr", "time_sec",
    "train_mem_aux", "train_temporal", "aux_orientation", "aux_dist",
    "aux_boundary", "aux_crossing", "aux_deep",
]


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Обучение сегментации филаментов прямо из ZIP-архивов",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-dir", default="data", help="каталог с ZIP-архивами")
    p.add_argument("--out-dir", default="runs/filament_seg", help="каталог результатов")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--clip-length", type=int, default=4, help="кадров в клипе (память)")
    p.add_argument("--image-size", type=int, default=256, help="кроп, кратен 32")
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--heads", type=int, default=4, help="голов attention в памяти")
    p.add_argument("--memory-slots", type=int, default=3,
                   help="сколько прошлых кадров хранить в памяти (0 — отключить)")
    p.add_argument("--memory-mode", choices=["attention", "gru", "bigru"], default="attention",
                   help="тип временной памяти: attention (банк токенов) или "
                        "gru (ConvGRU на /8 + прогноз прошлого кадра)")
    p.add_argument("--gru-channels", type=int, default=32,
                   help="число каналов состояния ConvGRU (memory-mode gru)")
    p.add_argument("--mem-aux-weight", type=float, default=0.25,
                   help="вес вспомогательной потери предсказания прошлого кадра (gru)")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--aux-weight", type=float, default=0.5,
                   help="вес вспомогательной центральной линии")
    p.add_argument("--pos-weight-mask", type=float, default=5.0)
    p.add_argument("--pos-weight-center", type=float, default=20.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--cache-sequences", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--val-clip-stride", type=int, default=0,
                   help="шаг val-клипов; 0 = равен clip-length")
    p.add_argument("--p-low", type=float, default=1.0,
                   help="нижний перцентиль нормализации кадра")
    p.add_argument("--p-high", type=float, default=99.0,
                   help="верхний перцентиль нормализации кадра")
    p.add_argument("--max-train-steps", type=int, default=0,
                   help="ограничить число шагов обучения за эпоху (0 — без лимита)")
    p.add_argument("--max-val-steps", type=int, default=0)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--no-amp", action="store_true",
                   help="отключить mixed precision на CUDA")
    p.add_argument("--resume", default=None, help="путь к checkpoint .pt (продолжить обучение с optimizer/scheduler)")
    p.add_argument("--init-from", default=None,
                   help="инициализировать веса из checkpoint (например, fine-tune 512 из модели 256)")

    # --- архитектура и smp ---
    p.add_argument("--arch", choices=["unet", "smp_unet", "smp_unetpp", "smp_fpn", "smp_manet"],
                   default="unet", help="архитектура модели (smp_* — предобученные энкодеры)")
    p.add_argument("--encoder-name", default="efficientnet-b3",
                   help="энкодер timm для smp_* (efficientnet-b3, convnext_tiny, ...)")
    p.add_argument("--encoder-weights", default="imagenet",
                   help="веса энкодера smp: imagenet или none")
    p.add_argument("--multiscale-memory", action="store_true",
                   help="дополнительная ConvGRU-память на /16")
    p.add_argument("--deep-supervision", action="store_true",
                   help="вспомогательные головы на /2 и /4")
    p.add_argument("--extra-heads", nargs="*", default=[],
                   choices=["orientation", "dist", "boundary", "crossing"],
                   help="дополнительные головы (поле ориентации, расстояние, граница, пересечения)")
    p.add_argument("--center-loss", choices=["bce_dice", "tversky", "focal_tversky"],
                   default="bce_dice", help="функция потерь для центральной линии")
    p.add_argument("--tversky-alpha", type=float, default=0.3,
                   help="вес FP в (focal) Tversky")
    p.add_argument("--tversky-beta", type=float, default=0.7,
                   help="вес FN в (focal) Tversky")
    p.add_argument("--tversky-gamma", type=float, default=0.75,
                   help="фокус-степень (focal) Tversky")
    p.add_argument("--cldice-weight", type=float, default=0.0,
                   help="вес soft-clDice лосса для центральной линии")
    p.add_argument("--temporal-weight", type=float, default=0.0,
                   help="вес temporal consistency лосса между соседними кадрами")
    p.add_argument("--deep-weight", type=float, default=0.25,
                   help="вес deep supervision")
    p.add_argument("--orientation-weight", type=float, default=0.20)
    p.add_argument("--dist-weight", type=float, default=0.10)
    p.add_argument("--boundary-weight", type=float, default=0.20)
    p.add_argument("--crossing-weight", type=float, default=0.20)
    p.add_argument("--ema-decay", type=float, default=0.0,
                   help="EMA весов (0 — отключено)")
    # --- данные ---
    p.add_argument("--aug-level", choices=["basic", "strong"], default="basic",
                   help="уровень аугментаций: basic или strong (аффинные, blur, Poisson, фон)")
    p.add_argument("--hard-mining", action="store_true",
                   help="взвешивать клипы по сложности (плотность/пересечения)")
    p.add_argument("--n-folds", type=int, default=1,
                   help="число фолдов для кросс-валидации (1 — обычный split)")
    p.add_argument("--fold", type=int, default=0,
                   help="номер val-фолда при --n-folds > 1")
    return p


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model, loader, optimizer, criterion, device, epoch, args, scaler, use_amp,
    ema_model=None, ema_decay=0.0,
):
    model.train()
    loader.dataset.set_epoch(epoch)
    keys = ("loss", "mask", "center", "mem_aux", "temporal",
            "aux_orientation", "aux_dist", "aux_boundary", "aux_crossing", "aux_deep")
    total = {k: 0.0 for k in keys}
    n_samples = 0
    t0 = time.time()
    want_aux = bool(getattr(model, "has_aux_outputs", False) or getattr(model, "has_mem_aux", False))

    for step, (inputs, targets) in enumerate(loader):
        if args.max_train_steps and step >= args.max_train_steps:
            break
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        amp_ctx = (
            torch.amp.autocast(device_type="cuda", enabled=True)
            if use_amp
            else contextlib.nullcontext()
        )
        with amp_ctx:
            if want_aux:
                out = model(inputs, return_aux=True)
                if isinstance(out, tuple):
                    logits, aux_raw = out
                else:
                    logits, aux_raw = out, None
            else:
                logits, aux_raw = model(inputs), None
            if isinstance(aux_raw, dict):
                mem_aux = aux_raw.get("mem_aux")
                aux_dict = aux_raw if getattr(model, "has_aux_outputs", False) else None
            else:
                mem_aux = aux_raw
                aux_dict = None
            losses = criterion(logits, targets, mem_aux=mem_aux, aux=aux_dict)
            loss = losses["loss"]

        if scaler is not None:
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        if ema_model is not None and ema_decay > 0.0:
            with torch.no_grad():
                for pe, p_cur in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(ema_decay).add_(p_cur, alpha=1.0 - ema_decay)
                for be, b_cur in zip(ema_model.buffers(), model.buffers()):
                    be.copy_(b_cur)

        bs = inputs.size(0)
        n_samples += bs
        for k in keys:
            if k in losses:
                total[k] += float(losses[k].detach().item()) * bs

        if args.log_every > 0 and (step == 0 or (step + 1) % args.log_every == 0):
            extra_parts = []
            if total["mem_aux"] > 0:
                extra_parts.append(f"mem_aux {total['mem_aux'] / n_samples:.4f}")
            if total["temporal"] > 0:
                extra_parts.append(f"temporal {total['temporal'] / n_samples:.4f}")
            if any(total[k] > 0 for k in ("aux_orientation", "aux_dist", "aux_boundary", "aux_crossing", "aux_deep")):
                extra_parts.append(
                    "aux " + " ".join(
                        f"{k[4:]}={total[k] / n_samples:.3f}"
                        for k in ("aux_orientation", "aux_dist", "aux_boundary", "aux_crossing", "aux_deep")
                        if total[k] > 0
                    )
                )
            extra = (" | " + " | ".join(extra_parts)) if extra_parts else ""
            print(
                f"  эпоха {epoch + 1}: шаг {step + 1} | "
                f"loss {total['loss'] / n_samples:.4f} | "
                f"mask {total['mask'] / n_samples:.4f} | "
                f"center {total['center'] / n_samples:.4f}{extra}",
                flush=True,
            )

    if n_samples == 0:
        raise RuntimeError("Не получено ни одного обучающего батча")
    return {**{k: total[k] / n_samples for k in keys}, "time": time.time() - t0}


@torch.no_grad()
def evaluate(model, loader, criterion, device, args, use_amp=False):
    model.eval()
    total_loss = 0.0
    n_samples = 0
    inter = np.zeros(2, dtype=np.float64)
    pred_sum = np.zeros(2, dtype=np.float64)
    gt_sum = np.zeros(2, dtype=np.float64)
    t0 = time.time()

    for step, (inputs, targets) in enumerate(loader):
        if args.max_val_steps and step >= args.max_val_steps:
            break
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        amp_ctx = (
            torch.amp.autocast(device_type="cuda", enabled=True)
            if use_amp
            else contextlib.nullcontext()
        )
        with amp_ctx:
            logits = model(inputs)
            losses = criterion(logits, targets)

        probs = torch.sigmoid(logits.float())
        bs = inputs.size(0)
        n_samples += bs
        total_loss += float(losses["loss"].item()) * bs

        for c in range(2):
            pred = probs[:, :, c] > 0.5
            gt = targets[:, :, c] > 0.5
            inter[c] += float((pred & gt).sum().item())
            pred_sum[c] += float(pred.sum().item())
            gt_sum[c] += float(gt.sum().item())

    if n_samples == 0:
        raise RuntimeError("Не получено ни одного валидационного батча")

    dice = 2.0 * inter / np.maximum(pred_sum + gt_sum, 1e-9)
    iou = inter / np.maximum(pred_sum + gt_sum - inter, 1e-9)
    return {
        "loss": total_loss / n_samples,
        "dice_mask": float(dice[0]),
        "dice_center": float(dice[1]),
        "iou_mask": float(iou[0]),
        "iou_center": float(iou[1]),
        "time": time.time() - t0,
    }


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_score, args,
                    model_config, metrics):
    ckpt = {
        "format_version": 1,
        "epoch": int(epoch),
        "best_score": float(best_score),
        "model_config": model_config,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "metrics": metrics,
        "args": vars(args),
        "torch_version": torch.__version__,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, path)


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass

    parser = parse_args()
    args = parser.parse_args(argv)

    if args.image_size < 32 or args.image_size % 32 != 0:
        parser.error("--image-size должен быть >= 32 и кратен 32")
    if args.clip_length < 1:
        parser.error("--clip-length должен быть >= 1")
    if args.memory_slots < 0:
        parser.error("--memory-slots должен быть >= 0")
    if args.base_channels < 4 or args.base_channels % 4 != 0:
        parser.error("--base-channels должен быть >= 4 и кратен 4")
    if (8 * args.base_channels) % args.heads != 0:
        parser.error("(8 * base_channels) должно делиться на --heads")
    if args.batch_size < 1 or args.epochs < 1:
        parser.error("--batch-size и --epochs должны быть >= 1")
    if args.n_folds < 1:
        parser.error("--n-folds должен быть >= 1")
    if args.resume and args.init_from:
        parser.error("--resume и --init-from нельзя использовать одновременно")
    if args.n_folds > 1 and not 0 <= args.fold < args.n_folds:
        parser.error("--fold должен быть в [0, --n-folds)")

    seed_everything(args.seed)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    if args.device == "cuda" and not torch.cuda.is_available():
        print("Ошибка: CUDA недоступна", file=sys.stderr)
        return 1
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"Устройство: {device}, torch {torch.__version__}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps({**vars(args), "resolved_device": str(device)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    sequences = discover_sequences(args.data_dir)
    if args.n_folds > 1:
        splits = make_kfold_splits(
            sequences, n_folds=args.n_folds, fold=args.fold,
            split_seed=args.split_seed,
        )
        print(f"K-fold: fold {args.fold + 1}/{args.n_folds}")
    else:
        splits = make_splits(sequences, split_seed=args.split_seed)
    (out_dir / "split.json").write_text(
        json.dumps(split_to_json(splits, args.split_seed), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("Разбиение по последовательностям:")
    print_split_summary(splits)

    train_ds = ZipFilamentDataset(
        splits["train"],
        clip_len=args.clip_length,
        image_size=args.image_size,
        augment=True,
        clip_stride=1,
        seed=args.seed,
        p_low=args.p_low,
        p_high=args.p_high,
        cache_size=args.cache_sequences,
        aug_level=args.aug_level,
        hard_mining=args.hard_mining,
    )
    val_stride = args.val_clip_stride if args.val_clip_stride > 0 else args.clip_length
    val_ds = ZipFilamentDataset(
        splits["val"],
        clip_len=args.clip_length,
        image_size=args.image_size,
        augment=False,
        clip_stride=val_stride,
        seed=args.seed,
        p_low=args.p_low,
        p_high=args.p_high,
        cache_size=args.cache_sequences,
    )

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,  # порядок задаёт dataset.set_epoch(), клипы одной записи рядом
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    model_config = {
        "in_channels": 1,
        "out_channels": 2,
        "base_channels": args.base_channels,
        "heads": args.heads,
        "memory_slots": args.memory_slots,
        "dropout": args.dropout,
    }
    if args.arch != "unet":
        model_config = {
            "arch": args.arch,
            "in_channels": 1,
            "out_channels": 2,
            "encoder_name": args.encoder_name,
            "encoder_weights": None if str(args.encoder_weights).lower() in ("", "none", "null") else args.encoder_weights,
        }
        if args.deep_supervision:
            model_config["deep_supervision"] = True
        if args.extra_heads:
            model_config["extra_heads"] = list(args.extra_heads)
    else:
        if args.memory_mode != "attention":
            model_config["memory_type"] = args.memory_mode
        if args.memory_mode in ("gru", "bigru"):
            model_config["gru_channels"] = args.gru_channels
            if args.multiscale_memory:
                model_config["multiscale_memory"] = True
        if args.deep_supervision:
            model_config["deep_supervision"] = True
        if args.extra_heads:
            model_config["extra_heads"] = list(args.extra_heads)
    model = build_model(model_config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Модель: {n_params / 1e6:.2f} млн параметров | {model_config}")
    print(f"Клипов: train {len(train_ds)}, val {len(val_ds)} "
          f"(клип {args.clip_length} кадров, кроп {args.image_size})")

    criterion = SegmentationLoss(
        aux_weight=args.aux_weight,
        pos_weight_mask=args.pos_weight_mask,
        pos_weight_center=args.pos_weight_center,
        mem_aux_weight=args.mem_aux_weight,
        center_loss=args.center_loss,
        tversky_alpha=args.tversky_alpha,
        tversky_beta=args.tversky_beta,
        tversky_gamma=args.tversky_gamma,
        cldice_weight=args.cldice_weight,
        temporal_weight=args.temporal_weight,
        deep_weight=args.deep_weight,
        head_weights={
            "orientation": args.orientation_weight,
            "dist": args.dist_weight,
            "boundary": args.boundary_weight,
            "crossing": args.crossing_weight,
        },
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.05
    )

    start_epoch = 0
    best_score = -1.0
    if args.init_from:
        init_ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        init_state = init_ckpt.get("model_state", init_ckpt)
        if all(k.startswith("module.") for k in init_state):
            init_state = {k[len("module."):]: v for k, v in init_state.items()}
        model.load_state_dict(init_state, strict=True)
        print(f"Веса модели инициализированы из {args.init_from} (fine-tune с эпохи 1)")
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        saved_cfg = ckpt.get("model_config")
        if saved_cfg and saved_cfg != model_config:
            print(
                "Ошибка: model_config checkpoint не совпадает с аргументами:\n"
                f"  checkpoint: {saved_cfg}\n  args:       {model_config}",
                file=sys.stderr,
            )
            return 1
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if ckpt.get("scheduler_state") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        best_score = float(ckpt.get("best_score", -1.0))
        print(f"Продолжение обучения с эпохи {start_epoch + 1} (best_score={best_score:.4f})")

    ema_model = None
    if args.ema_decay > 0.0:
        ema_model = copy.deepcopy(model)
        ema_model.eval()
        print(f"EMA включена: decay={args.ema_decay}")

    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_amp else None

    history_path = out_dir / "history.csv"
    if not (args.resume and history_path.exists()):
        with open(history_path, "w", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=HISTORY_FIELDS).writeheader()

    ckpt_dir = out_dir / "checkpoints"
    for epoch in range(start_epoch, args.epochs):
        print(f"\n=== Эпоха {epoch + 1}/{args.epochs} ===")
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch, args, scaler, use_amp,
            ema_model=ema_model, ema_decay=args.ema_decay,
        )
        eval_model = ema_model if ema_model is not None else model
        val_metrics = evaluate(eval_model, val_loader, criterion, device, args, use_amp)
        scheduler.step()

        score = 0.7 * val_metrics["dice_mask"] + 0.3 * val_metrics["dice_center"]
        lr = optimizer.param_groups[0]["lr"]
        print(
            f"Эпоха {epoch + 1}: train_loss={train_metrics['loss']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"Dice(mask)={val_metrics['dice_mask']:.4f} | "
            f"Dice(center)={val_metrics['dice_center']:.4f} | "
            f"IoU(mask)={val_metrics['iou_mask']:.4f} | lr={lr:.2e} | "
            f"время {train_metrics['time'] + val_metrics['time']:.1f} с",
            flush=True,
        )

        row = {
            "epoch": epoch + 1,
            "train_loss": train_metrics["loss"],
            "train_mask": train_metrics["mask"],
            "train_center": train_metrics["center"],
            "val_loss": val_metrics["loss"],
            "val_dice_mask": val_metrics["dice_mask"],
            "val_dice_center": val_metrics["dice_center"],
            "val_iou_mask": val_metrics["iou_mask"],
            "val_iou_center": val_metrics["iou_center"],
            "lr": lr,
            "time_sec": train_metrics["time"] + val_metrics["time"],
            "train_mem_aux": train_metrics.get("mem_aux", 0.0),
            "train_temporal": train_metrics.get("temporal", 0.0),
            "aux_orientation": train_metrics.get("aux_orientation", 0.0),
            "aux_dist": train_metrics.get("aux_dist", 0.0),
            "aux_boundary": train_metrics.get("aux_boundary", 0.0),
            "aux_crossing": train_metrics.get("aux_crossing", 0.0),
            "aux_deep": train_metrics.get("aux_deep", 0.0),
        }
        with open(history_path, "a", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=HISTORY_FIELDS).writerow(row)

        metrics = {**train_metrics, **val_metrics, "score": score}
        save_model = ema_model if ema_model is not None else model
        save_checkpoint(
            ckpt_dir / "last.pt", save_model, optimizer, scheduler,
            epoch, best_score, args, model_config, metrics,
        )
        if score > best_score:
            best_score = score
            save_checkpoint(
                ckpt_dir / "best.pt", save_model, optimizer, scheduler,
                epoch, best_score, args, model_config, metrics,
            )
            print(f"  Новый лучший checkpoint: score={best_score:.4f} -> {ckpt_dir / 'best.pt'}")

    print(f"\nГотово. Результаты: {out_dir.resolve()}")
    print(f"  best checkpoint: {ckpt_dir / 'best.pt'}")
    print(f"  история:         {history_path}")
    print(f"  разбиение:       {out_dir / 'split.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
