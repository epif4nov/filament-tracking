#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Проверка обученной модели на ZIP-последовательностях с визуализацией.

Скрипт:
    * читает stack/mask/centerline прямо из ZIP;
    * загружает checkpoint train_zip.py;
    * делает тайловый инференс по всей последовательности;
    * считает Dice/IoU/Precision/Recall для маски и центральной линии;
    * сохраняет PNG-панели по кадрам, GIF и CSV/JSON с метриками.

Примеры:
    # Одна val-последовательность, все кадры, PNG + GIF
    python predict_zip.py --checkpoint runs/baseline/checkpoints/best.pt `
        --split val --limit 1 --gif

    # Конкретная последовательность и первые 5 кадров
    python predict_zip.py --checkpoint runs/smoke/checkpoints/best.pt `
        --seq S0005 --max-frames 5 --tile-size 128 --tile-overlap 32

    # Все test-последовательности
    python predict_zip.py --checkpoint runs/baseline/checkpoints/best.pt `
        --split test --limit 0 --no-frames --gif
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import torch

from filament_data import discover_sequences, make_splits, read_sequence_from_zip
from filament_model import FilamentUNetMemory, build_model
from filament_tracking import (
    TrackInstance,
    draw_tracks_overlay,
    evaluate_tracking,
    extract_tracks_from_probs,
    load_tracks_from_zip,
    postprocess_center,
    postprocess_mask,
    write_tracks_csv,
)


# ---------------------------------------------------------------------------
# Аргументы и общие утилиты
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Проверка модели сегментации филаментов и визуализация",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-dir", default="data", help="каталог с ZIP-архивами")
    p.add_argument("--checkpoint", default=None,
                   help="путь к best.pt/last.pt; если не задан — последний runs/*/checkpoints/best.pt")
    p.add_argument("--checkpoints", nargs="+", default=None,
                   help="несколько checkpoint для ансамбля (усреднение вероятностей)")
    p.add_argument("--tta", choices=["none", "flip4", "dihedral8"], default="none",
                   help="test-time augmentation (отражения/повороты на 90°)")
    p.add_argument("--out-dir", default="runs/predict", help="каталог для результатов")
    p.add_argument("--split", choices=["train", "val", "test", "all"], default="val")
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--seq", nargs="+", default=None, help="ID последовательностей, например S0005 S0009")
    p.add_argument("--zip", nargs="+", default=None, help="пути к ZIP или имена архивов")
    p.add_argument("--limit", type=int, default=1,
                   help="сколько последовательностей обработать; 0 — все")
    p.add_argument("--max-frames", type=int, default=0,
                   help="ограничить число кадров; 0 — все")
    p.add_argument("--tile-size", type=int, default=0,
                   help="размер тайла; 0 — взять image_size из checkpoint")
    p.add_argument("--tile-overlap", type=int, default=-1,
                   help="перекрытие тайлов; -1 — 25%% от tile-size")
    p.add_argument("--mask-threshold", type=float, default=0.6)
    p.add_argument("--center-threshold", type=float, default=0.65)
    p.add_argument("--adaptive-thresholds", action="store_true",
                   help="адаптировать пороги маски/центра по SNR последовательности")
    p.add_argument(
        "--center-low-threshold",
        type=float,
        default=0.4,
        help="нижний порог гистерезиса центра; <0 — без гистерезиса",
    )
    p.add_argument(
        "--center-gate-radius",
        type=int,
        default=2,
        help="затвор центра по маске (радиус дилатации); -1 — отключить",
    )
    p.add_argument(
        "--mask-min-area",
        type=int,
        default=0,
        help="удалять компоненты маски меньше N пикселей; 0 — не удалять",
    )
    p.add_argument("--p-low", type=float, default=None,
                   help="нижний перцентиль; по умолчанию из checkpoint")
    p.add_argument("--p-high", type=float, default=None)
    p.add_argument("--display-gamma", type=float, default=1.0,
                   help="гамма только для отображения (0.8 — светлее)")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--no-tracks", action="store_true",
                   help="отключить выделение экземпляров, трекинг и ID")
    p.add_argument("--track-min-length", type=float, default=6.0,
                   help="минимальная длина трека (px) после скелетизации")
    p.add_argument("--track-spur-length", type=float, default=3.0,
                   help="длина коротких ответвлений скелета для удаления")
    p.add_argument("--track-gap", type=float, default=5.0,
                   help="максимальный разрыв для сшивания коллинеарных обрывков")
    p.add_argument("--track-merge-length", type=float, default=10.0,
                   help="максимальная длина короткого моста между узлами пересечения")
    p.add_argument("--track-touch-gap", type=float, default=0.0,
                   help="склейка почти совпавших концов обрывков (px, 0 — выкл.)")
    p.add_argument("--track-max-chamfer", type=float, default=24.0,
                   help="максимальное расстояние Чамфера при связывании треков")
    p.add_argument("--track-max-centroid", type=float, default=45.0,
                   help="максимальное смещение центра при связывании треков")
    p.add_argument("--track-match-cost", type=float, default=40.0,
                   help="максимальная стоимость назначения треку детекции")
    p.add_argument("--track-vel-scale", type=float, default=0.5,
                   help="доля скорости в предсказании положения (0 — без прогноза)")
    p.add_argument("--track-max-age", type=int, default=2,
                   help="сколько кадров трек может отсутствовать")
    p.add_argument("--track-border-memory", type=int, default=8,
                   help="сколько кадров помнить трек, пропавший у границы кадра")
    p.add_argument("--track-border-cost", type=float, default=34.0,
                   help="стоимость сопоставления трека у границы кадра")
    p.add_argument("--track-stitch-gap", type=int, default=10,
                   help="макс. разрыв кадров для склейки двух ID одного филамента (0 — выкл.)")
    p.add_argument("--track-stitch-cost", type=float, default=40.0,
                   help="макс. стоимость склейки траекторий")
    p.add_argument("--track-stitch-chamfer", type=float, default=24.0,
                   help="макс. Чамфер при склейке траекторий")
    p.add_argument("--track-stitch-cos", type=float, default=0.5,
                   help="мин. косинус скоростей при склейке (0 — не проверять)")
    p.add_argument("--track-vel-dir-weight", type=float, default=3.0,
                   help="штраф за движение против направления трека")
    p.add_argument("--track-interpolate-gap", type=int, default=2,
                   help="макс. пропуск кадров для линейной интерполяции трека (0 — выкл.)")
    p.add_argument("--trail-length", type=int, default=0,
                   help="длина дорожки движения в кадрах (0 — полная история)")
    p.add_argument("--track-match-tol", type=float, default=2.5,
                   help="допуск (px) при сопоставлении с GT-треками")
    p.add_argument("--track-match-threshold", type=float, default=0.5,
                   help="минимальный F1 покрытия для совпадения экземпляра")
    p.add_argument("--cross-distance", type=float, default=3.0,
                   help="порог (px) для определения пересечения GT-филаментов")
    p.add_argument("--no-amp", action="store_true", help="отключить mixed precision на CUDA")
    p.add_argument("--no-frames", action="store_true", help="не сохранять PNG по кадрам")
    p.add_argument("--gif", action="store_true", help="сохранить анимированный GIF")
    p.add_argument("--gif-fps", type=float, default=4.0)
    p.add_argument("--gif-size", type=int, default=512, help="сторона GIF-кадра")
    return p


def resolve_device(name: str) -> torch.device:
    if name == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("Ошибка: CUDA недоступна")
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def find_checkpoint(path: str | None) -> Path:
    if path:
        ckpt = Path(path)
        if not ckpt.is_file():
            raise SystemExit(f"Checkpoint не найден: {ckpt}")
        return ckpt
    candidates = sorted(
        Path("runs").glob("*/checkpoints/best.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise SystemExit(
            "Не найден checkpoint. Укажите --checkpoint путь/к/best.pt"
        )
    return candidates[0]


def normalize_frames(frames: np.ndarray, p_low: float, p_high: float) -> np.ndarray:
    """Покадровая нормализация по перцентилям, как в обучении."""
    out = np.empty(frames.shape, dtype=np.float32)
    for i in range(frames.shape[0]):
        frame = frames[i].astype(np.float32, copy=False)
        finite = frame[np.isfinite(frame)]
        if finite.size == 0:
            lo, hi = 0.0, 1.0
        else:
            lo, hi = np.percentile(finite, [p_low, p_high])
        if not np.isfinite(hi) or hi <= lo:
            hi = lo + 1.0
        out[i] = np.clip((frame - lo) / (hi - lo), 0.0, 1.0)
    return out


def tile_positions(height: int, width: int, tile: int, overlap: int) -> list[tuple[int, int]]:
    if tile < 32 or tile % 32 != 0:
        raise ValueError("tile-size должен быть >= 32 и кратен 32")
    if tile > height or tile > width:
        raise ValueError(
            f"tile-size={tile} больше кадра {height}x{width}; "
            "уменьшите --tile-size"
        )
    if overlap < 0 or overlap >= tile:
        raise ValueError("tile-overlap должен быть в диапазоне [0, tile-size)")
    stride = max(1, tile - overlap)

    ys = list(range(0, height - tile + 1, stride))
    if ys[-1] != height - tile:
        ys.append(height - tile)
    xs = list(range(0, width - tile + 1, stride))
    if xs[-1] != width - tile:
        xs.append(width - tile)
    return [(y, x) for y in ys for x in xs]


def binary_metrics(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-9) -> dict[str, float]:
    pred = pred.astype(bool, copy=False)
    gt = gt.astype(bool, copy=False)
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    denom_dice = 2 * tp + fp + fn
    denom_iou = tp + fp + fn
    return {
        "dice": 1.0 if denom_dice == 0 else (2.0 * tp + eps) / (denom_dice + eps),
        "iou": 1.0 if denom_iou == 0 else (tp + eps) / (denom_iou + eps),
        "precision": 1.0 if tp + fp == 0 else (tp + eps) / (tp + fp + eps),
        "recall": 1.0 if tp + fn == 0 else (tp + eps) / (tp + fn + eps),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
    }


# ---------------------------------------------------------------------------
# Инференс
# ---------------------------------------------------------------------------

@torch.inference_mode()
def predict_probabilities(
    model: torch.nn.Module,
    images: np.ndarray,
    tile_size: int,
    tile_overlap: int,
    device: torch.device,
    use_amp: bool,
    log_every: int = 1,
    tta: str = "none",
) -> np.ndarray:
    """Возвращает вероятности (T, 2, H, W) для маски и центральной линии."""
    n_frames, height, width = images.shape
    positions = tile_positions(height, width, tile_size, tile_overlap)
    accum = np.zeros((n_frames, 2, height, width), dtype=np.float32)
    counts = np.zeros((height, width), dtype=np.float32)

    if tta == "flip4":
        # identity, hflip, rot180, vflip
        tta_specs = [(0, False), (0, True), (2, False), (2, True)]
    elif tta == "dihedral8":
        tta_specs = [(k, fl) for k in range(4) for fl in (False, True)]
    else:
        tta_specs = [(0, False)]

    model.eval()
    t0 = time.time()
    for i, (top, left) in enumerate(positions, start=1):
        patch = images[:, top:top + tile_size, left:left + tile_size]
        x = torch.from_numpy(np.ascontiguousarray(patch)).unsqueeze(0).unsqueeze(2)  # (1, T, 1, h, w)
        x = x.to(device, non_blocking=True)
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", enabled=True)
            if use_amp
            else contextlib.nullcontext()
        )
        probs_sum = None
        with amp_ctx:
            for k, fl in tta_specs:
                x_t = torch.rot90(x, k, dims=(3, 4)) if k else x
                if fl:
                    x_t = torch.flip(x_t, dims=(4,))
                logits = model(x_t)
                p_t = torch.sigmoid(logits.float())
                if fl:
                    p_t = torch.flip(p_t, dims=(4,))
                if k:
                    p_t = torch.rot90(p_t, (-k) % 4, dims=(3, 4))
                probs_sum = p_t if probs_sum is None else probs_sum + p_t
        probs_sum = probs_sum / float(len(tta_specs))
        probs = probs_sum.cpu().numpy()[0]  # (T, 2, h, w)
        accum[:, :, top:top + tile_size, left:left + tile_size] += probs
        counts[top:top + tile_size, left:left + tile_size] += 1.0

        if log_every > 0 and (i == 1 or i % log_every == 0 or i == len(positions)):
            tta_note = f", tta={tta}x{len(tta_specs)}" if tta != "none" else ""
            print(
                f"    тайл {i}/{len(positions)} ({top},{left}){tta_note} | "
                f"{time.time() - t0:.1f} с",
                flush=True,
            )

    accum /= counts[None, None, :, :]
    return accum


# === RENDER ===


_FONT_CACHE: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def get_font(size: int = 16):
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    candidates = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/DejaVuSans.ttf"),
    ]
    font = None
    for path in candidates:
        if path.is_file():
            try:
                font = ImageFont.truetype(str(path), size)
                break
            except OSError:
                pass
    if font is None:
        font = ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font


def dilate_binary(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    if radius <= 0:
        return mask.astype(bool, copy=False)
    img = Image.fromarray((mask > 0).astype(np.uint8) * 255)
    img = img.filter(ImageFilter.MaxFilter(2 * radius + 1))
    return np.asarray(img) > 0


def blend_color(rgb: np.ndarray, mask: np.ndarray, color, alpha: float) -> np.ndarray:
    out = rgb.astype(np.float32)
    sel = mask.astype(bool, copy=False)
    if sel.any():
        out[sel] = out[sel] * (1.0 - alpha) + np.asarray(color, dtype=np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def image_to_rgb(image: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    gray = np.clip(image.astype(np.float32), 0.0, 1.0)
    if gamma != 1.0:
        gray = np.power(gray, float(gamma))
    gray = (gray * 255.0).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=2)


def _labeled_panel(rgb: np.ndarray, label: str, font) -> Image.Image:
    height, width = rgb.shape[:2]
    label_h = 28
    canvas = Image.new("RGB", (width, height + label_h), (18, 18, 18))
    canvas.paste(Image.fromarray(rgb), (0, label_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 5), label, font=font, fill=(235, 235, 235))
    return canvas


def render_frame_panel(
    image: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    gt_center: np.ndarray,
    pred_center: np.ndarray,
    prob_mask: np.ndarray,
    prob_center: np.ndarray,
    title: str,
    metrics: dict[str, float],
    gamma: float = 1.0,
    gt_tracks: list[TrackInstance] | None = None,
    pred_tracks: list[TrackInstance] | None = None,
    gt_trail: list[list[TrackInstance]] | None = None,
    pred_trail: list[list[TrackInstance]] | None = None,
    tracking: dict[str, float] | None = None,
) -> Image.Image:
    """Собирает панель 2x2: GT, предсказание, ошибки, вероятности.

    Если переданы треки, на GT- и pred-панелях рисуются цветные дорожки
    с подписями track ID (в том числе в местах пересечений).
    """
    base = image_to_rgb(image, gamma=gamma)

    gt_mask_d = dilate_binary(gt_mask, 1)
    pred_mask_d = dilate_binary(pred_mask, 1)
    gt_center_d = dilate_binary(gt_center, 1)
    pred_center_d = dilate_binary(pred_center, 1)

    p_gt = blend_color(base, gt_mask_d, (40, 220, 90), 0.28)
    if gt_tracks is not None:
        p_gt = draw_tracks_overlay(
            p_gt,
            gt_tracks,
            show_labels=True,
            line_width=2,
            font_size=13 if len(gt_tracks) <= 30 else 11,
            label_prefix="ID",
            trail_frames=gt_trail,
        )
        gt_label = "GT: маска (зелёная) + треки, ID и шлейфы движения"
    else:
        p_gt = blend_color(p_gt, gt_center_d, (70, 150, 255), 0.95)
        gt_label = "GT: маска (зелёная) + центр (синяя)"

    p_pred = blend_color(base, pred_mask_d, (255, 70, 70), 0.28)
    if pred_tracks is not None:
        p_pred = draw_tracks_overlay(
            p_pred,
            pred_tracks,
            show_labels=True,
            line_width=2,
            font_size=13 if len(pred_tracks) <= 30 else 11,
            label_prefix="ID",
            trail_frames=pred_trail,
        )
        pred_label = "Предсказание: маска (красная) + треки, ID и шлейфы движения"
    else:
        p_pred = blend_color(p_pred, pred_center_d, (255, 220, 40), 0.95)
        pred_label = "Предсказание: маска (красная) + центр (жёлтая)"

    p_err = base.copy()
    p_err = blend_color(p_err, gt_mask & pred_mask, (40, 220, 90), 0.65)
    p_err = blend_color(p_err, pred_mask & ~gt_mask, (255, 70, 70), 0.75)
    p_err = blend_color(p_err, gt_mask & ~pred_mask, (60, 130, 255), 0.75)
    p_err = blend_color(p_err, dilate_binary(gt_center ^ pred_center, 1), (255, 220, 40), 0.65)

    p_prob = base.astype(np.float32) * 0.18
    p_prob += np.asarray([255, 70, 70], dtype=np.float32)[None, None, :] * prob_mask[..., None] * 0.9
    p_prob += np.asarray([60, 230, 120], dtype=np.float32)[None, None, :] * prob_center[..., None] * 0.9
    p_prob = np.clip(p_prob, 0, 255).astype(np.uint8)

    font = get_font(15)
    panels = [
        _labeled_panel(p_gt, gt_label, font),
        _labeled_panel(p_pred, pred_label, font),
        _labeled_panel(
            p_err,
            f"Ошибки: TP {int(metrics['mask_tp'])}, FP {int(metrics['mask_fp'])}, "
            f"FN {int(metrics['mask_fn'])}",
            font,
        ),
        _labeled_panel(p_prob, "Вероятности: маска (красный) + центр (зелёный)", font),
    ]

    gap = 8
    has_tracking = tracking is not None or pred_tracks is not None
    header_h = 66 if has_tracking else 46
    pw, ph = panels[0].size
    canvas = Image.new(
        "RGB",
        (2 * pw + 3 * gap, header_h + 2 * ph + 3 * gap),
        (12, 12, 12),
    )
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 6), title, font=get_font(19), fill=(245, 245, 245))
    draw.text(
        (gap, 27),
        f"Dice маска {metrics['mask_dice']:.4f} | IoU {metrics['mask_iou']:.4f} | "
        f"Dice центр {metrics['center_dice']:.4f} | IoU {metrics['center_iou']:.4f}",
        font=get_font(14),
        fill=(190, 190, 190),
    )
    if has_tracking:
        if tracking is not None:
            track_line = (
                f"Треки: MOTA {tracking.get('mota', 0.0):.3f} | "
                f"IDF1 {tracking.get('idf1', 0.0):.3f} | "
                f"IDSW {int(tracking.get('idsw', 0))} | "
                f"TP {int(tracking.get('tp', 0))}/{int(tracking.get('gt_instances', 0))} | "
                f"пересечения: recall {tracking.get('crossing_recall', 0.0):.2f}, "
                f"ID {tracking.get('crossing_id_consistency', 0.0):.2f}"
            )
        else:
            n_ids = len({int(t.track_id) for t in (pred_tracks or [])})
            track_line = f"Треки: {len(pred_tracks or [])} экземпляров, ID на кадре: {n_ids} (GT-треков нет)"
        draw.text(
            (gap, 46), track_line, font=get_font(14), fill=(175, 225, 255)
        )
    canvas.paste(panels[0], (gap, header_h + gap))
    canvas.paste(panels[1], (2 * gap + pw, header_h + gap))
    canvas.paste(panels[2], (gap, header_h + 2 * gap + ph))
    canvas.paste(panels[3], (2 * gap + pw, header_h + 2 * gap + ph))
    return canvas


def render_gif_frame(
    image: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    gt_center: np.ndarray,
    pred_center: np.ndarray,
    label: str,
    size: int,
    gamma: float = 1.0,
    pred_tracks: list[TrackInstance] | None = None,
    trail_frames: list[list[TrackInstance]] | None = None,
) -> Image.Image:
    """Компактный кадр для GIF: изображение + GT + предсказание + треки/ID."""
    rgb = image_to_rgb(image, gamma=gamma)
    rgb = blend_color(rgb, dilate_binary(gt_mask, 1), (40, 220, 90), 0.18)
    rgb = blend_color(rgb, dilate_binary(pred_mask, 1), (255, 70, 70), 0.25)
    if pred_tracks is not None:
        rgb = draw_tracks_overlay(
            rgb,
            pred_tracks,
            show_labels=True,
            line_width=2,
            font_size=13 if len(pred_tracks) <= 30 else 11,
            label_prefix="ID",
            trail_frames=trail_frames,
        )
    else:
        rgb = blend_color(rgb, dilate_binary(gt_center, 1), (70, 150, 255), 0.95)
        rgb = blend_color(rgb, dilate_binary(pred_center, 1), (255, 220, 40), 0.95)

    img = Image.fromarray(rgb).resize((size, size), Image.Resampling.BILINEAR)
    bar_h = 24
    canvas = Image.new("RGB", (size, size + bar_h), (12, 12, 12))
    canvas.paste(img, (0, bar_h))
    ImageDraw.Draw(canvas).text(
        (6, 4), label, font=get_font(14), fill=(240, 240, 240)
    )
    return canvas


# === MAIN ===


def select_sequences(args, sequences):
    by_id = {s.seq_id: s for s in sequences}
    selected = []
    seen: set[str] = set()

    def add(seq) -> None:
        if seq.seq_id not in seen:
            seen.add(seq.seq_id)
            selected.append(seq)

    if args.seq:
        for token in args.seq:
            for sid in token.replace(",", " ").split():
                if sid not in by_id:
                    raise SystemExit(
                        f"Последовательность {sid} не найдена. "
                        f"Доступно: {', '.join(sorted(by_id)[:10])} ..."
                    )
                add(by_id[sid])

    if args.zip:
        by_name = {Path(s.zip_path).name.lower(): s for s in sequences}
        by_id_lower = {s.seq_id.lower(): s for s in sequences}
        for token in args.zip:
            for part in token.replace(",", " ").split():
                p = Path(part)
                seq = None
                if p.exists():
                    resolved = str(p.resolve()).lower()
                    for s in sequences:
                        if str(Path(s.zip_path).resolve()).lower() == resolved:
                            seq = s
                            break
                if seq is None:
                    seq = by_name.get(p.name.lower())
                if seq is None:
                    seq = by_id_lower.get(p.stem.lower())
                if seq is None:
                    raise SystemExit(f"ZIP не найден среди {args.data_dir}: {part}")
                add(seq)

    if not selected and not args.seq and not args.zip:
        if args.split == "all":
            for seq in sorted(sequences, key=lambda s: s.seq_id):
                add(seq)
        else:
            splits = make_splits(sequences, split_seed=args.split_seed)
            for seq in splits[args.split]:
                add(seq)

    if not selected:
        raise SystemExit("Не выбрано ни одной последовательности")
    if args.limit > 0:
        selected = selected[:args.limit]
    return selected


def _restore_state_dict(ckpt: dict):
    """Возвращает state_dict из обычного или компактного int8 checkpoint.

    Компактный формат (format='filament_compact_int8_v1') хранит двумерные и
    более веса как int8 с по-канальными масштабами (ось 0), а одномерные
    параметры (bias, нормировки) — в fp32 в model_state_fp. При загрузке
    веса восстанавливаются в float32, поэтому инференс идёт как обычно.
    """
    state = ckpt.get("model_state")
    if state is not None:
        return state
    q_state = ckpt.get("model_state_q")
    if q_state is None:
        return None
    scales = ckpt.get("q_scales") or {}
    fp_state = ckpt.get("model_state_fp") or {}
    restored: dict = {}
    for k, v in fp_state.items():
        restored[k] = v.float() if v.is_floating_point() else v
    for k, q in q_state.items():
        if k not in scales:
            raise SystemExit(f"В компактном checkpoint нет масштаба для {k}")
        scale = scales[k].to(torch.float32)
        view_shape = [1] * q.ndim
        view_shape[0] = -1
        restored[k] = q.to(torch.float32) * scale.view(view_shape)
    return restored


def load_model(path: Path, device: torch.device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model_config = ckpt.get("model_config")
    state = _restore_state_dict(ckpt)
    if not model_config or state is None:
        raise SystemExit(
            f"Checkpoint {path} не содержит model_config/model_state "
            "(нужен checkpoint из train_zip.py)"
        )
    if all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    model = build_model(model_config)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    train_args = dict(ckpt.get("args") or {})
    return model, model_config, train_args, ckpt


class EnsembleModel(torch.nn.Module):
    """Ансамбль моделей: усредняет вероятности (через logits нельзя из-за
    разных сигмоид, поэтому усредняем именно вероятности)."""

    def __init__(self, models: list[torch.nn.Module]) -> None:
        super().__init__()
        self.models = torch.nn.ModuleList(models)
        self.has_aux_outputs = False
        self.has_mem_aux = False

    def forward(self, x, return_attention=False, return_aux=False):
        probs_sum = None
        for m in self.models:
            p = torch.sigmoid(m(x).float())
            probs_sum = p if probs_sum is None else probs_sum + p
        probs = probs_sum / float(len(self.models))
        logits = torch.logit(probs.clamp(1e-6, 1.0 - 1e-6))
        if return_aux:
            return logits, None
        return logits


def aggregate_rows(rows: list[dict], prefix: str) -> dict[str, float]:
    tp = float(sum(r[f"{prefix}_tp"] for r in rows))
    fp = float(sum(r[f"{prefix}_fp"] for r in rows))
    fn = float(sum(r[f"{prefix}_fn"] for r in rows))
    dice_denom = 2.0 * tp + fp + fn
    iou_denom = tp + fp + fn
    return {
        "dice": 1.0 if dice_denom == 0 else 2.0 * tp / dice_denom,
        "iou": 1.0 if iou_denom == 0 else tp / iou_denom,
        "precision": 1.0 if tp + fp == 0 else tp / (tp + fp),
        "recall": 1.0 if tp + fn == 0 else tp / (tp + fn),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def aggregate_tracking(summaries: list[dict]) -> dict[str, float] | None:
    """Микро-агрегация метрик трекинга по последовательностям."""
    vals = [
        s["metrics"].get("tracking")
        for s in summaries
        if s.get("metrics", {}).get("tracking") is not None
    ]
    if not vals:
        return None
    keys = [
        "gt_instances", "pred_instances", "tp", "fp", "fn", "idtp", "idsw",
        "fragmentation", "crossing_pairs", "crossing_gt_instances",
        "crossing_tp", "idtp",
    ]
    sums = {k: float(sum(float(v.get(k, 0.0)) for v in vals)) for k in keys}
    gt = sums["gt_instances"]
    pred = sums["pred_instances"]
    tp = sums["tp"]
    precision = tp / pred if pred > 0 else 0.0
    recall = tp / gt if gt > 0 else 0.0
    f1 = 0.0 if precision + recall <= 1e-9 else 2.0 * precision * recall / (precision + recall)
    mota = 1.0 - (sums["fp"] + sums["fn"] + sums["idsw"]) / (gt if gt > 0 else 1.0)
    idf1 = 0.0 if gt + pred <= 0 else 2.0 * sums["idtp"] / (gt + pred)
    cross_gt = sums["crossing_gt_instances"]
    return {
        **sums,
        "instance_precision": float(precision),
        "instance_recall": float(recall),
        "instance_f1": float(f1),
        "mota": float(mota),
        "idf1": float(idf1),
        "crossing_recall": float(sums["crossing_tp"] / cross_gt) if cross_gt > 0 else 0.0,
        "crossing_id_consistency": float(
            sum(float(v.get("crossing_id_consistency", 0.0)) * float(v.get("crossing_gt_instances", 0.0)) for v in vals) / cross_gt
        ) if cross_gt > 0 else 0.0,
        "n_sequences": float(len(vals)),
    }


def evaluate_sequence(
    seq,
    model,
    model_config,
    train_args,
    args,
    device,
    out_dir: Path,
    use_amp: bool,
):
    print(
        f"\nПоследовательность {seq.seq_id}: "
        f"density={seq.density:g}, SNR={seq.snr:.3f}, "
        f"seed={seq.seed}, zip={Path(seq.zip_path).name}",
        flush=True,
    )
    frames, gt_masks, gt_centers = read_sequence_from_zip(seq)
    n_total, height, width = frames.shape
    n_frames = min(n_total, args.max_frames) if args.max_frames > 0 else n_total
    frames = frames[:n_frames]
    gt_masks = gt_masks[:n_frames]
    gt_centers = gt_centers[:n_frames]

    p_low = float(args.p_low if args.p_low is not None else train_args.get("p_low", 1.0))
    p_high = float(args.p_high if args.p_high is not None else train_args.get("p_high", 99.0))
    images = normalize_frames(frames, p_low, p_high)

    requested_tile = int(args.tile_size) if args.tile_size > 0 else int(
        train_args.get("image_size", 256)
    )
    tile = requested_tile
    if tile > min(height, width):
        tile = (min(height, width) // 32) * 32
        print(f"  tile-size уменьшен до {tile} под размер кадра {height}x{width}")
    if tile < 32:
        raise SystemExit(f"Кадр слишком мал для инференса: {height}x{width}")
    overlap = args.tile_overlap if args.tile_overlap >= 0 else max(1, tile // 4)
    if overlap >= tile:
        raise SystemExit("--tile-overlap должен быть меньше --tile-size")

    # Адаптивные пороги (опционально): при низком SNR снижаем порог, чтобы
    # не терять слабые филаменты; при высоком — слегка повышаем.
    mask_thr_eff = float(args.mask_threshold)
    center_thr_eff = float(args.center_threshold)
    if getattr(args, "adaptive_thresholds", False):
        snr_val = float(getattr(seq, "snr", 10.0) or 10.0)
        mask_thr_eff = float(np.clip(mask_thr_eff + 0.005 * (10.0 - snr_val), 0.50, 0.75))
        center_thr_eff = float(np.clip(center_thr_eff + 0.010 * (10.0 - snr_val), 0.55, 0.80))
        print(
            f"  адаптивные пороги (SNR={snr_val:.2f}): "
            f"маска={mask_thr_eff:.3f}, центр={center_thr_eff:.3f}",
            flush=True,
        )

    print(
        f"  кадров: {n_frames}/{n_total}, tile={tile}, overlap={overlap}, "
        f"порог маски={mask_thr_eff}, центра={center_thr_eff}",
        flush=True,
    )
    probs = predict_probabilities(
        model, images, tile, overlap, device, use_amp, log_every=1,
        tta=getattr(args, "tta", "none"),
    )

    seq_dir = out_dir / seq.seq_id
    frames_dir = seq_dir / "frames"
    seq_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_frames:
        frames_dir.mkdir(parents=True, exist_ok=True)

    center_low = (
        None
        if args.center_low_threshold is None or args.center_low_threshold < 0
        else float(args.center_low_threshold)
    )
    center_low_eff = float(center_low) if center_low is not None else float(center_thr_eff)

    # Постобработка бинарных масок (затвор центра по маске, гистерезис).
    pred_masks: list[np.ndarray] = []
    pred_centers: list[np.ndarray] = []
    for t in range(n_frames):
        pm = postprocess_mask(
            probs[t, 0],
            mask_thr=mask_thr_eff,
            min_area=int(args.mask_min_area),
        )
        pc = postprocess_center(
            probs[t, 1],
            probs[t, 0],
            center_thr=center_thr_eff,
            center_low=center_low,
            mask_thr=mask_thr_eff,
            gate_radius=int(args.center_gate_radius),
        )
        pred_masks.append(pm)
        pred_centers.append(pc)

    # Выделение экземпляров, трекинг и оценка (если не отключены).
    pred_tracks_frames: list[list[TrackInstance]] = []
    gt_tracks_frames: list[list[TrackInstance]] = []
    tracking_metrics = None
    tracks_csv_path = None
    if not args.no_tracks:
        t_track = time.time()
        pred_tracks_frames = extract_tracks_from_probs(
            probs[:n_frames],
            mask_thr=mask_thr_eff,
            center_thr=center_thr_eff,
            center_low=center_low,
            gate_radius=int(args.center_gate_radius),
            min_length=float(args.track_min_length),
            spur_length=float(args.track_spur_length),
            bridge_gap=float(args.track_gap),
            merge_length=float(args.track_merge_length),
            touch_gap=float(args.track_touch_gap),
            max_chamfer=float(args.track_max_chamfer),
            max_centroid=float(args.track_max_centroid),
            max_age=int(args.track_max_age),
            match_cost=float(args.track_match_cost),
            vel_scale=float(args.track_vel_scale),
            border_memory=int(args.track_border_memory),
            border_match_cost=float(args.track_border_cost),
            stitch_gap=int(args.track_stitch_gap),
            stitch_cost=float(args.track_stitch_cost),
            stitch_chamfer=float(args.track_stitch_chamfer),
            stitch_min_cos=float(args.track_stitch_cos),
            vel_dir_weight=float(args.track_vel_dir_weight),
            interpolate_gap=int(args.track_interpolate_gap),
        )
        tracks_csv_path = seq_dir / "tracks_pred.csv"
        write_tracks_csv(tracks_csv_path, pred_tracks_frames)
        gt_tracks_frames = load_tracks_from_zip(seq.zip_path, n_frames=n_frames)
        if gt_tracks_frames:
            tracking_metrics = evaluate_tracking(
                pred_tracks_frames,
                gt_tracks_frames,
                tol=float(args.track_match_tol),
                match_threshold=float(args.track_match_threshold),
                cross_dist=float(args.cross_distance),
            )
        print(
            f"  Трекинг: {sum(len(x) for x in pred_tracks_frames)} экземпляров, "
            f"{len({int(i.track_id) for x in pred_tracks_frames for i in x})} ID "
            f"за {time.time() - t_track:.1f} с",
            flush=True,
        )
        if tracking_metrics is not None:
            print(
                f"    MOTA {tracking_metrics['mota']:.3f} | "
                f"IDF1 {tracking_metrics['idf1']:.3f} | "
                f"IDSW {int(tracking_metrics['idsw'])} | "
                f"instance F1 {tracking_metrics['instance_f1']:.3f} | "
                f"пересечения recall {tracking_metrics['crossing_recall']:.3f}, "
                f"ID {tracking_metrics['crossing_id_consistency']:.3f}",
                flush=True,
            )

    rows: list[dict] = []
    gif_frames: list[Image.Image] = []
    for t in range(n_frames):
        pm = pred_masks[t]
        pc = pred_centers[t]
        gm = gt_masks[t] > 0
        gc = gt_centers[t] > 0
        mm = binary_metrics(pm, gm)
        cm = binary_metrics(pc, gc)
        pred_tracks_t = pred_tracks_frames[t] if pred_tracks_frames else None
        gt_tracks_t = gt_tracks_frames[t] if gt_tracks_frames else None
        trail_len = max(0, int(args.trail_length))
        trail_start = 0 if trail_len == 0 else max(0, t - trail_len)
        pred_trail = (
            pred_tracks_frames[trail_start:t]
            if pred_tracks_frames and t > 0
            else None
        )
        gt_trail = (
            gt_tracks_frames[trail_start:t]
            if gt_tracks_frames and t > 0
            else None
        )
        row = {
            "frame": t,
            "mask_dice": mm["dice"],
            "mask_iou": mm["iou"],
            "mask_precision": mm["precision"],
            "mask_recall": mm["recall"],
            "mask_tp": mm["tp"],
            "mask_fp": mm["fp"],
            "mask_fn": mm["fn"],
            "mask_pred_pixels": int(pm.sum()),
            "mask_gt_pixels": int(gm.sum()),
            "center_dice": cm["dice"],
            "center_iou": cm["iou"],
            "center_precision": cm["precision"],
            "center_recall": cm["recall"],
            "center_tp": cm["tp"],
            "center_fp": cm["fp"],
            "center_fn": cm["fn"],
            "center_pred_pixels": int(pc.sum()),
            "center_gt_pixels": int(gc.sum()),
            "pred_tracks": len(pred_tracks_t) if pred_tracks_t is not None else 0,
            "gt_tracks": len(gt_tracks_t) if gt_tracks_t is not None else 0,
        }
        rows.append(row)

        metrics = {
            "mask_dice": mm["dice"],
            "mask_iou": mm["iou"],
            "mask_tp": mm["tp"],
            "mask_fp": mm["fp"],
            "mask_fn": mm["fn"],
            "center_dice": cm["dice"],
            "center_iou": cm["iou"],
        }
        if not args.no_frames:
            title = (
                f"{seq.seq_id} | кадр {t + 1}/{n_frames} | "
                f"плотность {seq.density:g} | SNR {seq.snr:.2f}"
            )
            panel = render_frame_panel(
                images[t], gm, pm, gc, pc,
                probs[t, 0], probs[t, 1],
                title, metrics, gamma=args.display_gamma,
                gt_tracks=gt_tracks_t,
                pred_tracks=pred_tracks_t,
                gt_trail=gt_trail,
                pred_trail=pred_trail,
                tracking=tracking_metrics,
            )
            panel.save(frames_dir / f"frame_{t:04d}.png")
        if args.gif:
            track_note = ""
            if pred_tracks_t is not None:
                track_note = f" | треков: {len(pred_tracks_t)}"
            gif_frame = render_gif_frame(
                images[t], gm, pm, gc, pc,
                f"{seq.seq_id} | кадр {t + 1}/{n_frames} | "
                f"Dice маска {mm['dice']:.3f}{track_note}",
                args.gif_size, gamma=args.display_gamma,
                pred_tracks=pred_tracks_t,
                trail_frames=pred_trail,
            )
            gif_frames.append(gif_frame)

    with open(seq_dir / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    if gif_frames:
        duration = max(20, int(round(1000.0 / max(args.gif_fps, 0.1))))
        gif_frames[0].save(
            seq_dir / "prediction.gif",
            save_all=True,
            append_images=gif_frames[1:],
            duration=duration,
            loop=0,
            optimize=False,
        )

    mask_global = aggregate_rows(rows, "mask")
    center_global = aggregate_rows(rows, "center")
    mean_mask_dice = float(np.mean([r["mask_dice"] for r in rows]))
    mean_center_dice = float(np.mean([r["center_dice"] for r in rows]))
    summary = {
        "sequence_id": seq.seq_id,
        "zip": str(Path(seq.zip_path).resolve()),
        "density": seq.density,
        "snr": seq.snr,
        "seed": seq.seed,
        "n_frames_total": int(n_total),
        "n_frames_processed": int(n_frames),
        "tile_size": int(tile),
        "tile_overlap": int(overlap),
        "p_low": p_low,
        "p_high": p_high,
        "mask_threshold": float(mask_thr_eff),
        "center_threshold": float(center_thr_eff),
        "center_low_threshold": center_low_eff,
        "center_gate_radius": int(args.center_gate_radius),
        "mask_min_area": int(args.mask_min_area),
        "tracking_params": {
            "min_length": float(args.track_min_length),
            "spur_length": float(args.track_spur_length),
            "bridge_gap": float(args.track_gap),
            "merge_length": float(args.track_merge_length),
            "max_chamfer": float(args.track_max_chamfer),
            "max_centroid": float(args.track_max_centroid),
            "match_cost": float(args.track_match_cost),
            "vel_scale": float(args.track_vel_scale),
            "max_age": int(args.track_max_age),
            "border_memory": int(args.track_border_memory),
            "border_cost": float(args.track_border_cost),
            "stitch_gap": int(args.track_stitch_gap),
            "vel_dir_weight": float(args.track_vel_dir_weight),
            "interpolate_gap": int(args.track_interpolate_gap),
        },
        "metrics": {
            "mask": mask_global,
            "center": center_global,
            "mean_frame_mask_dice": mean_mask_dice,
            "mean_frame_center_dice": mean_center_dice,
            "tracking": tracking_metrics,
        },
        "visualization": {
            "frames_dir": None if args.no_frames else str(frames_dir.resolve()),
            "gif": None if not args.gif else str((seq_dir / "prediction.gif").resolve()),
            "tracks_csv": None if tracks_csv_path is None else str(tracks_csv_path.resolve()),
        },
    }
    (seq_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"  Итог {seq.seq_id}: Dice маска {mask_global['dice']:.4f} "
        f"(IoU {mask_global['iou']:.4f}) | "
        f"Dice центр {center_global['dice']:.4f} "
        f"(IoU {center_global['iou']:.4f})",
        flush=True,
    )
    if tracking_metrics is not None:
        print(
            f"  Трекинг {seq.seq_id}: MOTA {tracking_metrics['mota']:.4f} | "
            f"IDF1 {tracking_metrics['idf1']:.4f} | "
            f"IDSW {int(tracking_metrics['idsw'])} | "
            f"TP {int(tracking_metrics['tp'])}/{int(tracking_metrics['gt_instances'])}",
            flush=True,
        )
    print(f"  Визуализация: {seq_dir}", flush=True)
    return summary, rows


# === CLI ===


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass

    parser = parse_args()
    args = parser.parse_args(argv)
    if args.limit < 0:
        parser.error("--limit должен быть >= 0")
    if args.max_frames < 0:
        parser.error("--max-frames должен быть >= 0")
    if not 0.0 <= args.mask_threshold <= 1.0:
        parser.error("--mask-threshold должен быть в [0, 1]")
    if not 0.0 <= args.center_threshold <= 1.0:
        parser.error("--center-threshold должен быть в [0, 1]")
    if args.center_low_threshold >= 0 and not 0.0 <= args.center_low_threshold <= 1.0:
        parser.error("--center-low-threshold должен быть в [0, 1] или <0")
    if args.center_gate_radius < -1:
        parser.error("--center-gate-radius должен быть >= -1")
    if args.mask_min_area < 0:
        parser.error("--mask-min-area должен быть >= 0")
    if args.track_max_age < 0:
        parser.error("--track-max-age должен быть >= 0")
    if args.track_min_length <= 0:
        parser.error("--track-min-length должен быть > 0")
    if args.track_match_cost <= 0:
        parser.error("--track-match-cost должен быть > 0")
    if args.track_border_memory < 0:
        parser.error("--track-border-memory должен быть >= 0")
    if args.track_border_cost <= 0:
        parser.error("--track-border-cost должен быть > 0")
    if args.track_vel_scale < 0:
        parser.error("--track-vel-scale должен быть >= 0")
    if args.track_stitch_gap < 0:
        parser.error("--track-stitch-gap должен быть >= 0")
    if args.track_stitch_cost <= 0:
        parser.error("--track-stitch-cost должен быть > 0")
    if args.track_stitch_chamfer <= 0:
        parser.error("--track-stitch-chamfer должен быть > 0")
    if not -1.0 <= args.track_stitch_cos <= 1.0:
        parser.error("--track-stitch-cos должен быть в [-1, 1]")
    if args.trail_length < 0:
        parser.error("--trail-length должен быть >= 0")
    if args.display_gamma <= 0:
        parser.error("--display-gamma должен быть > 0")
    if args.gif_size < 64:
        parser.error("--gif-size должен быть >= 64")

    ckpt_path = None if args.checkpoints else find_checkpoint(args.checkpoint)
    device = resolve_device(args.device)
    use_amp = device.type == "cuda" and not args.no_amp
    print(f"Устройство: {device}, torch {torch.__version__}", flush=True)

    if args.checkpoints:
        models = []
        member_configs = []
        ckpt_paths = []
        for cp in args.checkpoints:
            cp_path = Path(cp)
            if not cp_path.is_file():
                raise SystemExit(f"Checkpoint не найден: {cp_path}")
            m_i, cfg_i, ta_i, ck_i = load_model(cp_path, device)
            models.append(m_i)
            member_configs.append(cfg_i)
            ckpt_paths.append(str(cp_path.resolve()))
            if not member_configs[1:]:
                train_args, ckpt = ta_i, ck_i
        model = EnsembleModel(models).to(device)
        model.eval()
        model_config = {
            "ensemble_size": len(models),
            "members": member_configs,
        }
        ckpt_path = Path(args.checkpoints[0])
        print(f"Ансамбль из {len(models)} моделей: {', '.join(ckpt_paths)}", flush=True)
    else:
        print(f"Checkpoint: {ckpt_path}", flush=True)
        model, model_config, train_args, ckpt = load_model(ckpt_path, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Модель: {n_params / 1e6:.2f} млн параметров | {model_config}",
        flush=True,
    )

    sequences = discover_sequences(args.data_dir)
    chosen = select_sequences(args, sequences)
    print(
        f"Последовательностей к проверке: {len(chosen)} "
        f"({', '.join(s.seq_id for s in chosen)})",
        flush=True,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        **vars(args),
        "checkpoint_resolved": str(ckpt_path.resolve()),
        "resolved_device": str(device),
        "model_config": model_config,
        "torch_version": torch.__version__,
        "checkpoint_epoch": ckpt.get("epoch"),
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summaries = []
    all_rows: list[dict] = []
    t0 = time.time()
    for seq in chosen:
        summary, rows = evaluate_sequence(
            seq, model, model_config, train_args, args, device, out_dir, use_amp
        )
        summaries.append(summary)
        for row in rows:
            all_rows.append({"sequence_id": seq.seq_id, **row})

    with open(out_dir / "metrics_frames.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    mask_global = aggregate_rows(all_rows, "mask")
    center_global = aggregate_rows(all_rows, "center")
    tracking_global = aggregate_tracking(summaries)
    overall = {
        "checkpoint": str(ckpt_path.resolve()),
        "checkpoint_epoch": ckpt.get("epoch"),
        "model_config": model_config,
        "device": str(device),
        "n_sequences": len(summaries),
        "n_frames": len(all_rows),
        "elapsed_sec": time.time() - t0,
        "metrics": {
            "mask": mask_global,
            "center": center_global,
            "mean_sequence_mask_dice": float(
                np.mean([s["metrics"]["mask"]["dice"] for s in summaries])
            ),
            "mean_sequence_center_dice": float(
                np.mean([s["metrics"]["center"]["dice"] for s in summaries])
            ),
            "tracking": tracking_global,
        },
        "sequences": summaries,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(overall, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== ИТОГО ===")
    print(
        f"Последовательностей: {len(summaries)}, кадров: {len(all_rows)} | "
        f"Dice маска {mask_global['dice']:.4f} (IoU {mask_global['iou']:.4f}) | "
        f"Dice центр {center_global['dice']:.4f} (IoU {center_global['iou']:.4f})"
    )
    if tracking_global is not None:
        print(
            f"Трекинг: MOTA {tracking_global['mota']:.4f} | "
            f"IDF1 {tracking_global['idf1']:.4f} | "
            f"IDSW {int(tracking_global['idsw'])} | "
            f"instance F1 {tracking_global['instance_f1']:.4f} | "
            f"пересечения: recall {tracking_global['crossing_recall']:.4f}, "
            f"ID {tracking_global['crossing_id_consistency']:.4f}"
        )
    print(f"Результаты: {out_dir.resolve()}")
    print(f"  summary.json:       {out_dir / 'summary.json'}")
    print(f"  metrics_frames.csv: {out_dir / 'metrics_frames.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



