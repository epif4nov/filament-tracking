#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Инференс фиксированной модели на одиночном TIFF/ZIP без разметки.

Пример:
    python src/predict_tif.py --tif motility_assay_sequence_01.tif \
        --checkpoint weights/best_v2_256_int8.pt --out-dir runs/real \
        --frame 15
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from filament_model import build_model  # noqa: F401  (через load_model)
from filament_tracking import (  # noqa: E402
    draw_tracks_overlay,
    extract_tracks_from_probs,
    write_tracks_csv,
)
from predict_zip import (  # noqa: E402
    find_checkpoint,
    image_to_rgb,
    load_model,
    normalize_frames,
    predict_probabilities,
    resolve_device,
)
from tiffrider import load_tiff  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Сегментация и трекинг филаментов на TIFF/ZIP без GT",
    )
    p.add_argument("--tif", required=True, help="путь к TIFF-файлу или ZIP")
    p.add_argument("--checkpoint", default=None, help="путь к checkpoint .pt")
    p.add_argument("--out-dir", default="runs/predict_tif")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--tile-size", type=int, default=0)
    p.add_argument("--tile-overlap", type=int, default=-1)
    p.add_argument("--mask-threshold", type=float, default=0.6)
    p.add_argument("--center-threshold", type=float, default=0.65)
    p.add_argument("--center-low-threshold", type=float, default=0.4)
    p.add_argument("--center-gate-radius", type=int, default=2)
    p.add_argument("--p-low", type=float, default=None)
    p.add_argument("--p-high", type=float, default=None)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--frame", type=int, default=-1,
                   help="номер кадра для PNG-оверлея; -1 — последний")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--track-min-length", type=float, default=6.0)
    p.add_argument("--track-spur-length", type=float, default=3.0)
    p.add_argument("--track-gap", type=float, default=5.0)
    p.add_argument("--track-merge-length", type=float, default=10.0)
    p.add_argument("--track-touch-gap", type=float, default=0.0)
    p.add_argument("--track-max-chamfer", type=float, default=24.0)
    p.add_argument("--track-max-centroid", type=float, default=45.0)
    p.add_argument("--track-match-cost", type=float, default=40.0)
    p.add_argument("--track-vel-scale", type=float, default=0.5)
    p.add_argument("--track-max-age", type=int, default=2)
    p.add_argument("--track-border-memory", type=int, default=8)
    p.add_argument("--track-border-cost", type=float, default=34.0)
    p.add_argument("--track-stitch-gap", type=int, default=10)
    p.add_argument("--track-stitch-cost", type=float, default=40.0)
    p.add_argument("--track-stitch-chamfer", type=float, default=24.0)
    p.add_argument("--track-stitch-cos", type=float, default=0.5)
    p.add_argument("--track-vel-dir-weight", type=float, default=3.0)
    p.add_argument("--track-interpolate-gap", type=int, default=2)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    device = resolve_device(args.device)
    ckpt_path = find_checkpoint(args.checkpoint)
    model, model_config, train_args, ckpt = load_model(ckpt_path, device)

    frames_raw, meta = load_tiff(Path(args.tif))
    frames = np.stack([np.asarray(f, dtype=np.float32) for f in frames_raw], axis=0)
    n_total, height, width = frames.shape
    n_frames = min(n_total, args.max_frames) if args.max_frames > 0 else n_total
    frames = frames[:n_frames]
    p_low = float(args.p_low if args.p_low is not None else train_args.get("p_low", 1.0))
    p_high = float(args.p_high if args.p_high is not None else train_args.get("p_high", 99.0))
    images = normalize_frames(frames, p_low, p_high)

    tile = int(args.tile_size) if args.tile_size > 0 else int(train_args.get("image_size", 256))
    if tile > min(height, width):
        tile = (min(height, width) // 32) * 32
    overlap = args.tile_overlap if args.tile_overlap >= 0 else max(1, tile // 4)
    use_amp = device.type == "cuda" and not args.no_amp

    t0 = time.time()
    probs = predict_probabilities(model, images, tile, overlap, device, use_amp, log_every=1)
    center_low = None if args.center_low_threshold < 0 else float(args.center_low_threshold)
    tracks = extract_tracks_from_probs(
        probs,
        mask_thr=float(args.mask_threshold),
        center_thr=float(args.center_threshold),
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

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks_csv = out_dir / "tracks_pred.csv"
    write_tracks_csv(tracks_csv, tracks)

    frame_idx = args.frame if args.frame >= 0 else n_frames - 1
    frame_idx = max(0, min(n_frames - 1, frame_idx))
    rgb = image_to_rgb(images[frame_idx])
    trail = tracks[:frame_idx] if frame_idx > 0 else None
    rgb = draw_tracks_overlay(
        rgb,
        tracks[frame_idx],
        show_labels=True,
        line_width=2,
        font_size=12,
        label_prefix="ID",
        trail_frames=trail,
    )
    overlay_path = out_dir / f"overlay_frame_{frame_idx:04d}.png"
    Image.fromarray(rgb).save(overlay_path)

    n_tracks = len({int(i.track_id) for fr in tracks for i in fr})
    summary = {
        "input": str(Path(args.tif).resolve()),
        "checkpoint": str(ckpt_path.resolve()),
        "checkpoint_epoch": ckpt.get("epoch"),
        "model_config": model_config,
        "shape": [int(height), int(width)],
        "n_frames_total": int(n_total),
        "n_frames_processed": int(n_frames),
        "tile_size": int(tile),
        "tile_overlap": int(overlap),
        "p_low": p_low,
        "p_high": p_high,
        "mask_threshold": float(args.mask_threshold),
        "center_threshold": float(args.center_threshold),
        "center_low_threshold": center_low,
        "center_gate_radius": int(args.center_gate_radius),
        "elapsed_sec": round(time.time() - t0, 2),
        "n_pred_instances": int(sum(len(fr) for fr in tracks)),
        "n_pred_tracks": int(n_tracks),
        "outputs": {
            "tracks_csv": str(tracks_csv.resolve()),
            "overlay_png": str(overlay_path.resolve()),
        },
        "meta": {k: meta.get(k) for k in ("shape", "n_frames", "dtype", "mode") if k in meta},
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Готово: {n_frames} кадров, {summary['n_pred_instances']} экземпляров, "
        f"{n_tracks} ID, {summary['elapsed_sec']} с -> {out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
