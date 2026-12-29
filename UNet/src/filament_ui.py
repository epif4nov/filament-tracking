#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FilamentUI — просмотр изображений с мгновенной сегментацией филаментов.

При открытии ZIP/TIFF автоматически загружается последний checkpoint из
runs/*/checkpoints/best.pt и запускается сегментация. Результат сразу
показывается поверх изображения. Для ZIP из набора данных дополнительно
подхватываются mask.tif и centerline.tif (GT), если они есть.

Запуск:
    .venv\\Scripts\\python.exe filament_ui.py
    .venv\\Scripts\\python.exe filament_ui.py data\\S0005.zip
    .venv\\Scripts\\python.exe filament_ui.py data\\S0005.zip ^
        --checkpoint runs\\baseline\\checkpoints\\best.pt
    .venv\\Scripts\\python.exe filament_ui.py my_image.tif
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import torch
from PIL import Image, ImageDraw, ImageTk

from filament_tracking import (
    TrackInstance,
    draw_tracks_overlay,
    extract_tracks_from_probs,
    load_tracks_from_zip,
    postprocess_center,
    postprocess_mask,
)
from predict_zip import (
    binary_metrics,
    blend_color,
    dilate_binary,
    get_font,
    load_model,
    normalize_frames,
    predict_probabilities,
)
from tiffrider import (
    frame_to_pil,
    load_tiff,
    load_tiff_from_zip,
)


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------

VIEW_MODES = [
    ("Наложение + треки", "overlay"),
    ("Дорожки + ID", "tracks"),
    ("Вероятности", "probability"),
    ("Только маска", "mask"),
    ("Только центр", "center"),
    ("Исходник", "raw"),
]
MODE_KEY_BY_LABEL = {label: key for label, key in VIEW_MODES}
MODE_LABEL_BY_KEY = {key: label for label, key in VIEW_MODES}

LEGEND_TEXT = {
    "overlay": "Красный — маска, цветные линии — треки с ID",
    "tracks": "Цветные линии — треки филаментов, подписи — track ID",
    "probability": "Красный — вероятность маски, зелёный — центра",
    "mask": "Красный — предсказанная маска филаментов",
    "center": "Жёлтый — предсказанная центральная линия",
    "raw": "Исходное изображение без наложения",
}

DEFAULT_MASK_THRESHOLD = 0.6
DEFAULT_CENTER_THRESHOLD = 0.65
DEFAULT_CENTER_LOW = 0.4
CENTER_GATE_RADIUS = 2
TRACK_PARAMS = {
    "gate_radius": CENTER_GATE_RADIUS,
    "min_length": 6.0,
    "spur_length": 3.0,
    "bridge_gap": 5.0,
    "merge_length": 10.0,
    "max_chamfer": 24.0,
    "max_centroid": 45.0,
    "max_age": 2,
    "match_cost": 40.0,
    "vel_scale": 0.5,
    "border_memory": 8,
    "border_match_cost": 34.0,
    "stitch_gap": 10,
    "stitch_cost": 40.0,
    "stitch_chamfer": 24.0,
    "stitch_min_cos": 0.5,
    "vel_dir_weight": 3.0,
    "interpolate_gap": 2,
}


def center_low_for(center_thr: float) -> float:
    """Нижний порог гистерезиса центра (не выше основного порога)."""
    return min(DEFAULT_CENTER_LOW, float(center_thr))


def find_latest_checkpoint() -> Path | None:
    roots = {Path.cwd(), Path(__file__).resolve().parent}
    candidates: dict[str, Path] = {}
    for root in roots:
        runs = root / "runs"
        if not runs.is_dir():
            continue
        for path in runs.glob("*/checkpoints/best.pt"):
            try:
                candidates[str(path.resolve()).lower()] = path
            except OSError:
                pass
    if not candidates:
        return None
    return max(candidates.values(), key=lambda p: p.stat().st_mtime)


def resolve_device(name: str) -> torch.device:
    if name == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("Ошибка: CUDA недоступна")
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def frames_to_gray(frames: list[np.ndarray]) -> np.ndarray:
    """Приводит кадры (gray / RGB / RGBA) к (T, H, W) float32."""
    out: list[np.ndarray] = []
    for frame in frames:
        arr = np.asarray(frame)
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[..., 0]
        elif arr.ndim == 3 and arr.shape[2] == 2:
            arr = arr[..., 0]
        elif arr.ndim == 3 and arr.shape[2] >= 3:
            rgb = arr[..., :3].astype(np.float32)
            arr = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        elif arr.ndim != 2:
            raise ValueError(f"Неподдерживаемая форма кадра: {arr.shape}")
        out.append(np.asarray(arr, dtype=np.float32))
    if not out:
        raise ValueError("Нет кадров для инференса")
    return np.stack(out, axis=0)


def _find_zip_member(names: list[str], basename: str) -> str | None:
    target = basename.lower()
    for name in names:
        if Path(name).name.lower() == target:
            return name
    return None


def load_gt_from_zip(
    zip_path: str | Path,
    frames: list[np.ndarray],
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Пытается загрузить mask.tif и centerline.tif из ZIP для GT-оверлея."""
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = [i.filename for i in zf.infolist() if not i.is_dir()]
    except Exception:  # noqa: BLE001
        return None, None

    mask_member = _find_zip_member(names, "mask.tif")
    center_member = _find_zip_member(names, "centerline.tif")
    if mask_member is None and center_member is None:
        return None, None

    n_frames = len(frames)
    ref_shape = np.asarray(frames[0]).shape[:2]
    masks: np.ndarray | None = None
    centers: np.ndarray | None = None

    try:
        if mask_member is not None:
            mframes, _ = load_tiff_from_zip(zip_path, mask_member)
            if len(mframes) == n_frames and all(
                np.asarray(f).shape[:2] == ref_shape for f in mframes
            ):
                masks = np.stack([(np.asarray(f) > 0) for f in mframes], axis=0)
        if center_member is not None:
            cframes, _ = load_tiff_from_zip(zip_path, center_member)
            if len(cframes) == n_frames and all(
                np.asarray(f).shape[:2] == ref_shape for f in cframes
            ):
                centers = np.stack([(np.asarray(f) > 0) for f in cframes], axis=0)
    except Exception:  # noqa: BLE001
        return None, None

    if centers is None and masks is not None:
        centers = np.zeros_like(masks)
    return masks, centers


def compose_display(
    base_rgb: np.ndarray,
    mode: str,
    probs: np.ndarray | None,
    frame_index: int,
    mask_threshold: float,
    center_threshold: float,
    gt_mask: np.ndarray | None = None,
    gt_center: np.ndarray | None = None,
    show_gt: bool = True,
) -> np.ndarray:
    """Накладывает предсказание (и опционально GT) на RGB-кадр."""
    out = np.asarray(base_rgb, dtype=np.uint8).copy()
    if mode == "raw" or probs is None:
        return out

    prob_mask = probs[frame_index, 0]
    prob_center = probs[frame_index, 1]
    pred_mask = postprocess_mask(prob_mask, mask_threshold)
    pred_center = postprocess_center(
        prob_center,
        prob_mask,
        center_thr=float(center_threshold),
        center_low=center_low_for(center_threshold),
        mask_thr=float(mask_threshold),
        gate_radius=CENTER_GATE_RADIUS,
    )
    use_gt = bool(show_gt and gt_mask is not None)

    if mode == "overlay":
        if use_gt:
            out = blend_color(out, dilate_binary(gt_mask, 1), (40, 220, 90), 0.25)
        out = blend_color(out, dilate_binary(pred_mask, 1), (255, 70, 70), 0.38)
        if use_gt and gt_center is not None:
            out = blend_color(out, dilate_binary(gt_center, 1), (70, 150, 255), 0.95)
        out = blend_color(out, dilate_binary(pred_center, 1), (255, 220, 40), 0.95)
        return out

    if mode == "tracks":
        out = (out.astype(np.float32) * 0.55).astype(np.uint8)
        if use_gt:
            out = blend_color(out, dilate_binary(gt_mask, 1), (40, 220, 90), 0.16)
        return out

    if mode == "probability":
        float_img = out.astype(np.float32) * 0.18
        float_img += (
            np.asarray([255, 70, 70], dtype=np.float32)[None, None, :]
            * prob_mask[..., None]
            * 0.9
        )
        float_img += (
            np.asarray([60, 230, 120], dtype=np.float32)[None, None, :]
            * prob_center[..., None]
            * 0.9
        )
        return np.clip(float_img, 0, 255).astype(np.uint8)

    if mode == "mask":
        out = (out.astype(np.float32) * 0.28).astype(np.uint8)
        if use_gt:
            out = blend_color(out, dilate_binary(gt_mask, 1), (40, 220, 90), 0.30)
        out = blend_color(out, dilate_binary(pred_mask, 1), (255, 70, 70), 0.68)
        return out

    if mode == "center":
        out = (out.astype(np.float32) * 0.55).astype(np.uint8)
        if use_gt and gt_center is not None:
            out = blend_color(out, dilate_binary(gt_center, 1), (70, 150, 255), 0.95)
        out = blend_color(out, dilate_binary(pred_center, 2), (255, 220, 40), 0.95)
        return out

    return out


# === UI_CLASS ===


class FilamentUIApp(tk.Tk):
    def __init__(
        self,
        path: str | Path | None = None,
        checkpoint: str | Path | None = None,
        device_name: str = "auto",
    ) -> None:
        super().__init__()

        self.device = resolve_device(device_name)
        self.use_amp = self.device.type == "cuda"

        self.model = None
        self.model_config: dict = {}
        self.train_args: dict = {}
        self.ckpt_path: Path | None = None
        self.model_name_var = tk.StringVar(value="модель не загружена")

        self.frames: list[np.ndarray] = []
        self.meta: dict = {}
        self.current_path: Path | None = None
        self.gt_masks: np.ndarray | None = None
        self.gt_centers: np.ndarray | None = None
        self.gt_tracks: list[list[TrackInstance]] = []
        self.probs: np.ndarray | None = None
        self.pred_tracks: list[list[TrackInstance]] | None = None

        self.n_frames = 0
        self.index = 0
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0

        self._photo: ImageTk.PhotoImage | None = None
        self._render_job: str | None = None
        self._play_job: str | None = None
        self._playing = False
        self._drag_start: tuple[int, int, float, float] | None = None
        self._syncing_slider = False

        self._busy = False
        self._pending_predict = False
        self._job_id = 0
        self._doc_seq = 0
        self._result_queue: queue.Queue = queue.Queue()
        self._poll_job: str | None = None
        self._last_error = ""

        self._track_busy = False
        self._pending_track = False
        self._track_job_id = 0
        self._track_debounce_job: str | None = None
        self._track_error = ""

        self.mode_var = tk.StringVar(value="Наложение + треки")
        self.show_gt_var = tk.BooleanVar(value=True)
        self.show_tracks_var = tk.BooleanVar(value=True)
        self.show_trails_var = tk.BooleanVar(value=True)
        self.show_gt_tracks_var = tk.BooleanVar(value=False)
        self.mask_thr_var = tk.DoubleVar(value=DEFAULT_MASK_THRESHOLD)
        self.center_thr_var = tk.DoubleVar(value=DEFAULT_CENTER_THRESHOLD)
        self.fps_var = tk.DoubleVar(value=5.0)
        self.frame_var = tk.DoubleVar(value=0.0)
        self.pos_var = tk.StringVar(value="Кадр 0 / 0")
        self.status_var = tk.StringVar(value="Откройте ZIP или TIFF — сегментация запустится автоматически.")

        self.title("FilamentUI — сегментация филаментов")
        self.geometry("1280x860")
        self.minsize(900, 620)
        self.configure(bg="#1e1e1e")

        self._setup_style()
        self._build_ui()
        self._bind_events()

        initial_ckpt = Path(checkpoint) if checkpoint else find_latest_checkpoint()
        if initial_ckpt is not None:
            self._load_model(initial_ckpt, silent=True)

        if path is not None:
            self.after(120, lambda: self.open_path(path))
        self.after(120, self._first_render)

    # ----- интерфейс -------------------------------------------------------

    def _setup_style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        bg = "#1e1e1e"
        fg = "#e8e8e8"
        style.configure("TFrame", background=bg)
        style.configure("TLabel", background=bg, foreground=fg)
        style.configure("TButton", padding=(8, 3))
        style.configure("TCheckbutton", background=bg, foreground=fg)
        style.configure("Horizontal.TScale", background=bg, troughcolor="#3a3a3a")
        style.configure("TSeparator", background="#3a3a3a")
        style.configure("TCombobox", padding=(4, 2))

    def _build_ui(self) -> None:
        top = ttk.Frame(self, padding=(8, 6))
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(top, text="Открыть ZIP", command=self.open_zip_dialog).pack(
            side=tk.LEFT, padx=(0, 4)
        )
        ttk.Button(top, text="Открыть изображение", command=self.open_image_dialog).pack(
            side=tk.LEFT, padx=(0, 8)
        )
        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=4)

        ttk.Button(top, text="Модель...", command=self.open_model_dialog).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        ttk.Label(top, textvariable=self.model_name_var, width=34).pack(
            side=tk.LEFT, padx=(0, 8)
        )
        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=4)

        self.predict_btn = ttk.Button(
            top, text="Сегментировать", command=self.start_prediction
        )
        self.predict_btn.pack(side=tk.LEFT, padx=(4, 8))

        ttk.Label(top, text="Вид:").pack(side=tk.LEFT, padx=(4, 2))
        self.mode_combo = ttk.Combobox(
            top,
            state="readonly",
            width=14,
            values=[label for label, _ in VIEW_MODES],
            textvariable=self.mode_var,
        )
        self.mode_combo.pack(side=tk.LEFT, padx=(0, 8))
        self.mode_combo.bind("<<ComboboxSelected>>", self._on_view_changed)

        self.gt_check = ttk.Checkbutton(
            top,
            text="GT из ZIP",
            variable=self.show_gt_var,
            command=self._schedule_render,
        )
        self.gt_check.state(["disabled"])
        self.gt_check.pack(side=tk.LEFT, padx=(0, 8))

        ttk.Button(top, text="Вписать", command=self.reset_view).pack(
            side=tk.RIGHT, padx=(4, 0)
        )
        ttk.Button(top, text="Сохранить PNG", command=self.save_png).pack(
            side=tk.RIGHT, padx=(4, 0)
        )

        self.canvas = tk.Canvas(
            self,
            bg="#0c0c0c",
            highlightthickness=0,
            takefocus=True,
        )
        self.canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        bottom = ttk.Frame(self, padding=(8, 6))
        bottom.pack(side=tk.BOTTOM, fill=tk.X)

        nav = ttk.Frame(bottom)
        nav.pack(fill=tk.X)
        ttk.Label(nav, textvariable=self.pos_var, width=15).pack(side=tk.LEFT)
        self.prev_btn = ttk.Button(nav, text="◀", width=4, command=self.prev_frame)
        self.prev_btn.pack(side=tk.LEFT, padx=(0, 4))
        self.play_btn = ttk.Button(
            nav, text="▶ Играть", width=11, command=self.toggle_play
        )
        self.play_btn.pack(side=tk.LEFT, padx=(0, 4))
        self.next_btn = ttk.Button(nav, text="▶", width=4, command=self.next_frame)
        self.next_btn.pack(side=tk.LEFT, padx=(0, 8))

        ttk.Label(nav, text="FPS:").pack(side=tk.LEFT, padx=(4, 3))
        fps_spin = ttk.Spinbox(
            nav,
            from_=1,
            to=30,
            increment=1,
            width=5,
            textvariable=self.fps_var,
            command=self._on_fps_changed,
        )
        fps_spin.pack(side=tk.LEFT, padx=(0, 8))
        fps_spin.bind("<Return>", lambda _event: self._on_fps_changed())

        self.frame_scale = ttk.Scale(
            nav,
            from_=0,
            to=1,
            variable=self.frame_var,
            command=self._on_frame_scale,
        )
        self.frame_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 6))
        self.frame_scale.state(["disabled"])

        sliders = ttk.Frame(bottom)
        sliders.pack(fill=tk.X, pady=(6, 0))

        ttk.Label(sliders, text="Порог маски:").pack(side=tk.LEFT)
        ttk.Scale(
            sliders,
            from_=0.05,
            to=0.95,
            variable=self.mask_thr_var,
            command=self._on_threshold_changed,
            length=150,
        ).pack(side=tk.LEFT, padx=(4, 4))
        self.mask_thr_lbl = ttk.Label(
            sliders, text=f"{float(self.mask_thr_var.get()):.2f}", width=5
        )
        self.mask_thr_lbl.pack(side=tk.LEFT, padx=(0, 12))

        ttk.Label(sliders, text="Порог центра:").pack(side=tk.LEFT)
        ttk.Scale(
            sliders,
            from_=0.05,
            to=0.95,
            variable=self.center_thr_var,
            command=self._on_threshold_changed,
            length=150,
        ).pack(side=tk.LEFT, padx=(4, 4))
        self.center_thr_lbl = ttk.Label(
            sliders, text=f"{float(self.center_thr_var.get()):.2f}", width=5
        )
        self.center_thr_lbl.pack(side=tk.LEFT, padx=(0, 12))

        self.tracks_check = ttk.Checkbutton(
            sliders,
            text="Треки + ID",
            variable=self.show_tracks_var,
            command=self._schedule_render,
        )
        self.tracks_check.pack(side=tk.LEFT, padx=(0, 8))
        self.gt_tracks_check = ttk.Checkbutton(
            sliders,
            text="GT-треки",
            variable=self.show_gt_tracks_var,
            command=self._schedule_render,
        )
        self.gt_tracks_check.state(["disabled"])
        self.gt_tracks_check.pack(side=tk.LEFT, padx=(0, 8))
        self.trails_check = ttk.Checkbutton(
            sliders,
            text="Шлейф движения",
            variable=self.show_trails_var,
            command=self._schedule_render,
        )
        self.trails_check.pack(side=tk.LEFT, padx=(0, 8))

        self.gt_hint = ttk.Label(
            sliders,
            text="GT: mask.tif / centerline.tif / tracks.csv",
        )
        self.gt_hint.pack(side=tk.RIGHT)

        ttk.Label(bottom, textvariable=self.status_var, anchor="w").pack(
            fill=tk.X, pady=(6, 0)
        )

    def _bind_events(self) -> None:
        self.canvas.bind("<Configure>", lambda _event: self._schedule_render())
        self.canvas.bind("<MouseWheel>", self._on_mousewheel)
        self.canvas.bind("<ButtonPress-1>", self._on_drag_start)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_drag_end)
        self.canvas.bind("<Double-Button-1>", lambda _event: self.reset_view())

        self.bind("<Left>", lambda _event: self.step(-1))
        self.bind("<Right>", lambda _event: self.step(1))
        self.bind("<Prior>", lambda _event: self.step(-10))
        self.bind("<Next>", lambda _event: self.step(10))
        self.bind("<Home>", lambda _event: self.goto(0))
        self.bind("<End>", lambda _event: self.goto(self.n_frames - 1))
        self.bind("<space>", lambda _event: self.toggle_play())
        self.bind("<plus>", lambda _event: self.zoom_by(1.25))
        self.bind("<equal>", lambda _event: self.zoom_by(1.25))
        self.bind("<minus>", lambda _event: self.zoom_by(0.8))
        self.bind("<KeyPress-f>", lambda _event: self.reset_view())
        self.bind("<KeyPress-F>", lambda _event: self.reset_view())
        self.bind("<KeyPress-s>", lambda _event: self.save_png())
        self.bind("<KeyPress-S>", lambda _event: self.save_png())
        self.bind("<Control-o>", lambda _event: self.open_zip_dialog())
        self.bind("<Control-O>", lambda _event: self.open_zip_dialog())
        self.bind("<Control-t>", lambda _event: self.open_image_dialog())
        self.bind("<Control-T>", lambda _event: self.open_image_dialog())
        self.bind("<Control-m>", lambda _event: self.open_model_dialog())
        self.bind("<Control-M>", lambda _event: self.open_model_dialog())

        self.protocol("WM_DELETE_WINDOW", self._on_close)


# === UI_OPEN ===


    # ----- открытие файлов и модели ----------------------------------------

    def _dialog_initial_dir(self) -> Path:
        candidates: list[Path] = []
        if self.current_path is not None:
            candidates.append(self.current_path.parent)
        candidates.append(Path.cwd() / "data")
        candidates.append(Path(__file__).resolve().parent / "data")
        candidates.append(Path.cwd())
        for candidate in candidates:
            if candidate.is_dir():
                return candidate
        return Path.cwd()

    def _display_name(self) -> str:
        if not self.meta:
            return "файл не выбран"
        return str(
            self.meta.get("display_name")
            or self.meta.get("path")
            or (self.current_path.name if self.current_path else "изображение")
        )

    def open_path(self, path: str | Path) -> None:
        p = Path(path).expanduser()
        if self._playing:
            self.pause()
        try:
            if p.suffix.lower() == ".zip":
                frames, meta = load_tiff_from_zip(p)
                gt_masks, gt_centers = load_gt_from_zip(p, frames)
                gt_tracks = load_tracks_from_zip(p, n_frames=len(frames))
            else:
                frames, meta = load_tiff(p)
                gt_masks, gt_centers = None, None
                gt_tracks = []
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Ошибка открытия", str(exc))
            return
        self._set_document(p, frames, meta, gt_masks, gt_centers, gt_tracks)

    def open_zip_dialog(self) -> None:
        if self._playing:
            self.pause()
        fname = filedialog.askopenfilename(
            title="Выбрать ZIP-архив",
            initialdir=str(self._dialog_initial_dir()),
            filetypes=[("ZIP-архивы", "*.zip *.ZIP"), ("Все файлы", "*.*")],
        )
        if fname:
            self.open_path(fname)

    def open_image_dialog(self) -> None:
        if self._playing:
            self.pause()
        fname = filedialog.askopenfilename(
            title="Выбрать TIFF или изображение",
            initialdir=str(self._dialog_initial_dir()),
            filetypes=[
                ("TIFF-файлы", "*.tif *.tiff *.TIF *.TIFF"),
                ("Изображения", "*.png *.jpg *.jpeg *.bmp *.webp"),
                ("Все файлы", "*.*"),
            ],
        )
        if fname:
            self.open_path(fname)

    def open_tiff_dialog(self) -> None:
        self.open_image_dialog()

    def open_model_dialog(self) -> None:
        initial = self.ckpt_path.parent if self.ckpt_path else Path.cwd() / "runs"
        fname = filedialog.askopenfilename(
            title="Выбрать checkpoint модели (.pt)",
            initialdir=str(initial if initial.is_dir() else Path.cwd()),
            filetypes=[("PyTorch checkpoint", "*.pt"), ("Все файлы", "*.*")],
        )
        if not fname:
            return
        if self._load_model(Path(fname)):
            if self.frames:
                self.start_prediction()

    def _load_model(self, path: Path, silent: bool = False) -> bool:
        try:
            model, model_config, train_args, ckpt = load_model(path, self.device)
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"Не удалось загрузить модель: {exc}"
            self._schedule_render()
            if not silent:
                messagebox.showerror("Ошибка загрузки модели", str(exc))
            else:
                self.status_var.set(self._last_error)
            return False

        self.model = model
        self.model_config = model_config
        self.train_args = train_args
        self.ckpt_path = path
        name = path.parent.parent.name + "/" + path.name if path.parent.parent else path.name
        epoch_raw = ckpt.get("epoch")
        epoch_txt = str(int(epoch_raw) + 1) if isinstance(epoch_raw, int) else "?"
        self.model_name_var.set(f"{name} (эпоха {epoch_txt})")
        self._last_error = ""
        self._schedule_render()
        return True

    def _set_document(
        self,
        path: Path,
        frames: list[np.ndarray],
        meta: dict,
        gt_masks: np.ndarray | None,
        gt_centers: np.ndarray | None,
        gt_tracks: list[list[TrackInstance]] | None = None,
    ) -> None:
        self.frames = list(frames)
        self.meta = dict(meta)
        self.current_path = path
        self.n_frames = len(self.frames)
        self.index = 0
        self.gt_masks = gt_masks
        self.gt_centers = gt_centers
        self.gt_tracks = list(gt_tracks or [])
        self.probs = None
        self.pred_tracks = None
        self._track_error = ""
        self._pending_track = False
        self._track_job_id += 1
        self._last_error = ""
        self._doc_seq += 1
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._photo = None
        self._syncing_slider = True
        try:
            self.frame_var.set(0.0)
        finally:
            self._syncing_slider = False

        if self.n_frames > 1:
            self.frame_scale.configure(to=float(self.n_frames - 1))
            self.frame_scale.state(["!disabled"])
        else:
            self.frame_scale.configure(to=1.0)
            self.frame_scale.state(["disabled"])

        if self.gt_masks is not None:
            self.gt_check.state(["!disabled"])
        else:
            self.gt_check.state(["disabled"])

        if self.gt_tracks:
            self.gt_tracks_check.state(["!disabled"])
        else:
            self.gt_tracks_check.state(["disabled"])
            self.show_gt_tracks_var.set(False)

        self.pos_var.set(f"Кадр 1 / {self.n_frames}" if self.n_frames else "Кадр 0 / 0")
        self.title(f"FilamentUI — {self._display_name()}")
        self._schedule_render()
        self.canvas.focus_set()

        if self.model is not None:
            self.start_prediction()
        else:
            ckpt = find_latest_checkpoint()
            if ckpt is not None and self._load_model(ckpt, silent=True):
                self.start_prediction()
            else:
                self.status_var.set(
                    "Модель не загружена. Нажмите «Модель...» и выберите best.pt."
                )


# === UI_PREDICT ===


    # ----- сегментация в фоне ----------------------------------------------

    def start_prediction(self) -> None:
        if not self.frames:
            messagebox.showinfo("Нет файла", "Сначала откройте ZIP-архив или TIFF-файл.")
            return
        if self.model is None:
            ckpt = find_latest_checkpoint()
            if ckpt is None or not self._load_model(ckpt, silent=True):
                messagebox.showinfo(
                    "Модель не загружена",
                    "Нажмите «Модель...» и выберите checkpoint best.pt.",
                )
                return
        if self._busy:
            self._pending_predict = True
            self.status_var.set("Сегментация уже идёт — новая задача будет запущена следом.")
            return

        self._busy = True
        self._pending_predict = False
        self._last_error = ""
        self._job_id += 1
        job_id = self._job_id
        doc_id = self._doc_seq
        frames = self.frames
        model = self.model
        train_args = dict(self.train_args)
        device = self.device
        use_amp = self.use_amp
        mask_thr = float(self.mask_thr_var.get())
        center_thr = float(self.center_thr_var.get())

        self.probs = None
        self.pred_tracks = None
        self._track_error = ""
        self.predict_btn.state(["disabled"])
        self.status_var.set("Сегментация и трекинг...")
        self._schedule_render()

        worker = threading.Thread(
            target=self._predict_worker,
            args=(
                job_id, doc_id, frames, model, train_args, device, use_amp,
                mask_thr, center_thr,
            ),
            daemon=True,
        )
        worker.start()
        self._schedule_poll()

    def _predict_worker(
        self,
        job_id: int,
        doc_id: int,
        frames: list[np.ndarray],
        model,
        train_args: dict,
        device: torch.device,
        use_amp: bool,
        mask_thr: float,
        center_thr: float,
    ) -> None:
        try:
            gray = frames_to_gray(frames)
            p_low = float(train_args.get("p_low", 1.0))
            p_high = float(train_args.get("p_high", 99.0))
            images = normalize_frames(gray, p_low, p_high)
            n_frames, height, width = images.shape
            tile = int(train_args.get("image_size", 256))
            if tile > min(height, width):
                tile = (min(height, width) // 32) * 32
            if tile < 32:
                raise ValueError(
                    f"Кадр слишком мал для инференса: {height}x{width} "
                    "(нужно минимум 32x32)"
                )
            overlap = max(1, tile // 4)
            probs = predict_probabilities(
                model,
                images,
                tile,
                overlap,
                device,
                use_amp,
                log_every=0,
            )
            tracks = extract_tracks_from_probs(
                probs,
                mask_thr=mask_thr,
                center_thr=center_thr,
                center_low=center_low_for(center_thr),
                **TRACK_PARAMS,
            )
            payload = {
                "probs": probs,
                "tracks": tracks,
                "tile": tile,
                "overlap": overlap,
                "p_low": p_low,
                "p_high": p_high,
                "mask_thr": mask_thr,
                "center_thr": center_thr,
            }
            self._result_queue.put(("ok", job_id, doc_id, payload))
        except Exception as exc:  # noqa: BLE001
            self._result_queue.put(
                ("err", job_id, doc_id, f"{type(exc).__name__}: {exc}")
            )

    def _schedule_tracking_rebuild(self) -> None:
        if self._track_debounce_job is not None:
            try:
                self.after_cancel(self._track_debounce_job)
            except tk.TclError:
                pass
        self._track_debounce_job = self.after(280, self._start_tracking_rebuild)

    def _start_tracking_rebuild(self) -> None:
        self._track_debounce_job = None
        if self.probs is None or not self.frames:
            return
        if self._busy or self._track_busy:
            self._pending_track = True
            return
        self._pending_track = False
        self._track_busy = True
        self._track_job_id += 1
        job_id = self._track_job_id
        doc_id = self._doc_seq
        probs = self.probs
        mask_thr = float(self.mask_thr_var.get())
        center_thr = float(self.center_thr_var.get())
        self._schedule_render()
        worker = threading.Thread(
            target=self._track_worker,
            args=(job_id, doc_id, probs, mask_thr, center_thr),
            daemon=True,
        )
        worker.start()
        self._schedule_poll()

    def _track_worker(
        self,
        job_id: int,
        doc_id: int,
        probs: np.ndarray,
        mask_thr: float,
        center_thr: float,
    ) -> None:
        try:
            tracks = extract_tracks_from_probs(
                probs,
                mask_thr=mask_thr,
                center_thr=center_thr,
                center_low=center_low_for(center_thr),
                **TRACK_PARAMS,
            )
            self._result_queue.put(("track_ok", job_id, doc_id, {"tracks": tracks}))
        except Exception as exc:  # noqa: BLE001
            self._result_queue.put(
                ("track_err", job_id, doc_id, f"{type(exc).__name__}: {exc}")
            )

    def _schedule_poll(self) -> None:
        if self._poll_job is None:
            self._poll_job = self.after(100, self._poll_worker)

    def _poll_worker(self) -> None:
        self._poll_job = None
        while True:
            try:
                status, job_id, doc_id, payload = self._result_queue.get_nowait()
            except queue.Empty:
                break
            if status in ("ok", "err"):
                if job_id != self._job_id:
                    continue
                self._busy = False
                self.predict_btn.state(["!disabled"])
                if status == "ok":
                    if doc_id == self._doc_seq:
                        self.probs = payload["probs"]
                        self.pred_tracks = payload.get("tracks")
                        self._last_error = ""
                        self._track_error = ""
                        if (
                            abs(float(payload.get("mask_thr", self.mask_thr_var.get())) - float(self.mask_thr_var.get())) > 1e-6
                            or abs(float(payload.get("center_thr", self.center_thr_var.get())) - float(self.center_thr_var.get())) > 1e-6
                        ):
                            self._schedule_tracking_rebuild()
                else:
                    if doc_id == self._doc_seq:
                        self.probs = None
                        self.pred_tracks = None
                        self._last_error = str(payload)
                        messagebox.showerror("Ошибка сегментации", self._last_error)
                if self._pending_predict and self.model is not None and self.frames:
                    self._pending_predict = False
                    self.after(20, self.start_prediction)
                else:
                    self._schedule_render()
            elif status in ("track_ok", "track_err"):
                self._track_busy = False
                if job_id == self._track_job_id and doc_id == self._doc_seq:
                    if status == "track_ok" and self.probs is not None:
                        self.pred_tracks = payload["tracks"]
                        self._track_error = ""
                    else:
                        self._track_error = str(payload)
                    self._schedule_render()
                if self._pending_track:
                    self._pending_track = False
                    if self.probs is not None and not self._busy:
                        self.after(20, self._start_tracking_rebuild)

        if self._busy or self._track_busy:
            self._schedule_poll()

    def _on_view_changed(self, _event: tk.Event | None = None) -> None:
        self._schedule_render()

    def _on_threshold_changed(self, _value: str | None = None) -> None:
        self.mask_thr_lbl.configure(text=f"{float(self.mask_thr_var.get()):.2f}")
        self.center_thr_lbl.configure(text=f"{float(self.center_thr_var.get()):.2f}")
        self._schedule_render()
        if self.probs is not None and not self._busy:
            self._schedule_tracking_rebuild()


# === UI_RENDER ===


    # ----- отрисовка -------------------------------------------------------

    def _compose_current(self) -> Image.Image | None:
        if not self.frames:
            return None
        base_pil, _, _ = frame_to_pil(self.frames[self.index], 1.0, 99.0)
        base = np.asarray(base_pil.convert("RGB"))
        height, width = base.shape[:2]

        probs = None
        if (
            self.probs is not None
            and self.probs.shape[0] > self.index
            and self.probs.shape[2:] == (height, width)
        ):
            probs = self.probs

        gt_mask = None
        gt_center = None
        if self.gt_masks is not None and self.gt_masks.shape[0] > self.index:
            if self.gt_masks.shape[1:] == (height, width):
                gt_mask = self.gt_masks[self.index]
                if self.gt_centers is not None:
                    gt_center = self.gt_centers[self.index]

        mode_key = MODE_KEY_BY_LABEL.get(self.mode_var.get(), "overlay")
        out = compose_display(
            base,
            mode_key,
            probs,
            self.index,
            float(self.mask_thr_var.get()),
            float(self.center_thr_var.get()),
            gt_mask,
            gt_center,
            bool(self.show_gt_var.get()),
        )

        pred_tracks_t = None
        if (
            self.pred_tracks is not None
            and len(self.pred_tracks) > self.index
        ):
            pred_tracks_t = self.pred_tracks[self.index]
        gt_tracks_t = None
        if self.gt_tracks and len(self.gt_tracks) > self.index:
            gt_tracks_t = self.gt_tracks[self.index]

        can_draw_tracks = mode_key not in ("raw", "probability")
        show_gt_tracks = (
            can_draw_tracks
            and bool(self.show_gt_var.get())
            and bool(self.show_gt_tracks_var.get())
            and gt_tracks_t is not None
            and len(gt_tracks_t) > 0
        )
        show_pred_tracks = (
            can_draw_tracks
            and bool(self.show_tracks_var.get())
            and pred_tracks_t is not None
            and len(pred_tracks_t) > 0
        )
        show_trails = bool(self.show_trails_var.get())
        pred_trail = None
        if show_trails and self.pred_tracks is not None and self.index > 0:
            pred_trail = self.pred_tracks[:self.index]
        gt_trail = None
        if show_trails and self.gt_tracks and self.index > 0:
            gt_trail = self.gt_tracks[:self.index]
        if show_gt_tracks:
            out = draw_tracks_overlay(
                out,
                gt_tracks_t,
                show_labels=True,
                line_width=2,
                font_size=13 if len(gt_tracks_t) <= 30 else 11,
                label_prefix="GT",
                trail_frames=gt_trail,
            )
        if show_pred_tracks:
            out = draw_tracks_overlay(
                out,
                pred_tracks_t,
                show_labels=True,
                line_width=2,
                font_size=13 if len(pred_tracks_t) <= 30 else 11,
                label_prefix="ID",
                trail_frames=pred_trail,
            )

        f1 = 13 if width >= 420 else 11
        f2 = 12 if width >= 420 else 10
        header_h = 44
        img = Image.new("RGB", (width, height + header_h), (8, 8, 8))
        img.paste(Image.fromarray(out), (0, header_h))
        draw = ImageDraw.Draw(img)

        legend = LEGEND_TEXT.get(mode_key, "")
        if not bool(self.show_tracks_var.get()) and mode_key in ("overlay", "tracks"):
            legend = "Красный — маска; треки скрыты (включите «Треки + ID»)"
        if show_pred_tracks:
            legend = "Линии — треки, шлейфы — полная дорожка движения, подписи — ID"
        if show_gt_tracks:
            legend += " | GT-треки: подписи «GT n»"
        if bool(self.show_gt_var.get()) and gt_mask is not None and mode_key != "probability":
            if not show_gt_tracks:
                legend += " | GT: зелёный/синий"
        if len(legend) > 70 and width < 600:
            legend = legend[:67] + "..."
        draw.text((6, 4), legend, font=get_font(f1), fill=(235, 235, 235))

        if self._busy:
            line2 = "Идёт сегментация и трекинг..."
        elif self._last_error:
            line2 = ("Ошибка: " + self._last_error)[:90]
        elif probs is None:
            line2 = "Предсказания ещё нет"
        else:
            mask_thr = float(self.mask_thr_var.get())
            center_thr = float(self.center_thr_var.get())
            pred_mask = postprocess_mask(probs[self.index, 0], mask_thr)
            pred_center = postprocess_center(
                probs[self.index, 1],
                probs[self.index, 0],
                center_thr=center_thr,
                center_low=center_low_for(center_thr),
                mask_thr=mask_thr,
                gate_radius=CENTER_GATE_RADIUS,
            )
            if gt_mask is not None:
                mm = binary_metrics(pred_mask, gt_mask)
                cm = binary_metrics(
                    pred_center,
                    gt_center if gt_center is not None else np.zeros_like(pred_center),
                )
                line2 = (
                    f"маска Dice {mm['dice']:.3f} | "
                    f"центр Dice {cm['dice']:.3f}"
                )
            else:
                line2 = (
                    f"маска: {int(pred_mask.sum())} px | "
                    f"центр: {int(pred_center.sum())} px | "
                    f"порог {mask_thr:.2f}/{center_thr:.2f}"
                )
            if self._track_busy:
                line2 += " | трекинг..."
            elif self._track_error:
                line2 += " | трекинг: ошибка"
            elif pred_tracks_t is not None:
                line2 += f" | треков: {len(pred_tracks_t)}"
                if gt_tracks_t:
                    line2 += f" (GT {len(gt_tracks_t)})"
        draw.text((6, 22), line2, font=get_font(f2), fill=(190, 190, 190))
        return img

    def _first_render(self) -> None:
        self.update_idletasks()
        self.canvas.focus_set()
        self._render()

    def _schedule_render(self) -> None:
        if self._render_job is not None:
            return
        self._render_job = self.after(25, self._render)

    def _render(self) -> None:
        self._render_job = None
        if not self.winfo_exists():
            return

        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw <= 1 or ch <= 1:
            return

        if not self.frames:
            self.canvas.delete("all")
            self.canvas.create_text(
                cw / 2.0,
                ch / 2.0,
                text=(
                    "Откройте ZIP или TIFF\n"
                    "Сегментация появится сразу после загрузки"
                ),
                fill="#9a9a9a",
                font=("Segoe UI", 14),
                justify=tk.CENTER,
            )
            self._update_status()
            return

        pil_img = self._compose_current()
        if pil_img is None:
            return

        w, h = pil_img.size
        fit = min(cw / w, ch / h) * 0.98
        scale = fit * self.zoom
        tw = max(1, int(round(w * scale)))
        th = max(1, int(round(h * scale)))

        resample = (
            Image.Resampling.NEAREST
            if scale >= 2.0
            else Image.Resampling.LANCZOS
        )
        display = pil_img.resize((tw, th), resample)
        self._photo = ImageTk.PhotoImage(display)

        self.canvas.delete("all")
        cx = cw / 2.0 + self.pan_x
        cy = ch / 2.0 + self.pan_y
        self.canvas.create_image(
            cx, cy, image=self._photo, anchor="center", tags="frame"
        )
        self._update_status()

    def _update_status(self) -> None:
        if not self.frames:
            self.pos_var.set("Кадр 0 / 0")
            if self.model is None:
                self.status_var.set(
                    "Откройте ZIP или TIFF — модель пока не загружена. "
                    "Нажмите «Модель...»."
                )
            else:
                self.status_var.set(
                    f"Откройте ZIP или TIFF — сегментация запустится сразу. "
                    f"Модель: {self.model_name_var.get()}"
                )
            return

        self.pos_var.set(f"Кадр {self.index + 1} / {self.n_frames}")
        if self._busy:
            state_txt = "сегментация и трекинг..."
        elif self._last_error:
            state_txt = "ошибка сегментации"
        elif self.probs is None:
            state_txt = "нет предсказания"
        elif self._track_busy:
            state_txt = "сегментация готова, трекинг..."
        else:
            n_tr = 0
            if self.pred_tracks and self.pred_tracks[self.index]:
                n_tr = len(self.pred_tracks[self.index])
            state_txt = f"готово, треков на кадре: {n_tr}"

        shape = self.meta.get("shape")
        shape_txt = "×".join(str(x) for x in shape) if shape else "?"
        self.status_var.set(
            f"{self._display_name()}  •  {shape_txt}  •  {state_txt}  •  "
            f"модель: {self.model_name_var.get()}  •  "
            f"вид: {self.mode_var.get()}  •  масштаб {self.zoom * 100:.0f}%"
        )

    # ----- навигация и воспроизведение ------------------------------------

    def _sync_slider(self) -> None:
        self._syncing_slider = True
        try:
            self.frame_var.set(float(self.index))
        finally:
            self._syncing_slider = False
        if self.n_frames > 0:
            self.pos_var.set(f"Кадр {self.index + 1} / {self.n_frames}")
        else:
            self.pos_var.set("Кадр 0 / 0")

    def _on_frame_scale(self, value: str) -> None:
        if self._syncing_slider or self.n_frames <= 0:
            return
        try:
            idx = int(round(float(value)))
        except ValueError:
            return
        if self._playing:
            self.pause()
        idx = max(0, min(self.n_frames - 1, idx))
        if idx != self.index:
            self.index = idx
            self._schedule_render()
        self.pos_var.set(f"Кадр {self.index + 1} / {self.n_frames}")

    def goto(self, index: int) -> None:
        if not self.frames:
            return
        if self._playing:
            self.pause()
        index = max(0, min(self.n_frames - 1, int(index)))
        if index == self.index:
            return
        self.index = index
        self._sync_slider()
        self._schedule_render()

    def step(self, delta: int) -> None:
        if not self.frames or self.n_frames <= 1:
            return
        if self._playing:
            self.pause()
        index = max(0, min(self.n_frames - 1, self.index + int(delta)))
        if index != self.index:
            self.index = index
            self._sync_slider()
            self._schedule_render()

    def prev_frame(self) -> None:
        self.step(-1)

    def next_frame(self) -> None:
        self.step(1)

    def toggle_play(self) -> None:
        if self.n_frames <= 1:
            return
        if self._playing:
            self.pause()
        else:
            self.play()

    def play(self) -> None:
        if self._playing or self.n_frames <= 1:
            return
        self._playing = True
        self.play_btn.configure(text="⏸ Пауза")
        self._schedule_play_tick()

    def pause(self) -> None:
        self._playing = False
        self.play_btn.configure(text="▶ Играть")
        if self._play_job is not None:
            try:
                self.after_cancel(self._play_job)
            except tk.TclError:
                pass
            self._play_job = None

    def _get_fps(self) -> float:
        try:
            fps = float(self.fps_var.get())
        except (ValueError, tk.TclError):
            fps = 5.0
        return max(1.0, min(60.0, fps))

    def _on_fps_changed(self) -> None:
        fps = self._get_fps()
        self.fps_var.set(fps)
        if self._playing:
            if self._play_job is not None:
                try:
                    self.after_cancel(self._play_job)
                except tk.TclError:
                    pass
                self._play_job = None
            self._schedule_play_tick()

    def _schedule_play_tick(self) -> None:
        delay = max(20, int(round(1000.0 / self._get_fps())))
        self._play_job = self.after(delay, self._play_tick)

    def _play_tick(self) -> None:
        self._play_job = None
        if not self._playing or not self.frames:
            return
        self.index = (self.index + 1) % self.n_frames
        self._sync_slider()
        self._schedule_render()
        self._schedule_play_tick()

    # ----- масштаб и панорамирование --------------------------------------

    def reset_view(self) -> None:
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._schedule_render()

    def zoom_by(self, factor: float) -> None:
        self.zoom = max(0.2, min(20.0, self.zoom * factor))
        self._schedule_render()

    def _on_mousewheel(self, event: tk.Event) -> None:
        if not event.delta:
            return
        old_zoom = self.zoom
        factor = 1.1 ** (event.delta / 120.0)
        new_zoom = max(0.2, min(20.0, old_zoom * factor))
        if new_zoom == old_zoom:
            return

        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        old_pan_x, old_pan_y = self.pan_x, self.pan_y
        ratio = new_zoom / old_zoom
        px, py = float(event.x), float(event.y)
        self.pan_x = (px - cw / 2.0) - (px - cw / 2.0 - old_pan_x) * ratio
        self.pan_y = (py - ch / 2.0) - (py - ch / 2.0 - old_pan_y) * ratio
        self.zoom = new_zoom
        self._schedule_render()

    def _on_drag_start(self, event: tk.Event) -> None:
        self._drag_start = (int(event.x), int(event.y), self.pan_x, self.pan_y)
        self.canvas.configure(cursor="fleur")

    def _on_drag(self, event: tk.Event) -> None:
        if self._drag_start is None:
            return
        x0, y0, pan_x0, pan_y0 = self._drag_start
        self.pan_x = pan_x0 + (event.x - x0)
        self.pan_y = pan_y0 + (event.y - y0)
        self._schedule_render()

    def _on_drag_end(self, _event: tk.Event) -> None:
        self._drag_start = None
        self.canvas.configure(cursor="")

    # ----- сохранение и закрытие ------------------------------------------

    def save_png(self) -> None:
        if not self.frames:
            messagebox.showinfo(
                "Нет файла", "Сначала откройте ZIP-архив или TIFF-файл."
            )
            return
        if self._playing:
            self.pause()
        pil_img = self._compose_current()
        if pil_img is None:
            return
        if self.current_path is not None:
            stem = self.current_path.stem
        else:
            stem = "frame"
        default_name = f"{stem}_frame{self.index + 1:04d}_seg.png"
        out = filedialog.asksaveasfilename(
            title="Сохранить кадр с сегментацией",
            defaultextension=".png",
            initialfile=default_name,
            filetypes=[("PNG", "*.png"), ("Все файлы", "*.*")],
        )
        if not out:
            return
        try:
            pil_img.save(out)
            self.status_var.set(f"Сохранено: {out}")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Ошибка сохранения", str(exc))

    def _on_close(self) -> None:
        self.pause()
        self._job_id += 1
        for attr in ("_render_job", "_poll_job", "_track_debounce_job"):
            job = getattr(self, attr, None)
            if job is not None:
                try:
                    self.after_cancel(job)
                except tk.TclError:
                    pass
                setattr(self, attr, None)
        self.destroy()


# === UI_CLI ===


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="FilamentUI — просмотр TIFF/ZIP с мгновенной сегментацией филаментов",
    )
    p.add_argument("path", nargs="?", default=None, help="ZIP-архив или TIFF-файл")
    p.add_argument(
        "--checkpoint",
        default=None,
        help="checkpoint .pt; по умолчанию последний runs/*/checkpoints/best.pt",
    )
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return p.parse_args(argv)


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass

    args = parse_args(argv)
    try:
        app = FilamentUIApp(
            path=args.path,
            checkpoint=args.checkpoint,
            device_name=args.device,
        )
    except tk.TclError as exc:
        print(f"Не удалось открыть окно: {exc}", file=sys.stderr)
        return 1
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())





