#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TiffRider — чтение и просмотр TIFF-файлов и ZIP-архивов с ними.

Поддерживает однокадровые и многостраничные TIFF (включая 16-битные
последовательности 512x512), чтение TIFF напрямую из ZIP-архивов,
масштабирование, перетаскивание, выбор кадра, воспроизведение и
настройку контраста по перцентилям.

Примеры:
    python tiffrider.py
    python tiffrider.py data/S0001/stack.tif
    python tiffrider.py data/S0001.zip
    python tiffrider.py data/S0001.zip --info
    python tiffrider.py data/S0001.zip --frame 5 --save-png frame5.png
"""

from __future__ import annotations

import argparse
import io
import sys
import tkinter as tk
import zipfile
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np

try:
    from PIL import Image, ImageTk
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Не найдена библиотека Pillow. Установите её командой:\n"
        "    pip install pillow"
    ) from exc


# ---------------------------------------------------------------------------
# Чтение TIFF и ZIP
# ---------------------------------------------------------------------------

def _normalize_layout(arr: np.ndarray) -> np.ndarray:
    """Приводит одноканальные страницы к форме (H, W)."""
    if arr.ndim == 3 and arr.shape[2] == 1:
        return arr[..., 0]
    return arr


def _is_tiff_name(name: str) -> bool:
    return name.lower().endswith((".tif", ".tiff"))


def _load_with_pillow(source) -> tuple[list[np.ndarray], dict]:
    with Image.open(source) as im:
        n_frames = int(getattr(im, "n_frames", 1))
        size = im.size
        mode = im.mode
        frames: list[np.ndarray] = []

        for i in range(n_frames):
            im.seek(i)
            im.load()
            if im.mode in ("P", "PA", "RGBA", "CMYK"):
                page = im.convert("RGB")
            else:
                page = im
            frames.append(_normalize_layout(np.array(page)))

        return frames, {
            "size": size,
            "mode": mode,
            "source": "Pillow",
            "n_frames": n_frames,
        }


def _load_with_tifffile(source) -> tuple[list[np.ndarray], dict]:
    import tifffile

    with tifffile.TiffFile(source) as tif:
        frames = [_normalize_layout(p.asarray()) for p in tif.pages]
        if not frames:
            raise RuntimeError("TIFF не содержит страниц.")
        first = frames[0]
        if first.ndim >= 2:
            size = (int(first.shape[1]), int(first.shape[0]))
        else:
            size = (int(first.size), 1)

        return frames, {
            "size": size,
            "mode": f"tifffile ({first.dtype})",
            "source": "tifffile",
            "n_frames": len(frames),
        }


def _load_pages_from_source(source) -> tuple[list[np.ndarray], dict]:
    """Загружает страницы TIFF из пути или из bytes."""
    is_bytes = isinstance(source, (bytes, bytearray, memoryview))

    def fresh_source():
        return io.BytesIO(bytes(source)) if is_bytes else source

    errors: list[str] = []
    frames: list[np.ndarray] | None = None
    info: dict = {}

    try:
        frames, info = _load_with_pillow(fresh_source())
    except Exception as exc:  # noqa: BLE001 - пробуем запасной ридер
        errors.append(f"Pillow: {exc}")

    if frames is None:
        try:
            frames, info = _load_with_tifffile(fresh_source())
        except ImportError:
            errors.append("tifffile: модуль не установлен (pip install tifffile)")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"tifffile: {exc}")

    if frames is None:
        raise RuntimeError("Не удалось прочитать TIFF.\n" + "\n".join(errors))
    if not frames:
        raise RuntimeError("TIFF не содержит кадров.")

    shapes = {frame.shape for frame in frames}
    if len(shapes) > 1:
        raise RuntimeError(
            "Страницы TIFF имеют разный размер/форму: "
            + ", ".join(str(s) for s in sorted(shapes))
        )

    info["n_frames"] = len(frames)
    info["shape"] = frames[0].shape
    info["dtype"] = str(frames[0].dtype)
    return frames, info


def list_zip_tiffs(zip_path: str | Path) -> list[str]:
    """Возвращает список TIFF-файлов внутри ZIP-архива."""
    zip_path = Path(zip_path).expanduser()
    with zipfile.ZipFile(zip_path, "r") as zf:
        return [
            info.filename
            for info in zf.infolist()
            if not info.is_dir() and _is_tiff_name(info.filename)
        ]


def _choose_preferred_tiff(zip_path: str | Path, members: list[str]) -> str:
    """Выбирает stack.tif, иначе самый большой TIFF в архиве."""
    for member in members:
        if Path(member).name.lower() == "stack.tif":
            return member
    for member in members:
        if "stack" in Path(member).name.lower():
            return member
    with zipfile.ZipFile(zip_path, "r") as zf:
        sizes = {info.filename: info.file_size for info in zf.infolist()}
    return max(members, key=lambda name: sizes.get(name, 0))


def load_tiff_from_zip(
    zip_path: str | Path,
    member: str | None = None,
) -> tuple[list[np.ndarray], dict]:
    """Читает TIFF из ZIP-архива без распаковки на диск."""
    zip_path = Path(zip_path).expanduser()
    if not zip_path.is_file():
        raise FileNotFoundError(f"Архив не найден: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [
            info.filename
            for info in zf.infolist()
            if not info.is_dir() and _is_tiff_name(info.filename)
        ]
        if not members:
            raise RuntimeError("В ZIP-архиве не найдены TIFF-файлы (.tif/.tiff).")

        if member is None:
            member = _choose_preferred_tiff(zip_path, members)
        elif member not in members:
            raise KeyError(f"В архиве нет TIFF-файла: {member}")

        data = zf.read(member)

    frames, info = _load_pages_from_source(data)
    info["path"] = f"{zip_path} :: {member}"
    info["display_name"] = f"{zip_path.name} :: {Path(member).name}"
    info["zip_path"] = str(zip_path)
    info["zip_member"] = member
    return frames, info


def load_tiff(path: str | Path) -> tuple[list[np.ndarray], dict]:
    """Читает TIFF-файл или ZIP-архив с TIFF-файлами.

    Для ZIP по умолчанию выбирается stack.tif (если есть).
    """
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Файл не найден: {path}")

    if path.suffix.lower() == ".zip":
        return load_tiff_from_zip(path)

    frames, info = _load_pages_from_source(path)
    info["path"] = str(path)
    info["display_name"] = path.name
    return frames, info


# ---------------------------------------------------------------------------
# Преобразование изображения для показа
# ---------------------------------------------------------------------------

def normalize_frame(
    frame: np.ndarray,
    low_pct: float = 1.0,
    high_pct: float = 99.0,
) -> tuple[np.ndarray, float, float]:
    """Растягивает интенсивности по перцентилям в uint8.

    Возвращает (uint8-массив, нижнее значение окна, верхнее значение окна).
    """
    arr = np.asarray(frame)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[..., 0]
    if arr.ndim == 3 and arr.shape[2] == 2:
        arr = arr[..., 0]
    if arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[..., :3]

    low_pct, high_pct = sorted((float(low_pct), float(high_pct)))
    low_pct = max(0.0, min(100.0, low_pct))
    high_pct = max(0.0, min(100.0, high_pct))

    work = arr.astype(np.float32, copy=False)
    finite = np.isfinite(work)
    if not finite.any():
        return np.zeros(work.shape, dtype=np.uint8), 0.0, 0.0

    values = work[finite]
    lo, hi = np.percentile(values, [low_pct, high_pct])
    lo, hi = float(lo), float(hi)
    if not np.isfinite(lo):
        lo = float(np.nanmin(values))
    if not np.isfinite(hi):
        hi = float(np.nanmax(values))
    if hi <= lo:
        hi = lo + 1.0

    scaled = np.clip((work - lo) / (hi - lo), 0.0, 1.0)
    scaled = np.where(np.isfinite(scaled), scaled, 0.0)
    out = (scaled * 255.0 + 0.5).astype(np.uint8)
    return out, lo, hi


def frame_to_pil(
    frame: np.ndarray,
    low_pct: float = 1.0,
    high_pct: float = 99.0,
) -> tuple[Image.Image, float, float]:
    """Готовит PIL-изображение кадра для отображения или сохранения в PNG."""
    arr = np.asarray(frame)
    is_color = arr.ndim == 3 and arr.shape[2] >= 3
    low_pct, high_pct = sorted((float(low_pct), float(high_pct)))
    u8, lo, hi = normalize_frame(arr, low_pct, high_pct)
    if is_color:
        return Image.fromarray(u8, mode="RGB"), lo, hi
    return Image.fromarray(u8, mode="L"), lo, hi


def describe_and_print(frames: list[np.ndarray], meta: dict) -> None:
    """Печатает сведения о TIFF/ZIP в консоль (режим --info)."""
    shape_txt = " x ".join(str(x) for x in meta["shape"])
    print(f"Файл:        {meta['path']}")
    print(f"Кадров:      {len(frames)}")
    print(f"Размер:      {meta['size'][0]} x {meta['size'][1]} пикселей")
    print(f"Форма кадра: {shape_txt}")
    print(f"Тип данных:  {meta['dtype']}")
    print(f"Режим:       {meta.get('mode', '?')} (источник: {meta.get('source', '?')})")

    mins: list[float] = []
    maxs: list[float] = []
    p01: list[float] = []
    p99: list[float] = []
    for frame in frames:
        arr = frame.astype(np.float32, copy=False)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            continue
        mins.append(float(finite.min()))
        maxs.append(float(finite.max()))
        p01.append(float(np.percentile(finite, 1)))
        p99.append(float(np.percentile(finite, 99)))

    if mins:
        print(f"Мин/макс:    {min(mins):.6g} / {max(maxs):.6g}")
        print(
            "Перцентили 1% / 99% (медиана по кадрам): "
            f"{float(np.median(p01)):.6g} / {float(np.median(p99)):.6g}"
        )
    print()
    print("Запуск просмотрщика:  python tiffrider.py <файл.tif|архив.zip>")
    print("Сохранение кадра:     python tiffrider.py <файл> --save-png out.png")


# ---------------------------------------------------------------------------
# GUI-просмотрщик
# ---------------------------------------------------------------------------

class TiffRiderApp(tk.Tk):
    def __init__(
        self,
        path: str | Path | None = None,
        frames: list[np.ndarray] | None = None,
        meta: dict | None = None,
        start_frame: int = 0,
        init_low: float = 1.0,
        init_high: float = 99.0,
    ) -> None:
        super().__init__()

        self.frames: list[np.ndarray] = []
        self.meta: dict = {}
        self.n_frames = 0
        self.index = 0

        self.zip_path: Path | None = None
        self._zip_members: list[str] = []

        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._photo: ImageTk.PhotoImage | None = None
        self._render_job: str | None = None
        self._play_job: str | None = None
        self._playing = False
        self._drag_start: tuple[int, int, float, float] | None = None
        self._syncing_slider = False
        self._last_window: tuple[float, float, float, float] | None = None

        self.title("TiffRider")
        self.geometry("1100x780")
        self.minsize(820, 580)
        self.configure(bg="#1e1e1e")

        low = max(0.0, min(50.0, float(init_low)))
        high = max(50.0, min(100.0, float(init_high)))
        self.low_pct = tk.DoubleVar(value=low)
        self.high_pct = tk.DoubleVar(value=high)
        self.frame_var = tk.DoubleVar(value=0.0)
        self.fps_var = tk.DoubleVar(value=10.0)
        self.status_var = tk.StringVar(
            value="Файл не выбран. Нажмите «Открыть ZIP» или «Открыть TIFF»."
        )
        self.pos_var = tk.StringVar(value="Кадр 0 / 0")

        self._setup_style()
        self._build_ui()
        self._bind_events()

        if path is not None and frames:
            self._set_document(Path(path), frames, meta or {}, start_frame=start_frame)
        else:
            self._update_nav_controls()

        self.after(80, self._first_render)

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
        style.configure("Horizontal.TScale", background=bg, troughcolor="#3a3a3a")
        style.configure("TSeparator", background="#3a3a3a")
        style.configure("TCombobox", padding=(4, 2))

    def _build_ui(self) -> None:
        top = ttk.Frame(self, padding=(8, 6))
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(
            top, text="Открыть ZIP", command=self.open_zip_dialog
        ).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(
            top, text="Открыть TIFF", command=self.open_tiff_dialog
        ).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=4)

        self.prev_btn = ttk.Button(top, text="◀", width=4, command=self.prev_frame)
        self.prev_btn.pack(side=tk.LEFT, padx=(0, 4))
        self.play_btn = ttk.Button(
            top, text="▶ Играть", width=11, command=self.toggle_play
        )
        self.play_btn.pack(side=tk.LEFT, padx=(0, 4))
        self.next_btn = ttk.Button(top, text="▶", width=4, command=self.next_frame)
        self.next_btn.pack(side=tk.LEFT, padx=(0, 8))

        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=4)
        ttk.Label(top, text="FPS:").pack(side=tk.LEFT, padx=(8, 4))
        fps_spin = ttk.Spinbox(
            top,
            from_=1,
            to=30,
            increment=1,
            width=5,
            textvariable=self.fps_var,
            command=self._on_fps_changed,
        )
        fps_spin.pack(side=tk.LEFT, padx=(0, 8))
        fps_spin.bind("<Return>", lambda _event: self._on_fps_changed())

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
        ttk.Label(nav, textvariable=self.pos_var, width=16).pack(side=tk.LEFT)

        ttk.Label(nav, text="TIFF в ZIP:").pack(side=tk.LEFT, padx=(8, 2))
        self.member_combo = ttk.Combobox(nav, state="disabled", width=20)
        self.member_combo.pack(side=tk.LEFT, padx=(0, 8))
        self.member_combo.bind("<<ComboboxSelected>>", self._on_member_selected)

        self.frame_scale = ttk.Scale(
            nav,
            from_=0,
            to=1,
            variable=self.frame_var,
            command=self._on_frame_scale,
        )
        self.frame_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))
        self.frame_scale.state(["disabled"])

        contrast = ttk.Frame(bottom)
        contrast.pack(fill=tk.X, pady=(6, 0))

        ttk.Label(contrast, text="Контраст (перцентили):").pack(side=tk.LEFT)
        ttk.Label(contrast, text="низ").pack(side=tk.LEFT, padx=(10, 2))
        ttk.Scale(
            contrast,
            from_=0.0,
            to=50.0,
            variable=self.low_pct,
            command=self._on_contrast_changed,
            length=140,
        ).pack(side=tk.LEFT)
        self.low_lbl = ttk.Label(
            contrast, text=f"{float(self.low_pct.get()):.1f}%", width=7
        )
        self.low_lbl.pack(side=tk.LEFT, padx=(4, 10))

        ttk.Label(contrast, text="верх").pack(side=tk.LEFT)
        ttk.Scale(
            contrast,
            from_=50.0,
            to=100.0,
            variable=self.high_pct,
            command=self._on_contrast_changed,
            length=140,
        ).pack(side=tk.LEFT)
        self.high_lbl = ttk.Label(
            contrast, text=f"{float(self.high_pct.get()):.1f}%", width=7
        )
        self.high_lbl.pack(side=tk.LEFT, padx=(4, 10))

        ttk.Label(contrast, text="колесо — масштаб, перетаскивание — сдвиг").pack(
            side=tk.RIGHT
        )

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
        self.bind("<Control-t>", lambda _event: self.open_tiff_dialog())
        self.bind("<Control-T>", lambda _event: self.open_tiff_dialog())

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ----- открытие файлов -------------------------------------------------

    def _dialog_initial_dir(self) -> Path:
        candidates: list[Path] = []
        if self.meta.get("zip_path"):
            candidates.append(Path(self.meta["zip_path"]).parent)
        elif self.meta.get("path"):
            candidates.append(Path(self.meta["path"]).parent)
        candidates.append(Path.cwd() / "data")
        candidates.append(Path.home() / "img" / "hakatonFilament" / "data")
        candidates.append(Path.cwd())
        for candidate in candidates:
            if candidate.is_dir():
                return candidate
        return Path.cwd()

    def _display_name(self) -> str:
        if not self.meta:
            return "TiffRider"
        return str(
            self.meta.get("display_name")
            or Path(self.meta.get("path", "")).name
            or "TIFF"
        )

    def load_zip(self, zip_path: str | Path, member: str | None = None) -> None:
        zip_path = Path(zip_path).expanduser()
        if member is None:
            members = list_zip_tiffs(zip_path)
            if not members:
                raise RuntimeError("В ZIP-архиве не найдены TIFF-файлы (.tif/.tiff).")
            member = _choose_preferred_tiff(zip_path, members)
        frames, meta = load_tiff_from_zip(zip_path, member)
        self._set_document(zip_path, frames, meta, start_frame=0)

    def open_zip_dialog(self) -> None:
        if self._playing:
            self.pause()
        fname = filedialog.askopenfilename(
            title="Выбрать ZIP-архив",
            initialdir=str(self._dialog_initial_dir()),
            filetypes=[("ZIP-архивы", "*.zip *.ZIP"), ("Все файлы", "*.*")],
        )
        if not fname:
            return
        try:
            self.load_zip(fname)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Ошибка открытия ZIP", str(exc))

    def open_tiff_dialog(self) -> None:
        if self._playing:
            self.pause()
        fname = filedialog.askopenfilename(
            title="Выбрать TIFF-файл",
            initialdir=str(self._dialog_initial_dir()),
            filetypes=[
                ("TIFF-файлы", "*.tif *.tiff *.TIF *.TIFF"),
                ("Все файлы", "*.*"),
            ],
        )
        if not fname:
            return
        try:
            frames, meta = load_tiff(fname)
            self._set_document(Path(fname), frames, meta, start_frame=0)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Ошибка открытия TIFF", str(exc))

    def _on_member_selected(self, _event: tk.Event | None = None) -> None:
        if self.zip_path is None:
            return
        member = self.member_combo.get()
        if not member or member not in self._zip_members:
            return
        if self._playing:
            self.pause()
        try:
            frames, meta = load_tiff_from_zip(self.zip_path, member)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Ошибка чтения TIFF из ZIP", str(exc))
            self.member_combo.set(str(self.meta.get("zip_member", "")))
            return
        self._set_document(self.zip_path, frames, meta, start_frame=0)

    def _set_document(
        self,
        path: Path,
        frames: list[np.ndarray],
        meta: dict,
        start_frame: int = 0,
    ) -> None:
        self.frames = frames
        self.meta = meta
        self.n_frames = len(frames)
        self.index = max(0, min(int(start_frame), self.n_frames - 1))
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._photo = None
        self._last_window = None
        self._syncing_slider = True
        try:
            self.frame_var.set(float(self.index))
        finally:
            self._syncing_slider = False
        self._update_nav_controls()
        self._update_zip_ui()
        self._sync_slider()
        self.title(f"TiffRider — {self._display_name()}")
        self._schedule_render()
        self.canvas.focus_set()

    def _update_nav_controls(self) -> None:
        if self.n_frames > 1:
            self.frame_scale.configure(to=float(self.n_frames - 1))
            self.frame_scale.state(["!disabled"])
        else:
            self.frame_scale.configure(to=1.0)
            self.frame_scale.state(["disabled"])

    def _update_zip_ui(self) -> None:
        zip_path = self.meta.get("zip_path")
        if not zip_path:
            self.zip_path = None
            self._zip_members = []
            self.member_combo.configure(values=[], state="disabled")
            self.member_combo.set("")
            return

        self.zip_path = Path(str(zip_path))
        try:
            self._zip_members = list_zip_tiffs(self.zip_path)
        except Exception:  # noqa: BLE001
            self._zip_members = []

        if self._zip_members:
            self.member_combo.configure(values=self._zip_members, state="readonly")
            self.member_combo.set(str(self.meta.get("zip_member", "")))
        else:
            self.member_combo.configure(values=[], state="disabled")
            self.member_combo.set("")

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
        self._update_status()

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
            fps = 10.0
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

    # ----- контраст --------------------------------------------------------

    def _on_contrast_changed(self, _value: str | None = None) -> None:
        low = float(self.low_pct.get())
        high = float(self.high_pct.get())
        self.low_lbl.configure(text=f"{low:.1f}%")
        self.high_lbl.configure(text=f"{high:.1f}%")
        self._schedule_render()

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

    # ----- отрисовка -------------------------------------------------------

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
                text="Откройте ZIP-архив или TIFF-файл",
                fill="#9a9a9a",
                font=("Segoe UI", 14),
            )
            return

        low = float(self.low_pct.get())
        high = float(self.high_pct.get())
        if low > high:
            low, high = high, low

        pil_img, v_lo, v_hi = frame_to_pil(self.frames[self.index], low, high)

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

        self._last_window = (v_lo, v_hi, low, high)
        self._update_status()

    def _update_status(self) -> None:
        if not self.frames:
            self.pos_var.set("Кадр 0 / 0")
            self.status_var.set(
                "Файл не выбран. Нажмите «Открыть ZIP» или «Открыть TIFF»."
            )
            return

        shape_txt = "×".join(str(x) for x in self.meta.get("shape", ()))
        window_txt = ""
        if self._last_window is not None:
            v_lo, v_hi, low, high = self._last_window
            window_txt = (
                f"  •  окно [{v_lo:.2f}, {v_hi:.2f}]"
                f" (перцентили {low:.1f}–{high:.1f}%)"
            )
        self.pos_var.set(f"Кадр {self.index + 1} / {self.n_frames}")
        self.status_var.set(
            f"{self._display_name()}  •  {shape_txt}  •  {self.meta.get('dtype', '?')}"
            f"{window_txt}  •  масштаб {self.zoom * 100:.0f}%"
        )

    # ----- сохранение ------------------------------------------------------

    def save_png(self) -> None:
        if not self.frames:
            messagebox.showinfo(
                "Файл не выбран",
                "Сначала откройте ZIP-архив или TIFF-файл.",
            )
            return
        if self._playing:
            self.pause()

        low = float(self.low_pct.get())
        high = float(self.high_pct.get())
        member = self.meta.get("zip_member")
        if member:
            stem = Path(str(member)).stem
        else:
            stem = Path(str(self.meta.get("path", "frame"))).stem
        default_name = f"{stem}_frame{self.index + 1:03d}.png"

        out = filedialog.asksaveasfilename(
            title="Сохранить кадр как PNG",
            defaultextension=".png",
            initialfile=default_name,
            filetypes=[("PNG", "*.png"), ("Все файлы", "*.*")],
        )
        if not out:
            return
        try:
            pil_img, lo, hi = frame_to_pil(self.frames[self.index], low, high)
            pil_img.save(out)
            self.status_var.set(
                f"Сохранено: {out}  •  кадр {self.index + 1}, "
                f"окно [{lo:.2f}, {hi:.2f}]"
            )
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Ошибка сохранения", str(exc))

    def _on_close(self) -> None:
        self.pause()
        if self._render_job is not None:
            try:
                self.after_cancel(self._render_job)
            except tk.TclError:
                pass
            self._render_job = None
        self.destroy()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "TiffRider — чтение и просмотр TIFF-файлов и ZIP-архивов с ними "
            "(включая многостраничные 16-битные последовательности)."
        )
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=None,
        help=(
            "путь к TIFF-файлу или ZIP-архиву; если не указан, "
            "откроется пустое окно с кнопками выбора файла"
        ),
    )
    parser.add_argument(
        "--info",
        action="store_true",
        help="вывести сведения о файле и выйти (без открытия окна)",
    )
    parser.add_argument(
        "--frame",
        type=int,
        default=1,
        metavar="N",
        help="начальный номер кадра, начиная с 1 (по умолчанию 1)",
    )
    parser.add_argument(
        "--save-png",
        metavar="OUT.png",
        help="сохранить выбранный кадр в PNG с растяжением контраста и выйти",
    )
    parser.add_argument(
        "--lo",
        type=float,
        default=1.0,
        help="нижний перцентиль контраста, 0–50 (по умолчанию 1)",
    )
    parser.add_argument(
        "--hi",
        type=float,
        default=99.0,
        help="верхний перцентиль контраста, 50–100 (по умолчанию 99)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass

    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.path and (args.info or args.save_png):
        parser.error("для --info и --save-png нужно указать путь к TIFF- или ZIP-файлу")

    frames: list[np.ndarray] | None = None
    meta: dict = {}
    index = 0

    if args.path:
        try:
            frames, meta = load_tiff(args.path)
        except Exception as exc:  # noqa: BLE001
            print(f"Ошибка чтения TIFF/ZIP: {exc}", file=sys.stderr)
            return 1

        if args.info:
            describe_and_print(frames, meta)
            return 0

        index = max(0, min(args.frame - 1, len(frames) - 1))

        if args.save_png:
            try:
                low = max(0.0, min(50.0, float(args.lo)))
                high = max(50.0, min(100.0, float(args.hi)))
                pil_img, lo, hi = frame_to_pil(frames[index], low, high)
                pil_img.save(args.save_png)
            except Exception as exc:  # noqa: BLE001
                print(f"Ошибка сохранения PNG: {exc}", file=sys.stderr)
                return 1
            print(
                f"Сохранено: {args.save_png} "
                f"(кадр {index + 1}/{len(frames)}, окно [{lo:.2f}, {hi:.2f}])"
            )
            return 0

    try:
        app = TiffRiderApp(
            args.path,
            frames,
            meta if frames is not None else None,
            start_frame=index,
            init_low=args.lo,
            init_high=args.hi,
        )
    except tk.TclError as exc:
        print(
            "Не удалось открыть окно просмотра: "
            f"{exc}\nИспользуйте --info или --save-png OUT.png.",
            file=sys.stderr,
        )
        return 1
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
