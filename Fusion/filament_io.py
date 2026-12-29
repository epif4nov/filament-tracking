"""Вход алгоритма — только изображения. Выход — линии, опорные точки, шаги."""
import csv
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import tifffile


def inputs(path):
    """Один стек, ZIP или каталог записей. В каталоге предпочтителен stack.tif."""
    path = Path(path)
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(path)
    if (path / "stack.tif").is_file():
        return [path / "stack.tif"]
    paths = sorted(p for p in path.iterdir() if p.is_file()
                   and p.suffix.lower() in {".zip", ".tif", ".tiff"}
                   and p.stem.lower() not in {"mask", "centerline"})
    paths += sorted(path.glob("*/stack.tif"))
    if not paths:
        raise ValueError(f"В {path} нет TIFF или ZIP со stack.tif")
    return paths


def sequence_name(path):
    return path.parent.name if path.stem.lower() == "stack" else path.stem


def read_stack(path):
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as z:
            files = [p for p in z.namelist() if p.lower().endswith((".tif", ".tiff"))]
            stacks = [p for p in files if Path(p).stem.lower() == "stack"]
            if len(stacks or files) != 1:
                raise ValueError(f"Нужен один стек TIFF в архиве {path}")
            stack = tifffile.imread(BytesIO(z.read((stacks or files)[0])))
    else:
        stack = tifffile.imread(path)
    if stack.ndim == 2:
        stack = stack[None]
    if stack.ndim != 3 or stack.shape[-1] in (3, 4) or not stack.size:
        raise ValueError(f"Ожидается серый TIFF с осями кадр, y, x. Получено {stack.shape}")
    if not np.isfinite(stack).all():
        raise ValueError("Недопустимая яркость пикселей")
    return stack


def keypoints(line):
    """Возвращает концы и точку на половине длины, в порядке (x, y)."""
    delta = np.diff(line, axis=0)
    length = np.hypot(*delta.T).cumsum()
    if not len(length) or length[-1] == 0:
        return line[0], line[0], line[-1]
    half = length[-1] / 2
    i = length.searchsorted(half)
    left = length[i - 1] if i else 0
    mid = line[i] + delta[i] * ((half - left) / (length[i] - left))
    return line[0], mid, line[-1]


def write_tracks(folder, frames):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "tracks.csv").open("w", newline="") as paths, \
         (folder / "keypoints.csv").open("w", newline="") as keys, \
         (folder / "motion.csv").open("w", newline="") as moves:
        lines, points, steps = map(csv.writer, (paths, keys, moves))
        lines.writerow("track_id frame point_index y x width".split())
        points.writerow("track_id frame end1_y end1_x mid_y mid_x end2_y end2_x".split())
        steps.writerow("track_id frame x y dx dy step_px".split())
        previous = {}
        for t, frame in enumerate(frames):
            current = {}
            for tid, line in sorted(frame.items()):
                # 3.0 — условная ширина в формате FANT. Толщину по изображению не измеряем.
                lines.writerows((tid, t, i, f"{y:.4f}", f"{x:.4f}", 3.0)
                                for i, (x, y) in enumerate(line))
                abc = keypoints(line)
                points.writerow([tid, t] + [f"{v:.4f}" for p in abc for v in p[::-1]])
                mid = current[tid] = abc[1]
                row = [tid, t, *np.round(mid, 4)]
                if tid in previous:
                    dx, dy = mid - previous[tid]
                    steps.writerow(row + list(np.round([dx, dy, np.hypot(dx, dy)], 4)))
                else:
                    steps.writerow(row + ["", "", ""])
            previous = current
