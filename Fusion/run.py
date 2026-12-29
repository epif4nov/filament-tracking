"""Запуск на новых данных. Пример: python run.py real --out predictions --preview"""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np

from filament_io import inputs, read_stack, sequence_name, write_tracks
from pipeline import predict


BASE = Path(__file__).resolve().parent


def load_solution():
    cfg = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
    models = {}
    for key, info in cfg["weights"].items():
        file = BASE / info["file"]
        if hashlib.sha256(file.read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError(f"Контрольная сумма {file.name} не совпала. Проверьте копию весов.")
        models[key] = joblib.load(file)
    return cfg, models


def main():
    parser = argparse.ArgumentParser(description="Трекинг филаментов по серым стекам TIFF")
    parser.add_argument("input", type=Path, help="Один TIFF, ZIP или каталог записей")
    parser.add_argument("--out", type=Path, default=Path("predictions"))
    parser.add_argument("--preview", action="store_true", help="Сохранить PNG с наложением треков")
    parser.add_argument("--frames", action="store_true",
                        help="Считать каталог TIFF отдельными кадрами одной записи по порядку имён")
    args = parser.parse_args()
    cfg, models = load_solution()
    if args.frames:
        if not args.input.is_dir():
            parser.error("--frames ожидает папку с отдельными кадрами TIFF")
        files = [p for p in inputs(args.input) if p.suffix.lower() in (".tif", ".tiff")]
        import re
        files.sort(key=lambda f: [int(s) if s.isdigit() else s.lower()
                                  for s in re.split(r"(\d+)", f.name)])
        if not files:
            parser.error("В папке нет кадров TIFF")
        batches = [(args.input.resolve().name, files)]
    else:
        batches = [(sequence_name(p), [p]) for p in inputs(args.input)]
    names = [name.casefold() for name, _ in batches]
    if len(set(names)) != len(names):
        parser.error("У записей совпадают имена. Обработайте их по отдельности в разные папки.")
    for name, files in batches:
        start = time.perf_counter()
        target = args.out / name
        if any(f.resolve().parent == target.resolve() for f in files):
            parser.error("Для результатов нужна папка, отдельная от входных данных.")
        stack = read_stack(files[0]) if len(files) == 1 else np.concatenate([read_stack(f) for f in files])
        frames = predict(stack, cfg, models)
        write_tracks(target, frames)
        if args.preview:
            from plots import preview
            preview(stack, frames, name, target / "preview.png")
        count = len(set().union(*(set(f) for f in frames)))
        print(f"{name} | кадров {len(stack)} | треков {count} | {time.perf_counter()-start:.2f} с | {target}",
              flush=True)


if __name__ == "__main__":
    main()
