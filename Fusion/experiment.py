"""Воспроизводимое сравнение. Для обработки неизвестных изображений есть run.py."""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import csv
import hashlib
import io
import json
import time
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from filament_io import read_stack
from metrics import aggregate, score
from pipeline import extract
from tracker import Frame, pairs, track, describe

BASE = Path(__file__).resolve().parent
SPLIT = json.loads((BASE / "split.json").read_text())
assert sorted(sum(SPLIT.values(), [])) == list(range(1, 73))
RESULTS = BASE / "results"


def truth(path, size):
    """Только модуль эксперимента читает эталонные середины."""
    frames = [{} for _ in range(size)]
    with ZipFile(path) as z:
        with z.open(f"{path.stem}/keypoints.csv") as f:
            for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8")):
                t, tid = int(row["frame"]), int(row["track_id"])
                if tid in frames[t]:
                    raise ValueError(f"{path}: дублирующийся ID {tid} на кадре {t}")
                frames[t][tid] = np.array([[float(row["mid_x"]), float(row["mid_y"])]])
    return frames


def load_data(number, method, data, use_cache=True, detector_model=None):
    path = data / f"S{number:04}.zip"
    # Кэш вычисленных линий привязан к входным данным и коду детектора.
    src = "ridge.py" if method == "hessian" else "detector.py"
    stamp = hashlib.sha256()
    for file in [src, "pipeline.py", "tracker.py", "filament_io.py"]:
        stamp.update((BASE / file).read_bytes())
    stamp.update(path.read_bytes())
    cache = BASE / ".cache" / method / f"{path.stem}_{stamp.hexdigest()[:16]}.npz"
    if use_cache and cache.exists():
        with np.load(cache, allow_pickle=False) as archive:
            edges = archive["edges"]
            n = archive["counts"]
            paths = np.split(archive["lines"], edges[:-1]) if len(edges) else []
            fs = np.split(archive["features"], np.cumsum(n)[:-1])
            desc = [Frame(f[:, :26].reshape(-1, 13, 2), f[:, 26], f[:, 27]) for f in fs]
            lines = []
            offset = 0
            for count in n:
                lines.append(paths[offset:offset+count])
                offset += count
    else:
        stack = read_stack(path)
        lines, desc = extract(stack, method, detector_model)
        if use_cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            flat = [p for frame in lines for p in frame]
            features = [np.column_stack((d.xy.reshape(len(d.xy), 26), d.length, d.signal))
                        for d in desc]
            np.savez(cache, counts=list(map(len, lines)), edges=np.cumsum(list(map(len, flat))),
                     lines=np.concatenate(flat) if flat else np.empty((0, 2)),
                     features=np.concatenate(features))
    return lines, desc, truth(path, len(lines))


def labels(ground, frame, radius=5):
    """Обучающая метка по ближайшей эталонной середине с назначением 1 к 1."""
    ids = np.full(len(frame.mid), -1)
    if len(ground) and len(ids):
        d = cdist(np.vstack(list(ground.values())), frame.mid)
        i, j = linear_sum_assignment(np.where(d <= radius, d, (min(d.shape)+1)*radius))
        ok = d[i, j] <= radius
        ids[j[ok]] = np.array(list(ground))[i[ok]]
    return ids


def train(method, data, numbers, prepared=None):
    from sklearn.ensemble import HistGradientBoostingClassifier
    features, targets = [], []
    for number in numbers:
        if prepared is None:
            _, frames, gt = load_data(number, method, data)
        else:
            frames, gt = prepared[number]
        ids = [labels(g, f) for g, f in zip(gt, frames)]
        for gap in (1, 2, 3):
            for t in range(len(frames) - gap):
                a, b = frames[t], frames[t+gap]
                i, j, x = pairs(a, b, gap)
                if len(i):
                    y = (ids[t][i] >= 0) & (ids[t][i] == ids[t+gap][j])
                    features.append(x.astype(np.float32))
                    targets.append(y)
    x, y = np.concatenate(features), np.concatenate(targets)
    print(f"Обучение на {len(numbers)} записях, пар {len(y)}, из них верных {y.sum()}", flush=True)
    model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, learning_rate=.09,
                                           l2_regularization=1, early_stopping=False, random_state=42)
    model.fit(x, y)
    return model


def save_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(numbers, data, method, variants, model=None, use_cache=True, radii=(5,),
             detector_model=None):
    rows = []
    for number in numbers:
        lines, desc, gt = load_data(number, method, data, use_cache, detector_model)
        for tag, settings in variants.items():
            tracks = track(lines, desc, model=model, **settings)
            for radius in radii:
                rows.append(dict(sequence=f"S{number:04}", detector=method, variant=tag,
                                 radius=radius, **score(gt, tracks, radius)))
    return rows


def summary(rows):
    groups = {}
    for r in rows:
        key = (r["detector"], r["variant"], r["radius"])
        groups.setdefault(key, []).append(r)
    results = []
    for (method, name, radius), subset in groups.items():
        scores = aggregate(subset)
        results.append(dict(detector=method, variant=name, radius=radius, n=len(subset), **scores))
        print(f"{method:9} {name:16} r={radius}   det={scores['det_f1']:.4f}  "
              f"links={scores['link_f1']:.4f}  IDF1={scores['idf1']:.4f}  "
              f"switches={scores['switches']}  step={scores['step_mae']:.3f}", flush=True)
    return results


METHODS = ("skeleton", "ridge", "hessian", "fusion")
VARIANTS = {
    "nearest": {"mode": "nearest"},
    "position": {"mode": "position"},
    "geometry": {"mode": "shape"},
    "boost": {"mode": "learned", "threshold": 0.35},
    "bridges": {"mode": "learned", "threshold": 0.35, "max_gap": 2},
    "stable": {"mode": "learned", "threshold": 0.35, "max_gap": 2, "min_frames": 2},
    "relaxed": {"mode": "learned", "threshold": 0.18, "max_gap": 2, "min_frames": 2},
    "strict": {"mode": "learned", "threshold": 0.50, "max_gap": 2, "min_frames": 2},
    "recovery": {"mode": "learned", "threshold": 0.35, "max_gap": 2,
                 "min_frames": 2, "gap_threshold": 0.12},
    "more_lines": {"mode": "learned", "threshold": 0.35, "max_gap": 2,
                   "min_frames": 2, "gap_threshold": 0.12},
}


def train_fusion(data):
    """Первая модель не должна знать ответы на примерах, которые увидит вторая."""
    import fusion
    import cv2
    cv2.setNumThreads(1)
    numbers = SPLIT["train"]
    cache = {}
    for n in numbers:
        images = read_stack(data / f"S{n:04}.zip")
        # Два независимых способа выделить кандидатов из исходных изображений.
        cache[n] = fusion.prepare(images)
    prepared = {}
    for fold in range(3):
        held = numbers[fold::3]
        learn = [n for n in numbers if n not in held]
        print(f"Часть {fold+1}/3. Отложены записи {held}", flush=True)
        model = fusion.train(data, learn, cache)
        for n in held:
            path = data / f"S{n:04}.zip"
            images = read_stack(path)
            lines = fusion.predict(cache[n], model)
            features = [describe(im, paths) for im, paths in zip(images, lines)]
            prepared[n] = features, truth(path, len(images))
    return fusion.train(data, numbers, cache), prepared


def validate_fusion(model, detector_model, data, tags):
    """Вариант more_lines сохраняет больше сомнительных кандидатов до сопоставления."""
    import fusion
    import cv2
    cv2.setNumThreads(1)
    rows = []
    for number in SPLIT["val"]:
        path = data / f"S{number:04}.zip"
        stack = read_stack(path)
        prepared = fusion.prepare(stack)
        gt = truth(path, len(stack))
        for limit in (0.4, 0.22):
            lines = fusion.predict(prepared, detector_model, threshold=limit)
            desc = [describe(im, paths) for im, paths in zip(stack, lines)]
            for tag in tags:
                if (tag == "more_lines") != (limit == 0.22):
                    continue
                pred = track(lines, desc, model=model, **VARIANTS[tag])
                rows.append(dict(sequence=path.stem, detector="fusion", variant=tag,
                                 radius=5, **score(gt, pred)))
    return rows


def validate(method, data):
    print("Проверяем", method, flush=True)
    start = time.perf_counter()
    detector_model = prepared = model = None
    if method == "fusion":
        detector_model, prepared = train_fusion(data)
    if method != "skeleton":
        model = train(method, data, SPLIT["train"], prepared)
    if method == "fusion":
        rows = validate_fusion(model, detector_model, data, VARIANTS)
    else:
        candidates = {name: params for name, params in VARIANTS.items()
                      if name not in ("recovery", "more_lines") and
                      (model is not None or name == "geometry")}
        rows = evaluate(SPLIT["val"], data, method, candidates, model)
    summary(rows)
    save_rows(RESULTS / f"val_{method}.csv", rows)
    workspace = BASE / ".cache"
    workspace.mkdir(exist_ok=True)
    for name, obj in (("filter", detector_model), ("link", model)):
        if obj is not None:
            joblib.dump(obj, workspace / f"{method}_{name}.joblib", compress=3)
    print(f"{method} — {time.perf_counter()-start:.1f} с", flush=True)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [{k: (v if k in ("detector", "sequence", "variant") else
                     int(v) if v.isdigit() else float(v)) for k, v in row.items()}
                for row in csv.DictReader(stream)]


def select():
    """Выбираем по валидации. Разницу до 0,3 п.п. по F1 разрешаем по IDF1."""
    rows = []
    for method in METHODS:
        rows.extend(read_rows(RESULTS / f"val_{method}.csv"))
    candidates = summary(rows)
    save_rows(RESULTS / "validation.csv", candidates)
    best = max(item["link_f1"] for item in candidates)
    chosen = max((item for item in candidates if item["link_f1"] >= best-0.003),
                 key=lambda item: (item["idf1"], item["link_f1"]))
    method, tag = chosen["detector"], chosen["variant"]
    settings = VARIANTS[tag]
    cfg = dict(detector=method, variant=tag, candidate_limit=0.22 if tag=="more_lines" else 0.4,
               tracking=settings, weights={})
    for key in ["filter", "link"]:
        if key == "filter" and method != "fusion":
            continue
        if key == "link" and settings["mode"] != "learned":
            continue
        src = BASE / ".cache" / f"{method}_{key}.joblib"
        raw = src.read_bytes()
        dest = BASE / "weights" / f"{key}.joblib"
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(raw)
        cfg["weights"][key] = dict(file=f"weights/{dest.name}", sha256=hashlib.sha256(raw).hexdigest())
    (BASE / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print("Зафиксирована конфигурация", method, tag, flush=True)


def test(data):
    """Финальная проверка использует готовые веса и не меняет параметры."""
    from run import load_solution
    from pipeline import predict
    cfg, models = load_solution()
    rows = []
    for n in SPLIT["test"]:
        name = f"S{n:04}"
        path = data / f"{name}.zip"
        stack = read_stack(path)
        tic = time.perf_counter()
        predictions = predict(stack, cfg, models)
        elapsed = time.perf_counter()-tic
        gt = truth(path, len(stack))
        for radius in (3, 5, 8):
            rows.append(dict(sequence=name, detector=cfg["detector"], variant=cfg["variant"],
                             radius=radius, seconds=round(elapsed, 4), **score(gt, predictions, radius)))
        print(name, f"{elapsed:.2f} с", flush=True)
    save_rows(RESULTS / "test_by_sequence.csv", rows)
    save_rows(RESULTS / "test_summary.csv", summary(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Сравнить методы на одних и тех же записях")
    parser.add_argument("stage", choices=("validate", "select", "test", "all"))
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--data", type=Path, default=BASE / "synthetic")
    args = parser.parse_args()
    if args.stage in ("validate", "all"):
        for method in ([args.method] if args.method and args.stage == "validate" else METHODS):
            validate(method, args.data)
    if args.stage in ("select", "all"):
        select()
    if args.stage in ("test", "all"):
        test(args.data)
