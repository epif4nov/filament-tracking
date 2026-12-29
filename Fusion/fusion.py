"""Совместный выбор линий из двух детекторов по изображениям полного стека."""
import csv
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import HistGradientBoostingClassifier

import detector
import ridge
from filament_io import read_stack
from tracker import describe, norm


def _appearance(image, frame):
    """Форма линии и спад яркости за её концами. Обрезки часто ещё светятся."""
    xy = frame.xy
    length = frame.length
    chord = norm(xy[:, -1] - xy[:, 0])
    step = np.diff(xy, axis=1)
    direction = step / np.maximum(norm(step)[..., None], 1e-6)
    bend = norm(np.diff(direction, axis=1))
    ends = xy[:, [0, -1]]
    outward = ends - xy[:, [2, -3]]
    outward /= np.maximum(norm(outward)[..., None], 1e-6)

    a = image.astype(np.float32)
    light = cv2.GaussianBlur(a, (0, 0), 1.3) - cv2.boxFilter(a, -1, (21, 21))
    probes = np.concatenate((xy, ends + 3 * outward, ends + 6 * outward), axis=1)
    brightness = cv2.remap(light, probes.astype(np.float32), None,
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    inside = brightness[:, 1:12]
    base = np.maximum(1, np.median(inside, axis=1))
    relative = brightness / base[:, None]
    near_edge = np.minimum(xy, np.array(image.shape[::-1]) - 1 - xy).min((1, 2))
    return np.column_stack((
        length, chord, chord / length, bend.max(1), bend.mean(1), near_edge.clip(0, 8),
        base / max(1, np.median(base)), inside.min(1) / base, inside.max(1) / base,
        relative[:, [0, 12]].min(1), relative[:, [0, 12]].max(1),
        relative[:, 13:15].min(1), relative[:, 13:15].max(1),
        relative[:, 15:17].min(1), relative[:, 15:17].max(1),
    ))


def _support(frame, other, source=None):
    """Оценка сходства с другим детектором или с контурами в соседнем кадре."""
    n = len(frame.xy)
    result = np.full((n, 8), 50., dtype=np.float32)
    if other is None or len(other.xy) == 0:
        return result, []
    distance = cdist(frame.mid, other.mid)
    allowed = distance < 45
    if source is not None:
        allowed &= source[:, None] != source[None, :]
    i, j = np.nonzero(allowed)
    if not len(i):
        return result, []
    d = distance[i, j]
    change = np.abs(frame.length[i] - other.length[j])
    ratio = np.abs(np.log(frame.signal[i] / other.signal[j]))
    # Доли точек одной линии, лежащих около другой. Сравниваем в обе стороны.
    delta = frame.xy[i, :, None, :] - other.xy[j, None, :, :]
    matrix = np.sqrt(np.sum(delta * delta, axis=-1))
    left, right = matrix.min(2), matrix.min(1)
    cover_a, cover_b = (left < 3).mean(1), (right < 3).mean(1)
    error = (left.mean(1) + right.mean(1)) / 2
    cost = 0.3*d + 0.4*change + error + 3*ratio - 1.5*(cover_a + cover_b)
    feature = np.column_stack((d, change, error, cover_a, cover_b, ratio,
                               other.length[j] - frame.length[i], cost))
    # Для каждой нити оставляем самую похожую.
    best = np.full(distance.shape, np.inf)
    best[i, j] = cost
    selected = j == best.argmin(1)[i]
    result[i[selected]] = feature[selected]
    duplicates = []
    if source is not None:
        same = (d < 3) | (np.minimum(cover_a, cover_b) > 0.42) | (np.maximum(cover_a, cover_b) > 0.72)
        duplicates = list(zip(i[same].tolist(), j[same].tolist()))
    return result, duplicates


def prepare(stack, masks=None, ridges=None):
    """Строим признаки без разметки. При желании переиспользуем готовые детекции."""
    if masks is None:
        masks = detector.detect(stack, "ridge")
    if ridges is None:
        ridges = ridge.detect(stack)
    lines = [a + b for a, b in zip(masks, ridges, strict=True)]
    frames = [describe(im, line) for im, line in zip(stack, lines, strict=True)]
    prepared = []
    for t, frame in enumerate(frames):
        source = np.arange(len(frame.xy)) >= len(masks[t])
        if not len(source):
            prepared.append(([], None, [], frame.mid))
            continue
        shape = _appearance(stack[t], frame)
        agreement, duplicates = _support(frame, frame, source)
        # Входом служит вся запись. Соседние кадры помогают распознать обрывки.
        prev, _ = _support(frame, frames[t - 1] if t > 0 else None)
        nxt, _ = _support(frame, frames[t + 1] if t + 1 < len(frames) else None)
        features = np.column_stack((source, shape, agreement,
                                    np.minimum(prev, nxt), np.maximum(prev, nxt)))
        prepared.append((lines[t], features.astype(np.float32), duplicates, frame.mid))
    return prepared


def train(data, numbers, cache=None):
    """Учимся узнавать кандидатов, середины которых попали в допуск 5 пикселей."""
    xs, ys = [], []
    for number in numbers:
        name = f"S{number:04d}"
        path = Path(data) / f"{name}.zip"
        prepared = prepare(read_stack(path)) if cache is None else cache[number]
        gt = [[] for _ in prepared]
        with ZipFile(path) as archive:
            with TextIOWrapper(archive.open(f"{name}/keypoints.csv")) as f:
                for row in csv.DictReader(f):
                    gt[int(row["frame"])].append((float(row["mid_x"]), float(row["mid_y"])))
        for (_, features, _, mid), truth in zip(prepared, gt):
            if features is not None:
                xs.append(features)
                ys.append((cdist(mid, np.asarray(truth).reshape(-1, 2)) <= 5).any(1))
    model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15,
                                            l2_regularization=1, random_state=42,
                                            early_stopping=False)
    return model.fit(np.vstack(xs), np.concatenate(ys))


def predict(prepared, model, threshold=0.4):
    """Оставляем надёжные линии. Из двух дубликатов берём более вероятный."""
    x = [features for _, features, _, _ in prepared if features is not None]
    if not x:
        return [[] for _ in prepared]
    scores = model.predict_proba(np.vstack(x))[:, 1]
    result, offset = [], 0
    for lines, _, duplicates, _ in prepared:
        prob = scores[offset:offset+len(lines)]
        offset += len(lines)
        conflicts = [[] for _ in lines]
        for a, b in duplicates:
            conflicts[a].append(b)
        chosen, blocked = [], set()
        for i in np.argsort(-prob, kind="stable"):
            if prob[i] < threshold:
                break
            if i not in blocked:
                chosen.append(lines[i])
                blocked.update(conflicts[i])
        result.append(chosen)
    return result


def detect(stack, model):
    return predict(prepare(stack), model)
