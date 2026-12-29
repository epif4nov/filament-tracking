"""Локальная проверка трекинга по серединам нитей. Допуск задаём в пикселях.

score оценивает одну запись. В разных записях один номер может означать
разные нити, поэтому между записями складываем только счётчики (aggregate).
"""

from math import hypot, isfinite, nan

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def midpoint(line):
    """Точка (x, y) на половине длины ломаной, даже при неравном шаге."""
    p = np.asarray(line, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or not len(p) or not np.isfinite(p).all():
        raise ValueError("Нужна непустая линия (N, 2) с конечными координатами")
    if len(p) == 1:
        return p[0]
    d = p[1:] - p[:-1]
    length = np.hypot(d[:, 0], d[:, 1]).cumsum()
    half = length[-1] / 2
    if half == 0:
        return p[0]
    i = length.searchsorted(half)
    start = length[i - 1] if i else 0
    return p[i] + d[i] * ((half - start) / (length[i] - start))


def _centers(frame):
    # Одинаковый порядок при равных расстояниях независимо от порядка строк CSV.
    return {i: midpoint(frame[i]) for i in sorted(frame)}


def _match(truth, found, radius, hits, gt_index, pred_index):
    """Сопоставить середины на одном кадре и обновить совпадения траекторий."""
    if not truth or not found:
        return {}
    gt_ids, pred_ids = list(truth), list(found)
    dist = cdist(list(truth.values()), list(found.values()))
    allowed = dist <= radius

    # Для IDF1 выбор пары номеров делается один раз на всю запись.
    # До этого учитываем все пары, попавшие в радиус, даже на пересечениях.
    for i, j in zip(*allowed.nonzero()):
        hits[gt_index[gt_ids[i]], pred_index[pred_ids[j]]] += 1

    # Любая запрещённая пара дороже суммы всех допустимых расстояний.
    # Сначала максимизируем количество совпадений, потом минимизируем расстояние.
    penalty = (min(dist.shape) + 1) * max(radius, 1)
    rows, cols = linear_sum_assignment(np.where(allowed, dist, penalty))
    return {gt_ids[i]: pred_ids[j] for i, j in zip(rows, cols) if allowed[i, j]}


def _index(frames):
    ids = sorted({i for frame in frames for i in frame})
    return {i: k for k, i in enumerate(ids)}


def score(gt, pred, radius=5.0):
    """Обе записи — списки кадров, каждый кадр — словарь {номер: линия (N, 2)}.

    Связь есть, когда номер встречается на двух соседних кадрах. Смена
    номера засчитывается только при двух последовательных сопоставлениях.
    IDF1 по Ristani et al. (https://arxiv.org/abs/1609.01775) с допуском
    по расстоянию между серединами вместо перекрытия прямоугольников.
    """
    if len(gt) != len(pred):
        raise ValueError("Число кадров должно совпадать, для пустого кадра передайте {}")
    if not isfinite(radius) or radius < 0:
        raise ValueError("Радиус должен быть конечным и неотрицательным")
    gt_index, pred_index = _index(gt), _index(pred)
    hits = np.zeros((len(gt_index), len(pred_index)), dtype=int)
    gt_count = pred_count = gt_links = pred_links = 0
    det_tp = link_tp = switches = 0
    step_error_sum = 0.0
    old_gt, old_pred, old_pairs = {}, {}, {}
    for actual, predicted in zip(gt, pred):
        truth, found = _centers(actual), _centers(predicted)
        pairs = _match(truth, found, radius, hits, gt_index, pred_index)
        gt_count += len(truth)
        pred_count += len(found)
        det_tp += len(pairs)

        # Считаем и те предсказанные связи, где один или оба объекта ложные.
        gt_links += len(truth.keys() & old_gt.keys())
        pred_links += len(found.keys() & old_pred.keys())
        for g, p in pairs.items():
            if g not in old_pairs:
                continue
            if old_pairs[g] != p:
                switches += 1
                continue
            link_tp += 1
            true_step = truth[g] - old_gt[g]
            pred_step = found[p] - old_pred[p]
            step_error_sum += hypot(*(pred_step - true_step))
        old_gt, old_pred, old_pairs = truth, found, pairs

    # Число совпадений при глобальном назначении один к одному.
    rows, cols = linear_sum_assignment(hits, maximize=True)
    id_tp = int(hits[rows, cols].sum())
    return _rates({
        "det_tp": det_tp, "det_fp": pred_count - det_tp, "det_fn": gt_count - det_tp,
        "link_tp": link_tp, "link_fp": pred_links - link_tp, "link_fn": gt_links - link_tp,
        "id_tp": id_tp, "id_fp": pred_count - id_tp, "id_fn": gt_count - id_tp,
        "switches": switches, "step_error_sum": step_error_sum,
    })


def _rates(counts):
    # Доли при нулевом знаменателе задаём равными 0. Ошибка без верных
    # связей не определена, ноль в этой колонке означал бы идеальный прогноз.
    for prefix in ("det", "link", "id"):
        tp, fp, fn = (counts[f"{prefix}_{name}"] for name in ("tp", "fp", "fn"))
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if prefix == "id":
            counts["idf1"] = f1
        else:
            counts[f"{prefix}_precision"] = tp / max(tp + fp, 1)
            counts[f"{prefix}_recall"] = tp / max(tp + fn, 1)
            counts[f"{prefix}_f1"] = f1
    n = counts["link_tp"]
    counts["step_mae"] = counts["step_error_sum"] / n if n else nan
    return counts


def aggregate(rows):
    """Микроусреднение по записям. Сначала суммируем события, затем считаем доли."""
    keys = ("det_tp", "det_fp", "det_fn", "link_tp", "link_fp", "link_fn",
            "id_tp", "id_fp", "id_fn", "switches", "step_error_sum")
    totals = dict.fromkeys(keys, 0)
    for row in rows:
        for key in keys:
            totals[key] += row[key]
    return _rates(totals)
