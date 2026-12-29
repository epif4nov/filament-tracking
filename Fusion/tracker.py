"""Сопоставление линий в соседних кадрах и восстановление коротких пропусков."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


@dataclass
class Frame:
    # xy[i] содержит 13 точек i-й нити, от одного конца до другого.
    xy: np.ndarray
    length: np.ndarray
    signal: np.ndarray

    @property
    def mid(self):
        return self.xy[:, 6]


def describe(image, paths):
    """Пересэмплируем все нити с равным шагом по длине и измеряем контраст."""
    xy = np.empty((len(paths), 13, 2))
    length = np.empty(len(paths))
    for k, line in enumerate(paths):
        arc = np.r_[0, np.hypot(*np.diff(line, axis=0).T).cumsum()]
        length[k] = arc[-1]
        steps = np.linspace(0, arc[-1], 13)
        for j in (0, 1):
            xy[k, :, j] = np.interp(steps, arc, line[:, j])
    # Локальная яркость относительно окрестности, без зависимости от смещения камеры.
    gray = image.astype(np.float32)
    response = cv2.GaussianBlur(gray, (0, 0), 1.0) - cv2.GaussianBlur(gray, (0, 0), 6.0)
    x, y = np.rint(xy).astype(int).transpose(2, 0, 1)
    values = response[y.clip(0, gray.shape[0]-1), x.clip(0, gray.shape[1]-1)]
    return Frame(xy, length, np.maximum(1, np.median(values, axis=1)))


def norm(vector):
    return np.hypot(vector[..., 0], vector[..., 1])


def unit(vector):
    return vector / np.maximum(norm(vector)[:, None], 1e-6)


def pairs(a, b, gap=1, radius=42):
    """Признаки одной возможной связи. Номер объекта и номер записи сюда не входят."""
    dist = cdist(a.mid, b.mid)
    i, j = np.nonzero(dist <= radius)
    if not len(i):
        return i, j, np.empty((0, 0))
    x, y = a.xy[i], b.xy[j]
    la, lb = a.length[i], b.length[j]
    d = dist[i, j]
    change = np.abs(la - lb)

    # У нити нет метки «голова». Сравниваем оба направления обхода.
    direct = norm(x - y)
    reverse = norm(x - y[:, ::-1])
    same = direct.mean(1) < reverse.mean(1)
    aligned = np.where(same[:, None], direct, reverse)
    u = unit(x[:, 9] - x[:, 3])
    v = unit(y[:, 9] - y[:, 3])
    angle = np.abs((u * v).sum(1)).clip(0, 1)
    shift = b.mid[j] - a.mid[i]
    # Поперечный сдвиг мал, когда нить скользит вдоль собственной оси.
    side = np.abs(shift[:, 0] * u[:, 1] - shift[:, 1] * u[:, 0])
    back = np.abs(shift[:, 0] * v[:, 1] - shift[:, 1] * v[:, 0])

    # Расстояние от каждой точки до ближайшей точки второй линии и наоборот.
    # Частичное совпадение контура возможно даже при быстром скольжении.
    dx = x[:, :, None, 0] - y[:, None, :, 0]
    dy = x[:, :, None, 1] - y[:, None, :, 1]
    matrix = np.sqrt(dx*dx + dy*dy)
    close_a, close_b = matrix.min(2), matrix.min(1)
    close = np.concatenate((close_a, close_b), axis=1)
    overlap = (close < 3.0).mean(1)
    ends = matrix[:, ::12, ::12].min((1, 2))
    log_light = np.abs(np.log(a.signal[i] / b.signal[j]))
    features = np.column_stack((
        d, change, angle, side, back, close.mean(1), overlap, log_light,
        la, lb, change / (la + lb + 1e-5), aligned.mean(1), aligned.max(1),
        close.min(1), close.max(1), np.median(close, axis=1), ends,
        close_a[:, 6], close_b[:, 6], (close < 1.5).mean(1),
        norm(x[:, -1]-x[:, 0]), norm(y[:, -1]-y[:, 0]),
        d - dist.min(1)[i], d - dist.min(0)[j], np.full(len(i), gap)
    ))
    return i, j, features


def assign(i, j, penalty, n, m, limit):
    """Оптимальное взаимно-однозначное назначение. Можно оставить нить без пары."""
    # Лишние столбцы обозначают пропуск. Назначать плохую пару не обязательно.
    cost = np.full((n, m+n), float(limit))
    cost[:, :m] = limit + 1
    cost[i, j] = penalty
    row, col = linear_sum_assignment(cost)
    keep = (col < m) & (cost[row, col] < limit)
    return list(zip(row[keep].tolist(), col[keep].tolist()))


def link(a, b, mode, model, threshold, gap=1):
    if not len(a.xy) or not len(b.xy):
        return []
    if mode == "nearest":
        # Наивный вариант — ближние пары берём первыми, каждый объект только один раз.
        cost = cdist(a.mid, b.mid)
        rows, cols = np.nonzero(cost <= 25)
        used, taken, found = set(), set(), []
        for k in np.argsort(cost[rows, cols], kind="stable"):
            i, j = int(rows[k]), int(cols[k])
            if i not in used and j not in taken:
                found.append((i, j))
                used.add(i)
                taken.add(j)
        return found
    if mode == "position":
        cost = cdist(a.mid, b.mid)
        i, j = np.nonzero(cost <= 25)
        return assign(i, j, cost[i, j], len(a.xy), len(b.xy), 25)
    i, j, feat = pairs(a, b, gap)
    if len(i) == 0:
        return []
    if mode == "shape":
        d, length, angle, side, back, chamfer, overlap, light = feat[:, :8].T
        cost = (0.32*d + 0.32*length + 3*(1-angle) + 0.16*(side+back)
                + 0.52*chamfer - 3*overlap + 3*light)
        return assign(i, j, cost, len(a.xy), len(b.xy), 23)
    if mode != "learned" or model is None:
        raise ValueError(f"Неизвестный метод или не загружены веса для {mode}")
    # Оценка кандидата из обученной модели. Порог задаёт цену отказа.
    proba = model.predict_proba(feat)[:, 1]
    return assign(i, j, 1-proba, len(a.xy), len(b.xy), 1-threshold)


def subset(frame, indices):
    return Frame(frame.xy[indices], frame.length[indices], frame.signal[indices])


def track(paths, descriptions, mode="shape", model=None, threshold=0.4,
          max_gap=0, min_frames=1, gap_threshold=None):
    """Связываем соседей, затем концы уже построенных треков через короткие разрывы."""
    prev, nxt = {}, {}
    for gap in range(1, max_gap+2):
        for t in range(len(paths) - gap):
            left = [i for i in range(len(paths[t])) if (t, i) not in nxt]
            right = [j for j in range(len(paths[t+gap])) if (t+gap, j) not in prev]
            if not left or not right:
                continue
            a, b = subset(descriptions[t], left), subset(descriptions[t+gap], right)
            limit = threshold if gap == 1 or gap_threshold is None else gap_threshold
            for i, j in link(a, b, mode, model, limit, gap):
                start, end = (t, left[i]), (t+gap, right[j])
                nxt[start], prev[end] = end, start

    output = [{} for _ in paths]
    tid = 0
    for t, frame in enumerate(paths):
        for i in range(len(frame)):
            if (t, i) in prev:
                continue
            chain = [(t, i)]
            while chain[-1] in nxt:
                chain.append(nxt[chain[-1]])
            if len(chain) >= min(min_frames, len(paths)):
                tid += 1
                for time, index in chain:
                    output[time][tid] = paths[time][index]
    return output
