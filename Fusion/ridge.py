"""Подпиксельные гребни яркости. Вход — только кадры T × H × W, выход — линии (x, y)."""
import cv2
import numpy as np
from scipy.spatial import cKDTree


SHARP = 0.65
SIGMA = 1.7
MAX_GRAD = 2.1
MIN_CURVE = 0.125
CUTOFF = 1.0
RATIO = 0.9
MIN_LENGTH = 10.0
BRIDGE = 6.5


def _ridges(frame):
    # Разность соседей подавляет плавный фон. Для независимого шума её
    # стандартное отклонение больше в sqrt(2) раз. Медиана устойчива к выбросам.
    a = frame.astype(np.float32)
    sigma = max(0.1, np.median(np.abs(a[::3, 1::2] - a[::3, :-1:2])) / 0.954)
    blur = cv2.GaussianBlur(a, (0, 0), SIGMA)
    contrast = blur - cv2.boxFilter(a, -1, (23, 23))
    # Приблизим ось в тесной паре линий, подавив широкий ореол.
    blur -= SHARP * cv2.GaussianBlur(blur, (0, 0), 2.7)
    y, x = np.nonzero(contrast > sigma * CUTOFF)
    # Градиент и матрица вторых производных (Гессиан) в ярких точках.
    g = np.pad(blur, 1, mode="edge")
    w = g.shape[1]
    g = g.ravel()
    k = (y + 1) * w + x + 1
    dx = (g[k + 1] - g[k - 1]) / 2
    dy = (g[k + w] - g[k - w]) / 2
    xx = g[k + 1] - 2 * g[k] + g[k - 1]
    yy = g[k + w] - 2 * g[k] + g[k - w]
    xy = (g[k + w + 1] - g[k + w - 1] - g[k - w + 1] + g[k - w - 1]) / 4

    # Поперёк светлой линии яркость быстро падает, вдоль меняется слабо.
    gap = np.hypot(xx - yy, 2 * xy)
    low = (xx + yy - gap) / 2
    high = low + gap
    angle = np.arctan2(-2 * xy, yy - xx) / 2
    nx, ny = np.cos(angle), np.sin(angle)
    step = (dx * nx + dy * ny) / np.maximum(-low, 1e-6)
    # Сдвиг вдоль нормали до вершины параболы обязан остаться внутри пикселя.
    good = ((np.abs(high) < -RATIO * low) &
            (np.abs(step) * np.maximum(np.abs(nx), np.abs(ny)) <= 0.52))
    # В тёмные кончики с резким спадом яркости надёжно продолжить ось нельзя.
    good &= np.abs(dx*ny - dy*nx) < -MAX_GRAD * low
    good &= -low > MIN_CURVE * sigma
    # Краевые производные при одностороннем вычислении дают ложные линии.
    good &= (x > 0) & (x < a.shape[1]-1) & (y > 0) & (y < a.shape[0]-1)
    x0 = (x + step * nx)[good]
    y0 = (y + step * ny)[good]
    return np.column_stack((x0, y0)), np.column_stack((-ny[good], nx[good]))


def _chains(points, tangents):
    """Соединяем точки, если отрезок согласуется с касательной с двух сторон."""
    a, b = cKDTree(points).query_pairs(2.6, output_type="ndarray").T
    v = points[b] - points[a]
    d = np.linalg.norm(v, axis=1)
    unit = v / np.maximum(d[:, None], 1e-6)
    ca = np.sum(unit * tangents[a], axis=1)
    cb = -np.sum(unit * tangents[b], axis=1)
    fit = np.abs(ca) + np.abs(cb)
    keep = (d > 0.05) & (fit > 1.48)
    edges = np.flatnonzero(keep)
    order = edges[np.argsort((d - 2.0 * fit)[keep])]
    # У точки ровно два свободных «места» для соседей, по одному в каждую сторону.
    left = 2 * a + (ca > 0)
    right = 2 * b + (cb > 0)
    adj = [-1] * (2 * len(points))
    for p, q in zip(left[order].tolist(), right[order].tolist()):
        if adj[p] < 0 and adj[q] < 0:
            adj[p], adj[q] = q, p

    visited = set()
    parts = []
    for p, q in enumerate(adj):
        if q >= 0 or p // 2 in visited or adj[p ^ 1] < 0:
            continue
        chain = []
        while p >= 0:
            chain.append(p // 2)
            p = adj[p ^ 1]
        visited.update(chain)
        if len(chain) >= 3:
            parts.append(points[chain])
    return parts


def _merge(parts):
    """Короткий пропуск в пересечении преодолеваем, продолжая концы по касательным."""
    if len(parts) < 2:
        return parts
    ends = np.array([q[0] for line in parts for q in (line, line[::-1])])
    dirs = np.array([q[0] - q[min(len(q)-1, 4)] for line in parts for q in (line, line[::-1])])
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-6)
    a, b = cKDTree(ends).query_pairs(BRIDGE, output_type="ndarray").T
    v = ends[b] - ends[a]
    d = np.linalg.norm(v, axis=1)
    unit = v / np.maximum(d[:, None], 1e-6)
    ca = np.sum(unit * dirs[a], axis=1)
    cb = -np.sum(unit * dirs[b], axis=1)
    ok = (a//2 != b//2) & (ca + cb > 1.4) & (ca > 0.4) & (cb > 0.4)
    order = np.flatnonzero(ok)[np.argsort((d - 5 * (ca + cb))[ok])]
    adj = [-1] * len(ends)
    for i, j in zip(a[order].tolist(), b[order].tolist()):
        if adj[i] < 0 and adj[j] < 0:
            adj[i], adj[j] = j, i
    seen = set()
    merged = []
    for p, q in enumerate(adj):
        if q >= 0 or p//2 in seen:
            continue
        chain = []
        while p >= 0:
            seen.add(p//2)
            chain.append(parts[p//2][::-1] if p % 2 else parts[p//2])
            p = adj[p ^ 1]
        merged.append(np.vstack(chain))
    return merged


def _frame(frame):
    points, tangents = _ridges(frame)
    parts = _merge(_chains(points, tangents))
    result = []
    for line in parts:
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        if s[-1] >= MIN_LENGTH:
            grid = np.linspace(0, s[-1], int(round(s[-1])) + 1)
            xy = np.column_stack([np.interp(grid, s, q) for q in line.T])
            result.append(xy.astype(np.float32))
    return result


def detect(stack):
    """Независимая обработка кадров. Возвращает список наборов линий (x, y)."""
    return [_frame(frame) for frame in stack]
