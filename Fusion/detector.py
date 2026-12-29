"""Выделение осей отдельных нитей на CPU. Координаты линий идут в порядке x, y."""
from collections import defaultdict

import cv2
import numpy as np
from skimage.morphology import skeletonize


def _mask(image, method):
    # Вычитаем медленно меняющийся фон. Широкое размытие сглаживает сами нити.
    raw = image.astype(np.float32)
    if method == "skeleton":
        signal = cv2.GaussianBlur(raw, (0, 0), 1.15) - cv2.GaussianBlur(raw, (0, 0), 4.5)
    else:
        signal = cv2.GaussianBlur(raw, (0, 0), 1.6) - cv2.boxFilter(raw, -1, (29, 29))

    # В основном поле зрения шум. По отклонению от медианы оценим его масштаб.
    sample = signal[::3, ::3]
    sigma = 1.4826 * np.median(np.abs(sample - np.median(sample)))
    high = np.percentile(sample, 99.5)
    if method == "skeleton":
        return signal > max(3.2 * sigma, 0.095 * high)

    # Обратная задача. Размытие превращает две соседние нити в одну полосу.
    # Подбираем неотрицательную резкую картинку, которая после размытия
    # согласуется с исходными данными. Рано останавливаемся, чтобы сдержать шум.
    # Для гауссовского ядра повторное размытие увеличивает сигму в sqrt(2) раз.
    estimate = np.maximum(signal, 0)
    for _ in range(6):
        blurred = cv2.GaussianBlur(estimate, (0, 0), 1.6 * np.sqrt(2))
        estimate = np.maximum(0, estimate + 1.8 * (signal - blurred))

    # Оставляем локальные гребни, только если сигнал заметен и до восстановления.
    threshold = max(3.6 * sigma, 0.125 * high)
    peak = cv2.dilate(estimate, np.ones((7, 7), np.uint8))
    return (signal > threshold) & (estimate > np.maximum(0.8 * threshold, 0.2 * peak))


def _chains(skeleton):
    """Разбиваем скелет на цепочки между концами и развилками."""
    pixels = np.pad(skeleton, 1)
    y, x = np.nonzero(pixels)
    xy = np.column_stack((x - 1, y - 1)).astype(np.float32)
    ids = np.full(pixels.shape, -1, np.int32)
    ids[y, x] = np.arange(len(y))
    neighbors = [[] for _ in y]
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        adj = ids[y + dy, x + dx]
        # Не срезаем по диагонали угол, если пиксели уже соединены через соседа.
        if dx and dy:
            adj[pixels[y, x + dx] | pixels[y + dy, x]] = -1
        valid = np.flatnonzero(adj >= 0)
        for i, j in zip(valid.tolist(), adj[valid].tolist()):
            neighbors[i].append(j)
            neighbors[j].append(i)

    seen = set()
    for start, links in enumerate(neighbors):
        if len(links) == 2:
            continue
        for nxt in links:
            if (start, nxt) in seen:
                continue
            path = [start, nxt]
            while len(neighbors[nxt]) == 2:
                a, b = neighbors[nxt]
                nxt = b if a == path[-2] else a
                path.append(nxt)
            seen.add((nxt, path[-2]))
            yield start, nxt, len(links), len(neighbors[nxt]), xy[path]


def _join(skeleton, merge):
    """В одной развилке продолжаем нить по наиболее близкому направлению."""
    edges = []
    group = {}

    def root(node):
        while node in group:
            node = group[node]
        return node

    for a, b, na, nb, path in _chains(skeleton):
        # У пересечения вместо одной вершины нередко две соседние развилки.
        if merge and na > 2 and nb > 2 and len(path) <= 12:
            if root(a) != root(b):
                group[root(a)] = root(b)
        elif len(path) >= 3:
            edges.append((a, b, path))

    # У ребра i два порта 2*i и 2*i+1. Смена последнего бита меняет конец.
    nodes = defaultdict(list)
    for i, (a, b, _) in enumerate(edges):
        nodes[root(a)].append(2 * i)
        nodes[root(b)].append(2 * i + 1)

    def oriented(port):
        line = edges[port // 2][2]
        return line[::-1] if port % 2 else line

    pairs = {}
    for ports in nodes.values():
        if len(ports) < 2:
            continue
        directions = {}
        for p in ports:
            line = oriented(p)
            arrow = line[min(7 if merge else 6, len(line) - 1)] - line[0]
            directions[p] = arrow / max(np.linalg.norm(arrow), 1e-6)
        # У противоположных единичных векторов скалярное произведение равно -1.
        costs = sorted((float(directions[i] @ directions[j]), i, j)
                       for i in ports for j in ports if i < j and i // 2 != j // 2)
        for cost, i, j in costs:
            if cost < -0.25 and i not in pairs and j not in pairs:
                pairs[i], pairs[j] = j, i

    used = set()
    for p in range(2 * len(edges)):
        if p in pairs or p // 2 in used:
            continue
        parts = []
        while p // 2 not in used:
            used.add(p // 2)
            parts.append(oriented(p))
            if p ^ 1 not in pairs:
                break
            p = pairs[p ^ 1]
        yield parts[0] if len(parts) == 1 else np.concatenate(parts)


def _regular(line, min_length):
    """Равномерно ставим точки вдоль дуги и убираем пиксельные ступеньки."""
    if len(line) < 5:
        return None
    distance = np.hypot(*np.diff(line, axis=0).T).cumsum()
    if distance[-1] < min_length:
        return None
    knots = np.r_[0, distance]
    steps = np.linspace(0, distance[-1], int(round(float(distance[-1]))) + 1)
    xy = np.column_stack([np.interp(steps, knots, coord) for coord in line.T])
    return cv2.GaussianBlur(xy, (1, 7), 1.15, borderType=cv2.BORDER_REPLICATE)


def _refine(lines, raw):
    """Уточняем ось по яркости поперёк линии, включая доли пикселя."""
    if not lines:
        return []
    # Собираем точки вместе, но на концах каждой нити не заходим в соседнюю.
    sizes = [len(line) for line in lines]
    ends = np.cumsum(sizes) - 1
    starts = np.r_[0, ends[:-1] + 1]
    points = np.concatenate(lines)
    i = np.arange(len(points))
    left = np.maximum(i - 3, np.repeat(starts, sizes))
    right = np.minimum(i + 3, np.repeat(ends, sizes))
    v = points[right] - points[left]
    tangent = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))

    # Три яркости задают параболу. Смещаемся к её вершине, если это максимум.
    image = cv2.GaussianBlur(raw.astype(np.float32), (0, 0), 1.2)
    samples = points[:, None, :] + normal[:, None, :] * np.array([-1.6, 0, 1.6])[None, :, None]
    # OpenCV ограничивает размер карты в одном remap.
    profiles = [cv2.remap(image, chunk, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                for chunk in np.array_split(samples.astype(np.float32), 1 + len(points) // 32000)]
    a, b, c = np.concatenate(profiles).T
    curvature = 2 * b - a - c
    shift = np.where(curvature > 0, 0.8 * (c - a) / np.maximum(curvature, 1e-6), 0)
    points += normal * shift.clip(-1, 1)[:, None]

    # Истончение сокращает концы. Частично компенсируем это вдоль касательных.
    points[starts] -= 1.2 * tangent[starts]
    points[ends] += 1.2 * tangent[ends]
    points = np.clip(points, 0, [raw.shape[1] - 1, raw.shape[0] - 1])
    return np.split(points, starts[1:])


def detect(stack, method="ridge"):
    """Из (кадры, высота, ширина) получаем список линий каждого кадра."""
    if method not in {"ridge", "skeleton"}:
        raise ValueError(f"Unknown detector {method!r}")
    output = []
    advanced = method == "ridge"
    min_length = 8.5 if advanced else 7.5
    for image in stack:
        skeleton = skeletonize(_mask(image, method))
        lines = [curve for line in _join(skeleton, advanced)
                 if (curve := _regular(line, min_length)) is not None]
        output.append(_refine(lines, image) if advanced else lines)
    return output
