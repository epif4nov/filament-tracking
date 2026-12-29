#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Выделение экземпляров филаментов, трекинг с ID и метрики трекинга.

Модуль не требует scipy/skimage/cv2 — только numpy, Pillow и стандартную
библиотеку. Вход — вероятности центральной линии/маски из predict_zip.py или
бинарные маски; выход — полилинии филаментов с постоянными track_id.

Ключевые этапы:
    1. Пороговая бинаризация центральной линии с гистерезисом и «затвором»
       по предсказанной маске (убирает ложные линии вне филаментов).
    2. Скелетизация (Zhang-Suen) и построение пиксельного графа.
    3. Удаление коротких ответвлений и разбиение скелета на ветви.
    4. В областях пересечений ветви соединяются по касательной (наиболее
       противоположные направления), поэтому пересекающиеся филаменты
       разводятся в отдельные экземпляры, а не сливаются в один.
    5. Сшивание коллинеарных обрывков (небольшие разрывы линии).
    6. Покадровое сопоставление экземпляров с активными треками по
       предсказанию движения (постоянная скорость) + расстояние Чамфера +
       концы/ориентация полилиний; назначение — венгерским алгоритмом.
    7. Оценка трекинга относительно GT tracks.csv (MOTA, IDF1, IDSW,
       фрагментация, отдельно метрики на пересечениях).

Формат tracks.csv совместим с FANT:
    track_id,frame,point_index,y,x,width
"""

from __future__ import annotations

import colorsys
import csv
import io
import math
import zipfile
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# Структуры данных
# ---------------------------------------------------------------------------

@dataclass
class TrackInstance:
    """Один филамент в кадре: track_id и полилиния (N, 2) в координатах (y, x)."""

    track_id: int
    points: np.ndarray  # float32, shape (N, 2), columns (y, x)
    score: float = 0.0
    width: float = 3.0
    frame: int = -1

    def __post_init__(self) -> None:
        pts = np.asarray(self.points, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] != 2:
            pts = np.zeros((0, 2), dtype=np.float32)
        self.points = pts

    @property
    def length(self) -> float:
        if len(self.points) < 2:
            return 0.0
        d = np.diff(self.points, axis=0)
        return float(np.hypot(d[:, 0], d[:, 1]).sum())

    @property
    def centroid(self) -> np.ndarray:
        if len(self.points) == 0:
            return np.zeros(2, dtype=np.float32)
        return self.points.mean(axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Морфология и скелетизация (numpy)
# ---------------------------------------------------------------------------

def binary_dilate(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Дилатация квадратом (2r+1) без scipy/cv2."""
    mask = np.asarray(mask, dtype=bool)
    r = int(radius)
    if r <= 0 or not mask.any():
        return mask.copy()
    # Максимум по горизонтали и вертикали через shift+OR (для небольших r).
    out = mask.copy()
    for _ in range(r):
        cur = out.copy()
        cur[1:, :] |= out[:-1, :]
        cur[:-1, :] |= out[1:, :]
        cur[:, 1:] |= out[:, :-1]
        cur[:, :-1] |= out[:, 1:]
        # диагонали для квадратного элемента
        cur[1:, 1:] |= out[:-1, :-1]
        cur[1:, :-1] |= out[:-1, 1:]
        cur[:-1, 1:] |= out[1:, :-1]
        cur[:-1, :-1] |= out[1:, 1:]
        out = cur
    return out


def binary_erode(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    if radius <= 0:
        return mask.copy()
    return ~binary_dilate(~mask, radius)


def _hysteresis_components(weak: np.ndarray, strong: np.ndarray) -> np.ndarray:
    """Оставляет компоненты weak, содержащие хотя бы один пиксель strong."""
    weak = np.asarray(weak, dtype=bool)
    strong = np.asarray(strong, dtype=bool) & weak
    if not weak.any():
        return np.zeros_like(weak, dtype=bool)
    h, w = weak.shape
    out = np.zeros((h, w), dtype=bool)
    visited = np.zeros((h, w), dtype=bool)
    ys, xs = np.nonzero(weak)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        q = deque([(sy, sx)])
        visited[sy, sx] = True
        comp: list[tuple[int, int]] = []
        has_strong = False
        while q:
            y, x = q.popleft()
            comp.append((y, x))
            if strong[y, x]:
                has_strong = True
            for dy in (-1, 0, 1):
                ny = y + dy
                if ny < 0 or ny >= h:
                    continue
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    nx = x + dx
                    if 0 <= nx < w and weak[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))
        if has_strong:
            for y, x in comp:
                out[y, x] = True
    return out


def postprocess_center(
    prob_center: np.ndarray,
    prob_mask: np.ndarray | None = None,
    center_thr: float = 0.5,
    center_low: float | None = None,
    mask_thr: float = 0.5,
    gate_radius: int = 2,
) -> np.ndarray:
    """Бинарная центральная линия: порог + гистерезис + затвор по маске.

    Затвор (gate_radius) убирает ложные линии, лежащие вне предсказанной
    маски филаментов, а низкий порог гистерезиса сохраняет непрерывность
    слабых участков, связанных с уверенными пикселями.
    """
    pc = np.asarray(prob_center, dtype=np.float32)
    strong = pc >= float(center_thr)
    gate = None
    if prob_mask is not None and gate_radius >= 0:
        pm = np.asarray(prob_mask, dtype=np.float32) >= float(mask_thr)
        gate = binary_dilate(pm, gate_radius)
        strong &= gate
    low = float(center_low) if center_low is not None else float(center_thr)
    if low < float(center_thr):
        weak = pc >= low
        if gate is not None:
            weak &= gate
        return _hysteresis_components(weak, strong)
    return strong


def postprocess_mask(
    prob_mask: np.ndarray,
    mask_thr: float = 0.5,
    min_area: int = 0,
) -> np.ndarray:
    """Бинарная маска с удалением мелких компонент (если min_area > 0)."""
    pm = np.asarray(prob_mask, dtype=np.float32) >= float(mask_thr)
    if min_area <= 0 or not pm.any():
        return pm
    h, w = pm.shape
    out = np.zeros((h, w), dtype=bool)
    visited = np.zeros((h, w), dtype=bool)
    ys, xs = np.nonzero(pm)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        q = deque([(sy, sx)])
        visited[sy, sx] = True
        comp: list[tuple[int, int]] = []
        while q:
            y, x = q.popleft()
            comp.append((y, x))
            for dy in (-1, 0, 1):
                ny = y + dy
                if ny < 0 or ny >= h:
                    continue
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    nx = x + dx
                    if 0 <= nx < w and pm[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))
        if len(comp) >= int(min_area):
            for y, x in comp:
                out[y, x] = True
    return out


def skeletonize_zhang_suen(binary: np.ndarray) -> np.ndarray:
    """Тонкая скелетизация Zhang-Suen (8-связность), только numpy."""
    img = np.asarray(binary, dtype=bool).copy()
    if not img.any():
        return img
    # Работаем по bounding box, чтобы не гонять пустые поля.
    ys, xs = np.nonzero(img)
    y0 = max(0, int(ys.min()) - 1)
    y1 = min(img.shape[0], int(ys.max()) + 2)
    x0 = max(0, int(xs.min()) - 1)
    x1 = min(img.shape[1], int(xs.max()) + 2)
    sub = img[y0:y1, x0:x1].astype(np.uint8)
    changed = True
    max_iter = 80
    it = 0
    while changed and it < max_iter:
        changed = False
        it += 1
        for step in (0, 1):
            p = np.pad(sub, 1, mode="constant")
            p2 = p[:-2, 1:-1]   # north
            p3 = p[:-2, 2:]     # north-east
            p4 = p[1:-1, 2:]    # east
            p5 = p[2:, 2:]      # south-east
            p6 = p[2:, 1:-1]    # south
            p7 = p[2:, :-2]     # south-west
            p8 = p[1:-1, :-2]   # west
            p9 = p[:-2, :-2]    # north-west
            b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            a = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            cond = (sub == 1) & (b >= 2) & (b <= 6) & (a == 1)
            if step == 0:
                cond &= ~((p2 == 1) & (p4 == 1) & (p6 == 1))
                cond &= ~((p4 == 1) & (p6 == 1) & (p8 == 1))
            else:
                cond &= ~((p2 == 1) & (p4 == 1) & (p8 == 1))
                cond &= ~((p2 == 1) & (p6 == 1) & (p8 == 1))
            if cond.any():
                sub[cond] = 0
                changed = True
    out = np.zeros_like(img, dtype=bool)
    out[y0:y1, x0:x1] = sub.astype(bool)
    return out


# ---------------------------------------------------------------------------
# Пиксельный граф скелета и развод ветвей в пересечениях
# ---------------------------------------------------------------------------

@dataclass
class _Branch:
    index: int
    points: np.ndarray            # (N, 2) float32, (y, x), от узла 0 к узлу 1
    node0: int = -1               # id узла-кластера или -1 (конец/свободный)
    node1: int = -1
    length: float = 0.0
    keep: bool = True


def _polyline_length(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    d = np.diff(points, axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def resample_polyline(points: np.ndarray, step: float = 2.0) -> np.ndarray:
    """Равномерная выборка полилинии по длине дуги (шаг step пикселей)."""
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) <= 2 or step <= 0:
        return pts.copy()
    seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total <= 1e-6:
        return pts[:1].copy()
    n = max(2, int(math.ceil(total / float(step))) + 1)
    samples = np.linspace(0.0, total, n, dtype=np.float32)
    y = np.interp(samples, cum, pts[:, 0])
    x = np.interp(samples, cum, pts[:, 1])
    return np.stack([y, x], axis=1).astype(np.float32)


def smooth_polyline(points: np.ndarray, iterations: int = 2) -> np.ndarray:
    """Лёгкое сглаживание пиксельной лесенки (концы фиксируются)."""
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) < 3:
        return pts.copy()
    out = pts.copy()
    for _ in range(max(0, iterations)):
        if len(out) < 3:
            break
        new = out.copy()
        new[1:-1] = 0.25 * out[:-2] + 0.5 * out[1:-1] + 0.25 * out[2:]
        out = new
    return out


def _skeleton_branches(skeleton: np.ndarray) -> tuple[list[_Branch], list[list[int]], dict[int, list[tuple[int, int]]]]:
    """Строит ветви скелета и кластеры узлов.

    Возвращает (branches, node_branches, node_ends), где node_ends[node] —
    список (branch_index, end) инцидентных концов ветвей.
    """
    h, w = skeleton.shape
    ys, xs = np.nonzero(skeleton)
    n_px = len(ys)
    if n_px == 0:
        return [], [], {}
    # Индекс пикселя по (y, x) через плоский массив размером H*W.
    pix_id = np.full((h, w), -1, dtype=np.int32)
    pix_id[ys, xs] = np.arange(n_px, dtype=np.int32)
    coords = np.stack([ys, xs], axis=1).astype(np.int32)

    # Список рёбер: 8-связность, но без диагоналей внутри 2x2 блока
    # (иначе на пересечениях возникают треугольники).
    adj: list[list[int]] = [[] for _ in range(n_px)]
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        ny = ys + dy
        nx = xs + dx
        valid = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        idx = np.nonzero(valid)[0]
        if idx.size == 0:
            continue
        iy = ys[idx] + dy
        ix = xs[idx] + dx
        j = pix_id[iy, ix]
        ok = j >= 0
        if dy != 0 and dx != 0:
            # диагональ разрешаем, только если оба ортогональных соседа пусты
            o1 = skeleton[ys[idx], xs[idx] + dx]
            o2 = skeleton[ys[idx] + dy, xs[idx]]
            ok &= ~(o1 | o2)
        for a, b in zip(idx[ok].tolist(), j[ok].tolist()):
            adj[a].append(b)
            adj[b].append(a)

    deg = np.array([len(a) for a in adj], dtype=np.int32)
    # Кластеры узлов: соседние пиксели с deg != 2.
    node_of_pixel = np.full(n_px, -1, dtype=np.int32)
    node_pixels: list[list[int]] = []
    for start in np.nonzero(deg != 2)[0].tolist():
        if node_of_pixel[start] != -1:
            continue
        nid = len(node_pixels)
        q = deque([start])
        node_of_pixel[start] = nid
        members: list[int] = []
        while q:
            u = q.popleft()
            members.append(u)
            for v in adj[u]:
                if deg[v] != 2 and node_of_pixel[v] == -1:
                    node_of_pixel[v] = nid
                    q.append(v)
        node_pixels.append(members)

    node_center: list[np.ndarray] = []
    for members in node_pixels:
        cc = coords[np.asarray(members, dtype=np.int32)].astype(np.float32)
        node_center.append(cc.mean(axis=0))

    branches: list[_Branch] = []
    visited_chain = np.zeros(n_px, dtype=bool)
    # Трассировка от каждого узла по всем инцидентным рёбрам.
    for nid, members in enumerate(node_pixels):
        for u in members:
            for v in adj[u]:
                if node_of_pixel[v] != -1:
                    continue
                if visited_chain[v]:
                    continue
                # Идём по цепочке degree==2 пикселей.
                chain = [v]
                visited_chain[v] = True
                prev = u
                cur = v
                while True:
                    nxt = -1
                    for cand in adj[cur]:
                        if cand != prev and deg[cand] == 2:
                            nxt = cand
                            break
                    if nxt == -1:
                        # Могли выйти на узел-сосед (cur имеет deg != 2) —
                        # сюда не попадём; если тупик, end_node = -1.
                        break
                    if visited_chain[nxt]:
                        break
                    visited_chain[nxt] = True
                    chain.append(nxt)
                    prev, cur = cur, nxt
                # Конец цепочки: ищем соседний узел.
                end_node = -1
                # cur — последний chain-пиксель (deg==2) или v
                tail = chain[-1]
                for cand in adj[tail]:
                    if cand == (chain[-2] if len(chain) >= 2 else u):
                        continue
                    if node_of_pixel[cand] != -1:
                        end_node = int(node_of_pixel[cand])
                        break
                # Если цепочка замкнулась в тот же узел через соседа
                if end_node == -1:
                    for cand in adj[tail]:
                        if node_of_pixel[cand] == nid:
                            end_node = nid
                            break
                pts_list = [node_center[nid]] + [
                    coords[i].astype(np.float32) for i in chain
                ]
                if end_node != -1:
                    pts_list.append(node_center[end_node])
                pts = np.asarray(pts_list, dtype=np.float32)
                length = _polyline_length(pts)
                branches.append(
                    _Branch(
                        index=len(branches),
                        points=pts,
                        node0=nid,
                        node1=end_node,
                        length=length,
                    )
                )

    # Чистые петли/компоненты без узлов (все deg==2).
    remaining = np.nonzero((deg == 2) & (~visited_chain))[0]
    for start in remaining.tolist():
        if visited_chain[start]:
            continue
        chain = [start]
        visited_chain[start] = True
        prev = -1
        cur = start
        while True:
            nxt = -1
            for cand in adj[cur]:
                if cand != prev and not visited_chain[cand] and deg[cand] == 2:
                    nxt = cand
                    break
            if nxt == -1:
                break
            visited_chain[nxt] = True
            chain.append(nxt)
            prev, cur = cur, nxt
        pts = coords[np.asarray(chain, dtype=np.int32)].astype(np.float32)
        if len(pts) >= 2:
            pts = np.vstack([pts, pts[:1]])
            branches.append(
                _Branch(index=len(branches), points=pts, node0=-1, node1=-1,
                        length=_polyline_length(pts))
            )

    # Инцидентность узлов (после фильтрации коротких ответвлений).
    node_branches: list[list[int]] = [[] for _ in node_pixels]
    for br in branches:
        for end, nid in enumerate((br.node0, br.node1)):
            if nid >= 0:
                node_branches[nid].append(br.index)

    node_ends: dict[int, list[tuple[int, int]]] = {}
    for nid, blist in enumerate(node_branches):
        ends: list[tuple[int, int]] = []
        for bi in blist:
            br = branches[bi]
            if br.node0 == nid:
                ends.append((bi, 0))
            if br.node1 == nid:
                ends.append((bi, 1))
        node_ends[nid] = ends
    return branches, node_branches, node_ends


def _end_direction(points: np.ndarray, end: int, look: float = 6.0) -> np.ndarray:
    """Единичный вектор, направленный от конца полилинии внутрь неё."""
    pts = np.asarray(points, dtype=np.float32)
    n = len(pts)
    if n < 2:
        return np.zeros(2, dtype=np.float32)
    if end == 0:
        anchor = pts[0]
        seg = pts[1:] - anchor
    else:
        anchor = pts[-1]
        seg = pts[:-1] - anchor
        seg = seg[::-1]
    dist = np.hypot(seg[:, 0], seg[:, 1])
    idx = int(np.argmax(dist >= look))
    if dist[idx] < look:
        idx = len(dist) - 1
    vec = seg[idx]
    norm = float(np.hypot(vec[0], vec[1]))
    if norm < 1e-6:
        return np.zeros(2, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def _best_pairing(ends: list[tuple[int, int]], branches: list[_Branch]) -> list[tuple[int, int]]:
    """Максимальное по сумме collinearity разбиение концов на пары.

    Возвращает список пар индексов в списке ends (i, j), i < j.
    """
    k = len(ends)
    if k < 2:
        return []
    dirs = [_end_direction(branches[bi].points, end) for bi, end in ends]
    score = np.zeros((k, k), dtype=np.float32)
    for i in range(k):
        for j in range(i + 1, k):
            if ends[i][0] == ends[j][0]:
                continue
            # Продолжение: направления ОТ узла должны быть противоположны.
            dot = float(np.dot(dirs[i], dirs[j]))
            score[i, j] = score[j, i] = -dot
    # Небольшие узлы (обычно 3-4, редко до 8) — точный DP по маске.
    if k > 10:
        used = [False] * k
        pairs: list[tuple[int, int]] = []
        order = sorted(
            ((score[i, j], i, j) for i in range(k) for j in range(i + 1, k)),
            reverse=True,
        )
        for s, i, j in order:
            if not used[i] and not used[j]:
                used[i] = used[j] = True
                pairs.append((i, j))
        return pairs
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def solve(mask: int) -> tuple[float, tuple[tuple[int, int], ...]]:
        if mask == 0:
            return 0.0, ()
        # первый установленный бит
        i = (mask & -mask).bit_length() - 1
        rest = mask & ~(1 << i)
        best_val, best_pairs = solve(rest)  # i остаётся без пары
        m = rest
        while m:
            lsb = m & -m
            j = lsb.bit_length() - 1
            m ^= lsb
            val, prs = solve(rest & ~(1 << j))
            val += float(score[i, j])
            if val > best_val + 1e-6:
                best_val = val
                best_pairs = ((i, j),) + prs
        return best_val, best_pairs

    _, pairs_t = solve((1 << k) - 1)
    return list(pairs_t)


def _stitch_strands(
    branches: list[_Branch],
    node_ends: dict[int, list[tuple[int, int]]],
    spur_length: float,
    merge_length: float = 10.0,
) -> list[np.ndarray]:
    """Соединяет ветви в экземпляры, разводя пересечения по касательной."""
    keep = [True] * len(branches)
    # Удаляем короткие тупиковые ответвления (шпоры скелета).
    for nid, ends in node_ends.items():
        if len(ends) == 1:
            bi, end = ends[0]
            # Тупик: другой конец — узел-разветвление (или свободен).
            if branches[bi].length < spur_length:
                keep[bi] = False

    # На пологих пересечениях скелет образует два узла, соединённых
    # коротким общим «мостом». Объединяем такие узлы в один супер-узел,
    # чтобы все концы разводились совместно и нить не рвалась на мосту.
    internal = [False] * len(branches)
    parent: dict[int, int] = {nid: nid for nid in node_ends}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    if merge_length > 0:
        for bi, br in enumerate(branches):
            if not keep[bi]:
                continue
            if (
                br.node0 >= 0
                and br.node1 >= 0
                and br.node0 != br.node1
                and br.length <= merge_length
                and len(node_ends.get(br.node0, ())) >= 3
                and len(node_ends.get(br.node1, ())) >= 3
            ):
                union(br.node0, br.node1)
                internal[bi] = True

    clusters: dict[int, list[int]] = {}
    for nid in node_ends:
        clusters.setdefault(find(nid), []).append(nid)

    # Пары (branch_idx,end) -> (branch_idx,end).
    pair: dict[tuple[int, int], tuple[int, int]] = {}
    for nids in clusters.values():
        ends: list[tuple[int, int]] = []
        seen_ends: set[tuple[int, int]] = set()
        for nid in nids:
            for bi, end in node_ends[nid]:
                if not keep[bi] or internal[bi] or (bi, end) in seen_ends:
                    continue
                seen_ends.add((bi, end))
                ends.append((bi, end))
        if len(ends) < 2:
            continue
        pairs = _best_pairing(ends, branches)
        for i, j in pairs:
            a = ends[i]
            b = ends[j]
            pair[a] = b
            pair[b] = a

    visited = [False] * len(branches)
    strands: list[np.ndarray] = []
    active = [
        i for i in range(len(branches)) if keep[i] and not internal[i]
    ]
    if not active:
        return strands

    def traverse(start_bi: int, start_end: int) -> np.ndarray:
        chunks: list[np.ndarray] = []
        bi, end = start_bi, start_end
        while True:
            if visited[bi]:
                break
            visited[bi] = True
            br = branches[bi]
            pts = br.points if end == 0 else br.points[::-1]
            if chunks and len(pts) > 1 and len(chunks[-1]) > 0:
                # Общий узел уже присутствует в конце предыдущего куска.
                if np.hypot(*(pts[0] - chunks[-1][-1])) < 1e-3:
                    pts = pts[1:]
            if len(pts):
                chunks.append(pts)
            exit_end = 1 - end
            nxt = pair.get((bi, exit_end))
            if nxt is None:
                break
            bi, end = nxt
            if visited[bi]:
                break
        if not chunks:
            return np.zeros((0, 2), dtype=np.float32)
        out = np.vstack(chunks)
        # Убираем возможный дубликат в замыкании петли.
        if len(out) > 2 and np.hypot(*(out[0] - out[-1])) < 1e-3:
            out = out[:-1]
        return out.astype(np.float32)

    # Сначала начинаем со свободных концов, затем — с оставшихся циклов.
    free_starts: list[tuple[int, int]] = []
    for bi in active:
        for end in (0, 1):
            if (bi, end) not in pair:
                free_starts.append((bi, end))
    for bi, end in free_starts:
        if not visited[bi]:
            pts = traverse(bi, end)
            if len(pts) >= 2:
                strands.append(pts)
    for bi in active:
        if not visited[bi]:
            pts = traverse(bi, 0)
            if len(pts) >= 2:
                strands.append(pts)
    return strands


def _bridge_strand_gaps(
    strands: list[TrackInstance],
    max_gap: float = 5.0,
    min_length: float = 0.0,
) -> list[TrackInstance]:
    """Сшивает коллинеарные обрывки полилиний на расстоянии <= max_gap."""
    if max_gap <= 0 or len(strands) < 2:
        return strands
    items = [TrackInstance(t.track_id, t.points, t.score, t.width, t.frame) for t in strands]
    cos_turn = 0.55
    while len(items) >= 2:
        n = len(items)
        # Концы и направления внутрь для каждого обрывка.
        endpoints = np.zeros((n, 2, 2), dtype=np.float32)
        dirs = np.zeros((n, 2, 2), dtype=np.float32)
        for k, it in enumerate(items):
            p = it.points
            endpoints[k, 0] = p[0]
            endpoints[k, 1] = p[-1]
            dirs[k, 0] = _end_direction(p, 0)
            dirs[k, 1] = _end_direction(p, 1)
        best = None  # (cost, i, ei, j, ej)
        for i in range(n - 1):
            for ei in (0, 1):
                vec = endpoints[i + 1:] - endpoints[i, ei]  # (m, 2, 2)
                dist = np.hypot(vec[..., 0], vec[..., 1])  # (m, 2)
                cand_mask = dist <= max_gap
                if not cand_mask.any():
                    continue
                safe_dist = np.where(dist > 1e-6, dist, 1.0)
                u = vec / safe_dist[..., None]
                s1 = -(u @ dirs[i, ei])  # (m, 2)
                s2 = (dirs[i + 1:] * u).sum(axis=-1)  # (m, 2)
                s_min = np.minimum(s1, s2)
                ok = cand_mask & (s_min >= cos_turn)
                if not ok.any():
                    continue
                cost = dist + 4.0 * (1.0 - s_min)
                cost = np.where(ok, cost, np.inf)
                flat = int(np.argmin(cost))
                jj, ej = divmod(flat, 2)
                cval = float(cost[jj, ej])
                if np.isfinite(cval) and (best is None or cval < best[0]):
                    best = (cval, i, ei, i + 1 + jj, ej)
        if best is None:
            break
        _, i, ei, j, ej = best
        pi = items[i].points
        pj = items[j].points
        a = pi if ei == 1 else pi[::-1]   # конец ei — последний
        b = pj if ej == 0 else pj[::-1]   # конец ej — первый
        merged = np.vstack([a, b[1:] if len(b) > 1 and np.hypot(*(a[-1] - b[0])) < 1e-3 else b])
        new_item = TrackInstance(
            track_id=items[i].track_id,
            points=merged,
            score=0.5 * (items[i].score + items[j].score),
            width=max(items[i].width, items[j].width),
            frame=items[i].frame,
        )
        # Заменяем i, удаляем j (индекс j > i).
        items[i] = new_item
        del items[j]
    return [it for it in items if it.length >= min_length]


def _merge_touching_fragments(
    strands: list[TrackInstance],
    max_gap: float = 4.0,
) -> list[TrackInstance]:
    """Склеивает обрывки, концы которых почти совпадают (излом/разрыв).

    В отличие от ``_bridge_strand_gaps`` не требует коллинеарности: на
    резком изгибе или в месте, где скелет распался на два куска, два
    конца одной нити могут сходиться под заметным углом. Чтобы не
    соединить разные филаменты в точке их касания, склейка выполняется
    только если рядом с выбранной парой концов нет третьего конца.
    """
    if max_gap <= 0 or len(strands) < 2:
        return strands
    items = [TrackInstance(t.track_id, t.points, t.score, t.width, t.frame) for t in strands]
    while len(items) >= 2:
        n = len(items)
        ends = np.zeros((n, 2, 2), dtype=np.float32)
        for k, it in enumerate(items):
            ends[k, 0] = it.points[0]
            ends[k, 1] = it.points[-1]
        flat = ends.reshape(-1, 2)
        best: tuple[float, int, int, int, int] | None = None
        for i in range(n - 1):
            for ei in (0, 1):
                d = np.hypot(
                    ends[i + 1 :, :, 0] - ends[i, ei, 0],
                    ends[i + 1 :, :, 1] - ends[i, ei, 1],
                )
                jj, ej = np.unravel_index(int(np.argmin(d)), d.shape)
                dist = float(d[jj, ej])
                if dist > max_gap:
                    continue
                j = i + 1 + int(jj)
                # Не склеиваем два конца одного и того же экземпляра.
                if j == i:
                    continue
                # Проверяем, что рядом нет третьего конца (пересечение).
                p = ends[i, ei]
                q = ends[j, ej]
                radius = max(2.5, dist * 1.6)
                near = np.hypot(flat[:, 0] - p[0], flat[:, 1] - p[1]) <= radius
                near |= np.hypot(flat[:, 0] - q[0], flat[:, 1] - q[1]) <= radius
                # Два выбранных конца + возможные их «парные» концы.
                pair_indices = {i * 2 + ei, j * 2 + ej}
                third = [
                    idx for idx, flag in enumerate(near) if flag and idx not in pair_indices
                    and idx // 2 not in (i, j)
                ]
                if third:
                    continue
                if best is None or dist < best[0]:
                    best = (dist, i, ei, j, ej)
        if best is None:
            break
        _, i, ei, j, ej = best
        pi = items[i].points
        pj = items[j].points
        a = pi if ei == 1 else pi[::-1]
        b = pj if ej == 0 else pj[::-1]
        if len(a) and len(b) and np.hypot(*(a[-1] - b[0])) < 1e-3:
            b = b[1:]
        merged = np.vstack([a, b]) if len(b) else a
        items[i] = TrackInstance(
            track_id=items[i].track_id,
            points=merged,
            score=0.5 * (items[i].score + items[j].score),
            width=max(items[i].width, items[j].width),
            frame=items[i].frame,
        )
        del items[j]
    return items


# ---------------------------------------------------------------------------
# Извлечение экземпляров из вероятностей модели
# ---------------------------------------------------------------------------

def _sample_score(prob: np.ndarray, points: np.ndarray) -> float:
    if len(points) == 0:
        return 0.0
    h, w = prob.shape[:2]
    ys = np.clip(np.rint(points[:, 0]).astype(np.int32), 0, h - 1)
    xs = np.clip(np.rint(points[:, 1]).astype(np.int32), 0, w - 1)
    return float(prob[ys, xs].mean())


def _refine_points_subpixel(
    points: np.ndarray,
    prob: np.ndarray,
    radius: int = 1,
    power: float = 2.0,
) -> np.ndarray:
    """Субпиксельное уточнение точек полилинии по локальному центроиду вероятности."""
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) == 0:
        return pts
    h, w = prob.shape[:2]
    out = pts.copy()
    off = np.arange(-radius, radius + 1, dtype=np.float32)
    oy, ox = np.meshgrid(off, off, indexing="ij")
    for i, (y, x) in enumerate(pts):
        y0 = int(np.clip(round(float(y)), 0, h - 1))
        x0 = int(np.clip(round(float(x)), 0, w - 1))
        ys = np.clip(y0 + np.arange(-radius, radius + 1), 0, h - 1)
        xs = np.clip(x0 + np.arange(-radius, radius + 1), 0, w - 1)
        patch = prob[np.ix_(ys, xs)].astype(np.float32)
        weights = np.maximum(patch, 0.0) ** float(power)
        s = float(weights.sum())
        if s <= 1e-6:
            continue
        cy = float((weights * (ys[:, None] - y)).sum() / s)
        cx = float((weights * (xs[None, :] - x)).sum() / s)
        # Ограничиваем сдвиг половиной радиуса, чтобы не увести линию.
        cy = float(np.clip(cy, -0.75 * radius, 0.75 * radius))
        cx = float(np.clip(cx, -0.75 * radius, 0.75 * radius))
        out[i, 0] = np.clip(y + cy, 0.0, h - 1.0)
        out[i, 1] = np.clip(x + cx, 0.0, w - 1.0)
    return out


def extract_frame_instances(
    prob_center: np.ndarray,
    prob_mask: np.ndarray | None = None,
    center_thr: float = 0.65,
    center_low: float | None = 0.4,
    mask_thr: float = 0.6,
    gate_radius: int = 2,
    min_length: float = 6.0,
    spur_length: float = 3.0,
    bridge_gap: float = 5.0,
    merge_length: float = 10.0,
    touch_gap: float = 0.0,
    smooth: bool = True,
    subpixel: bool = False,
) -> list[TrackInstance]:
    """Извлекает экземпляры филаментов из карт вероятностей одного кадра."""
    pc = np.asarray(prob_center, dtype=np.float32)
    binary = postprocess_center(
        pc,
        prob_mask=prob_mask,
        center_thr=center_thr,
        center_low=center_low,
        mask_thr=mask_thr,
        gate_radius=gate_radius,
    )
    if not binary.any():
        return []
    skeleton = skeletonize_zhang_suen(binary)
    branches, _, node_ends = _skeleton_branches(skeleton)
    if not branches:
        return []
    raw_strands = _stitch_strands(
        branches, node_ends, spur_length=spur_length, merge_length=merge_length
    )
    instances: list[TrackInstance] = []
    for pts in raw_strands:
        if len(pts) < 2:
            continue
        if smooth:
            pts = smooth_polyline(pts, iterations=2)
        pts = resample_polyline(pts, step=2.0)
        if subpixel:
            pts = _refine_points_subpixel(pts, pc)
        length = _polyline_length(pts)
        if length < min_length:
            continue
        instances.append(
            TrackInstance(
                track_id=0,
                points=pts,
                score=_sample_score(pc, pts),
                width=3.0,
            )
        )
    if bridge_gap > 0 and len(instances) > 1:
        instances = _bridge_strand_gaps(instances, max_gap=bridge_gap, min_length=min_length)
    if touch_gap > 0 and len(instances) > 1:
        instances = _merge_touching_fragments(instances, max_gap=touch_gap)
        instances = [it for it in instances if it.length >= min_length]
    # Стабильный порядок (сверху вниз, слева направо) не обязателен, но удобен.
    instances.sort(key=lambda it: (float(it.points[0, 0]), float(it.points[0, 1])))
    return instances


# ---------------------------------------------------------------------------
# Венгерский алгоритм и сопоставление полилиний
# ---------------------------------------------------------------------------

def linear_sum_assignment(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Минимальное назначение для прямоугольной матрицы (без scipy)."""
    cost = np.asarray(cost, dtype=np.float64)
    if cost.ndim != 2 or cost.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    transposed = cost.shape[0] > cost.shape[1]
    if transposed:
        cost = cost.T
    n, m = cost.shape  # n <= m
    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(m + 1, dtype=np.float64)
    p = np.zeros(m + 1, dtype=np.int64)
    way = np.zeros(m + 1, dtype=np.int64)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf, dtype=np.float64)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(0, m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    rows: list[int] = []
    cols: list[int] = []
    for j in range(1, m + 1):
        if p[j] != 0:
            rows.append(int(p[j]) - 1)
            cols.append(j - 1)
    rows_arr = np.asarray(rows, dtype=np.int64)
    cols_arr = np.asarray(cols, dtype=np.int64)
    if transposed:
        return cols_arr, rows_arr
    return rows_arr, cols_arr


def symmetric_chamfer(points_a: np.ndarray, points_b: np.ndarray) -> float:
    """Симметричное среднее расстояние до ближайшей точки (в пикселях)."""
    a = np.asarray(points_a, dtype=np.float32)
    b = np.asarray(points_b, dtype=np.float32)
    if len(a) == 0 or len(b) == 0:
        return 1e6
    # Для длинных полилиний прореживаем до ~64 точек, чтобы было быстро.
    if len(a) > 64:
        a = a[np.linspace(0, len(a) - 1, 64).astype(np.int32)]
    if len(b) > 64:
        b = b[np.linspace(0, len(b) - 1, 64).astype(np.int32)]
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)
    min_a = np.sqrt(d2.min(axis=1)).mean()
    min_b = np.sqrt(d2.min(axis=0)).mean()
    return float(0.5 * (min_a + min_b))


def _endpoint_distance(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return 1e6
    direct = np.hypot(*(a[0] - b[0])) + np.hypot(*(a[-1] - b[-1]))
    rev = np.hypot(*(a[0] - b[-1])) + np.hypot(*(a[-1] - b[0]))
    return float(0.5 * min(direct, rev))


def _principal_axis(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) < 2:
        return np.array([1.0, 0.0], dtype=np.float32)
    # Направление по концам устойчивее для изогнутых филаментов.
    vec = pts[-1] - pts[0]
    norm = float(np.hypot(vec[0], vec[1]))
    if norm < 1e-6:
        centered = pts - pts.mean(axis=0)
        cov = centered.T @ centered
        vals, vecs = np.linalg.eigh(cov)
        vec = vecs[:, int(np.argmax(vals))]
        norm = float(np.hypot(vec[0], vec[1])) + 1e-6
    return (vec / norm).astype(np.float32)


def pair_cost(pred: TrackInstance, det: TrackInstance, orient_weight: float = 2.5) -> float:
    """Стоимость сопоставления предсказанной и текущей полилиний."""
    chamfer = symmetric_chamfer(pred.points, det.points)
    if chamfer >= 1e5:
        return 1e6
    cent = float(np.hypot(*(pred.centroid - det.centroid)))
    ends = _endpoint_distance(pred.points, det.points)
    axis_a = _principal_axis(pred.points)
    axis_b = _principal_axis(det.points)
    cos_abs = min(1.0, abs(float(np.dot(axis_a, axis_b))))
    angle = math.acos(cos_abs)  # 0..pi/2
    len_diff = abs(pred.length - det.length)
    return float(
        1.0 * chamfer
        + 0.20 * cent
        + 0.25 * ends
        + 0.025 * len_diff
        + orient_weight * (angle / (math.pi / 2.0))
    )


# ---------------------------------------------------------------------------
# Трекинг по кадрам (постоянная скорость + венгерское назначение)
# ---------------------------------------------------------------------------

@dataclass
class _TrackFeature:
    """Компактные признаки полилинии для быстрого сопоставления."""

    points: np.ndarray
    centroid: np.ndarray
    p0: np.ndarray
    p1: np.ndarray
    axis: np.ndarray
    length: float


def _make_feature(points: np.ndarray, max_samples: int = 24) -> _TrackFeature:
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) == 0:
        z = np.zeros(2, dtype=np.float32)
        return _TrackFeature(np.zeros((0, 2), np.float32), z, z, z, np.array([1.0, 0.0], np.float32), 0.0)
    if len(pts) > max_samples:
        idx = np.linspace(0, len(pts) - 1, max_samples).astype(np.int32)
        sample = pts[idx]
    else:
        sample = pts.copy()
    return _TrackFeature(
        points=sample.astype(np.float32),
        centroid=pts.mean(axis=0).astype(np.float32),
        p0=pts[0].astype(np.float32),
        p1=pts[-1].astype(np.float32),
        axis=_principal_axis(pts),
        length=_polyline_length(pts),
    )


def _shift_feature(feat: _TrackFeature, shift: np.ndarray) -> _TrackFeature:
    sh = np.asarray(shift, dtype=np.float32)
    return _TrackFeature(
        points=feat.points + sh[None, :],
        centroid=feat.centroid + sh,
        p0=feat.p0 + sh,
        p1=feat.p1 + sh,
        axis=feat.axis,
        length=feat.length,
    )


def _chamfer_feat(a: _TrackFeature, b: _TrackFeature) -> float:
    if len(a.points) == 0 or len(b.points) == 0:
        return 1e6
    diff = a.points[:, None, :] - b.points[None, :, :]
    d2 = (diff * diff).sum(axis=2)
    return float(0.5 * (np.sqrt(d2.min(axis=1)).mean() + np.sqrt(d2.min(axis=0)).mean()))


def _pair_cost_feat(
    pred: _TrackFeature,
    det: _TrackFeature,
    orient_weight: float = 2.5,
) -> tuple[float, float, float]:
    chamfer = _chamfer_feat(pred, det)
    if chamfer >= 1e5:
        return 1e6, chamfer, 1e6
    cent = float(np.hypot(*(pred.centroid - det.centroid)))
    direct = float(np.hypot(*(pred.p0 - det.p0)) + np.hypot(*(pred.p1 - det.p1)))
    rev = float(np.hypot(*(pred.p0 - det.p1)) + np.hypot(*(pred.p1 - det.p0)))
    ends = 0.5 * min(direct, rev)
    cos_abs = min(1.0, abs(float(np.dot(pred.axis, det.axis))))
    angle = math.acos(cos_abs)
    len_diff = abs(pred.length - det.length)
    cost = (
        chamfer
        + 0.20 * cent
        + 0.25 * ends
        + 0.025 * len_diff
        + orient_weight * (angle / (math.pi / 2.0))
    )
    return float(cost), chamfer, cent


@dataclass
class _Trajectory:
    track_id: int
    last_frame: int
    feat: _TrackFeature
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    hits: int = 1
    misses: int = 0

    def predict_feature(
        self, frame: int, vel_scale: float = 1.0, max_dt: float | None = None
    ) -> _TrackFeature:
        dt = float(frame - self.last_frame)
        if dt == 0.0 or not self.velocity.any() or vel_scale == 0.0:
            return self.feat
        if max_dt is not None:
            dt = min(dt, float(max_dt))
        return _shift_feature(self.feat, self.velocity * (dt * vel_scale))


def _border_distance(point: np.ndarray, h: int = 512, w: int = 512) -> float:
    y, x = float(point[0]), float(point[1])
    return min(y, x, (h - 1) - y, (w - 1) - x)


def track_instances(
    frames_instances: list[list[TrackInstance]],
    max_chamfer: float = 24.0,
    max_centroid: float = 45.0,
    max_age: int = 2,
    orient_weight: float = 2.5,
    min_hits: int = 1,
    vel_smooth: float = 0.6,
    match_cost: float = 40.0,
    vel_scale: float = 0.5,
    border_margin: float = 26.0,
    border_memory: int = 8,
    border_max_chamfer: float = 70.0,
    border_max_centroid: float = 140.0,
    border_match_cost: float = 34.0,
    vel_dir_weight: float = 0.0,
    fused_ratio: float = 0.0,
    motion_model: str = "const_vel",
    ab_alpha: float = 0.6,
    ab_beta: float = 0.3,
) -> list[list[TrackInstance]]:
    """Назначает стабильные track_id экземплярам по всей последовательности.

    Вход: список по кадрам, в каждом — экземпляры с произвольными id.
    Выход: новый список по кадрам с track_id и заполненным frame.

    Треки, пропавшие у границы кадра, удерживаются в памяти дольше
    (border_memory) и сопоставляются с ослабленным пространственным
    затвором — филамент может временно выйти из поля зрения и вернуться.
    """
    trajectories: dict[int, _Trajectory] = {}
    active_ids: list[int] = []
    next_id = 1
    out_frames: list[list[TrackInstance]] = []
    big = 1e9

    for frame_idx, detections in enumerate(frames_instances):
        # Удаляем треки, слишком долго отсутствовавшие. У границы кадра
        # трек живёт дольше.
        border_flags: dict[int, bool] = {}
        for tid in list(trajectories):
            tr = trajectories[tid]
            age = frame_idx - tr.last_frame
            is_border = _border_distance(tr.feat.centroid) <= border_margin
            border_flags[tid] = is_border
            limit = border_memory if is_border else max_age
            if age > limit:
                del trajectories[tid]
        active_ids = [tid for tid in active_ids if tid in trajectories]

        dets = [
            TrackInstance(0, np.asarray(d.points, dtype=np.float32).copy(),
                          d.score, d.width, frame_idx)
            for d in detections
        ]
        det_feats = [_make_feature(d.points) for d in dets]
        assignments: dict[int, int] = {}  # det idx -> track id
        if active_ids and dets:
            n_tr = len(active_ids)
            n_det = len(dets)
            # Дополнительные столбцы — «трек остался без пары». Без них
            # венгерский алгоритм вынужден назначать все треки, и трек,
            # закончившийся на прошлом кадре, «крадёт» чужую детекцию.
            cost = np.full((n_tr, n_det + n_tr), big, dtype=np.float64)
            row_limit = np.empty(n_tr, dtype=np.float64)
            det_centroids = np.stack([f.centroid for f in det_feats])
            for r, tid in enumerate(active_ids):
                tr = trajectories[tid]
                is_border = border_flags.get(tid, False)
                lost = (frame_idx - tr.last_frame) > 1
                if is_border:
                    lim_chamfer = border_max_chamfer
                    lim_centroid = border_max_centroid
                    lim_cost = border_match_cost
                    max_dt = 1.0 if lost else None
                else:
                    lim_chamfer = max_chamfer
                    lim_centroid = max_centroid
                    lim_cost = match_cost
                    max_dt = None
                row_limit[r] = lim_cost
                cost[r, n_det + r] = lim_cost
                pf = tr.predict_feature(frame_idx, vel_scale=vel_scale, max_dt=max_dt)
                # Быстрый отсев по центроиду до расчёта Чамфера.
                cdist = np.hypot(
                    det_centroids[:, 0] - pf.centroid[0],
                    det_centroids[:, 1] - pf.centroid[1],
                )
                for c in np.nonzero(cdist <= lim_centroid)[0].tolist():
                    cval, chamfer, cent = _pair_cost_feat(
                        pf, det_feats[c], orient_weight=orient_weight
                    )
                    if vel_dir_weight > 0.0 and tr.hits > 1:
                        vnorm = float(np.hypot(tr.velocity[0], tr.velocity[1]))
                        dsp = det_feats[c].centroid - tr.feat.centroid
                        dnorm = float(np.hypot(dsp[0], dsp[1]))
                        if vnorm > 0.25 and dnorm > 0.25:
                            cos_dir = float(tr.velocity @ dsp) / (vnorm * dnorm)
                            cval += vel_dir_weight * (1.0 - max(-1.0, min(1.0, cos_dir)))
                    if chamfer <= lim_chamfer and cent <= lim_centroid:
                        if cval < lim_cost:
                            cost[r, c] = cval
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows.tolist(), cols.tolist()):
                if c >= n_det or cost[r, c] >= row_limit[r] * 0.999:
                    continue
                tid = active_ids[r]
                assignments[c] = tid
                tr = trajectories[tid]
                det = dets[c]
                new_feat = det_feats[c]
                dt = float(frame_idx - tr.last_frame)
                # Слитый экземпляр на пересечении (резкое удлинение): не
                # обновляем по нему положение/скорость, иначе трек уводит
                # на чужую ветвь. Держим последнюю надёжную форму.
                is_fused = (
                    fused_ratio > 0.0
                    and tr.feat.length > 0.0
                    and new_feat.length > tr.feat.length * fused_ratio + 2.0
                )
                if is_fused:
                    tr.last_frame = frame_idx
                    tr.hits += 1
                    tr.misses = 0
                else:
                    raw_vel = (new_feat.centroid - tr.feat.centroid) / max(dt, 1.0)
                    if motion_model == "kalman" and tr.hits > 1 and dt <= 2.0:
                        pred_c = tr.feat.centroid + tr.velocity * np.float32(dt * vel_scale)
                        resid = new_feat.centroid - pred_c
                        pos = pred_c + np.float32(ab_alpha) * resid
                        tr.velocity = (
                            tr.velocity + np.float32(ab_beta / max(dt, 1.0)) * resid
                        ).astype(np.float32)
                        new_feat = _shift_feature(new_feat, pos - new_feat.centroid)
                    elif tr.hits <= 1 or dt > 2.0:
                        tr.velocity = raw_vel.astype(np.float32)
                    else:
                        tr.velocity = (
                            vel_smooth * raw_vel + (1.0 - vel_smooth) * tr.velocity
                        ).astype(np.float32)
                    tr.feat = new_feat
                    tr.last_frame = frame_idx
                    tr.hits += 1
                    tr.misses = 0

        # Незанятые детекции — новые треки.
        for c, det in enumerate(dets):
            if c in assignments:
                det.track_id = assignments[c]
            else:
                tid = next_id
                next_id += 1
                det.track_id = tid
                trajectories[tid] = _Trajectory(
                    track_id=tid,
                    last_frame=frame_idx,
                    feat=det_feats[c],
                    velocity=np.zeros(2, dtype=np.float32),
                    hits=1,
                    misses=0,
                )
                active_ids.append(tid)
            det.frame = frame_idx
        out_frames.append(dets)

    if min_hits > 1:
        good = {tid for tid, tr in trajectories.items() if tr.hits >= min_hits}
        for fr in out_frames:
            fr[:] = [d for d in fr if d.track_id in good]
    return out_frames


def _track_velocity(entries: list[tuple[int, TrackInstance]], span: int = 3) -> np.ndarray:
    """Скорость (px/кадр) по последним кадрам траектории."""
    if len(entries) < 2:
        return np.zeros(2, dtype=np.float32)
    f_last, inst_last = entries[-1]
    f_first, inst_first = entries[-2]
    for f, inst in reversed(entries[:-1]):
        if f_last - f <= span:
            f_first, inst_first = f, inst
        else:
            break
    dt = max(f_last - f_first, 1)
    return ((inst_last.centroid - inst_first.centroid) / float(dt)).astype(np.float32)


def _track_start_velocity(entries: list[tuple[int, TrackInstance]]) -> np.ndarray:
    """Скорость (px/кадр) на первых кадрах траектории."""
    if len(entries) < 2:
        return np.zeros(2, dtype=np.float32)
    f_first, inst_first = entries[0]
    f_next, inst_next = entries[1]
    for f, inst in entries[1:]:
        if f > f_first:
            f_next, inst_next = f, inst
            break
    dt = max(f_next - f_first, 1)
    return ((inst_next.centroid - inst_first.centroid) / float(dt)).astype(np.float32)


def stitch_trajectories(
    frames_instances: list[list[TrackInstance]],
    max_gap: int = 10,
    max_centroid: float = 45.0,
    max_chamfer: float = 24.0,
    match_cost: float = 40.0,
    orient_weight: float = 2.5,
    vel_scale: float = 0.5,
    max_vel_shift: float = 40.0,
    min_vel_cos: float = 0.0,
) -> list[list[TrackInstance]]:
    """Склеивает траектории, которые описывают один и тот же филамент.

    Онлайн-трекер иногда завершает трек и заводит новый ID на следующем
    кадре (пропуск детекции, излом, пересечение), из-за чего на одном
    филаменте оказывается два ID. Здесь трек A, закончившийся в кадре
    ``fa``, и трек B, начавшийся в кадре ``fb`` (``1 <= fb - fa <=
    max_gap``), объединяются, если положение A, предсказанное по его
    скорости, совпадает с началом B по Чамферу, центроиду и ориентации.

    Функция меняет ``track_id`` экземпляров на месте и возвращает тот же
    список кадров.
    """
    tracks: dict[int, list[tuple[int, TrackInstance]]] = {}
    for t, frame in enumerate(frames_instances):
        for inst in frame:
            tracks.setdefault(int(inst.track_id), []).append((t, inst))
    if len(tracks) < 2:
        return frames_instances
    for entries in tracks.values():
        entries.sort(key=lambda pair: pair[0])

    while True:
        info: dict[int, tuple[int, int, _TrackFeature, _TrackFeature, np.ndarray, np.ndarray]] = {}
        for tid, entries in tracks.items():
            info[tid] = (
                entries[0][0],
                entries[-1][0],
                _make_feature(entries[0][1].points),
                _make_feature(entries[-1][1].points),
                _track_velocity(entries),
                _track_start_velocity(entries),
            )
        best: tuple[float, int, int] | None = None
        for a, (a_first, a_last, _a_feat0, a_feat1, a_vel, _a_vel0) in info.items():
            for b, (b_first, b_last, b_feat0, _b_feat1, _b_vel, b_vel0) in info.items():
                if b == a:
                    continue
                dt = b_first - a_last
                if dt < 1 or dt > max_gap:
                    continue
                if min_vel_cos > 0.0:
                    na = float(np.hypot(a_vel[0], a_vel[1]))
                    nb = float(np.hypot(b_vel0[0], b_vel0[1]))
                    if na >= 3.0 and nb >= 3.0:
                        cos = float(a_vel @ b_vel0) / (na * nb)
                        if cos < min_vel_cos:
                            continue
                shift = a_vel * (float(dt) * vel_scale)
                norm = float(np.hypot(shift[0], shift[1]))
                if norm > max_vel_shift:
                    shift = shift * (max_vel_shift / norm)
                pred = _shift_feature(a_feat1, shift)
                cost, chamfer, cent = _pair_cost_feat(pred, b_feat0, orient_weight=orient_weight)
                if chamfer > max_chamfer or cent > max_centroid or cost >= match_cost:
                    continue
                if best is None or cost < best[0]:
                    best = (cost, a, b)
        if best is None:
            break
        _, keep, drop = best
        for _t, inst in tracks[drop]:
            inst.track_id = keep
        tracks[keep].extend(tracks.pop(drop))
        tracks[keep].sort(key=lambda pair: pair[0])
    return frames_instances


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.hypot(a[0], a[1]))
    nb = float(np.hypot(b[0], b[1]))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(a @ b) / (na * nb)


def repair_crossing_swaps(
    frames_instances: list[list[TrackInstance]],
    max_gap: int = 10,
    max_sep: float = 45.0,
    vel_scale: float = 0.75,
    dir_weight: float = 10.0,
    min_gain: float = 12.0,
    min_speed: float = 0.5,
) -> list[list[TrackInstance]]:
    """Меняет хвосты траекторий, если при пересечении ID перепутались.

    После слияния двух филаментов в один экземпляр онлайн-трекер может
    продолжить один из треков по чужой ветви, а второй трек после разрыва
    приклеивается к оставшейся ветви. Функция ищет трек P с разрывом
    ``f1 -> f2`` (``1 < f2 - f1 <= max_gap``), который в эти кадры
    сопровождал трек Q (Q есть в ``f1``, ``f2`` и между ними) и после
    разрыва оба трека находятся рядом. Затем сравнивает текущую и
    перекрёстную привязку ветвей по предсказанию положения/ориентации и
    направлению скорости; если перекрёстная заметно лучше, меняет
    track_id хвостов от ``f2``. Функция меняет track_id на месте.
    """
    max_swaps = 64
    for _ in range(max_swaps):
        by_track: dict[int, list[tuple[int, TrackInstance]]] = {}
        for t, frame in enumerate(frames_instances):
            for inst in frame:
                by_track.setdefault(int(inst.track_id), []).append((t, inst))
        for entries in by_track.values():
            entries.sort(key=lambda pair: pair[0])

        best: tuple[float, int, int, int] | None = None
        for p_tid, ep in by_track.items():
            for k in range(len(ep) - 1):
                f1 = ep[k][0]
                f2 = ep[k + 1][0]
                if f2 - f1 < 2 or f2 - f1 > max_gap:
                    continue
                p_at = {t: inst for t, inst in ep}
                for q_tid, eq in by_track.items():
                    if q_tid == p_tid:
                        continue
                    q_at = {t: inst for t, inst in eq}
                    if f1 not in q_at or f2 not in q_at:
                        continue
                    # Q должен присутствовать в пропущенных кадрах P.
                    if not any(f1 < t < f2 for t, _ in eq):
                        continue
                    sep = float(np.hypot(*(p_at[f2].centroid - q_at[f2].centroid)))
                    if sep > max_sep:
                        continue
                    pre_p = [(t, inst) for t, inst in ep if t <= f1]
                    pre_q = [(t, inst) for t, inst in eq if t <= f1]
                    post_p = [(t, inst) for t, inst in ep if t >= f2]
                    post_q = [(t, inst) for t, inst in eq if t >= f2]
                    if (len(pre_p) < 2 or len(pre_q) < 2
                            or len(post_p) < 2 or len(post_q) < 2):
                        continue
                    vp = _track_velocity(pre_p, span=3)
                    vq = _track_velocity(pre_q, span=3)
                    # Направление ветви сразу после расхождения.
                    win_p = [(t, inst) for t, inst in post_p if t <= f2 + 3]
                    win_q = [(t, inst) for t, inst in post_q if t <= f2 + 3]
                    if len(win_p) < 2 or len(win_q) < 2:
                        continue
                    vp2 = _track_velocity(win_p, span=3)
                    vq2 = _track_velocity(win_q, span=3)
                    if (float(np.hypot(vp[0], vp[1])) < min_speed
                            or float(np.hypot(vq[0], vq[1])) < min_speed
                            or float(np.hypot(vp2[0], vp2[1])) < min_speed
                            or float(np.hypot(vq2[0], vq2[1])) < min_speed):
                        continue

                    f_p1 = _make_feature(pre_p[-1][1].points)
                    f_q1 = _make_feature(pre_q[-1][1].points)
                    f_p2 = _make_feature(post_p[0][1].points)
                    f_q2 = _make_feature(post_q[0][1].points)
                    dt = float(f2 - f1)
                    pred_p = _shift_feature(f_p1, vp * (dt * vel_scale))
                    pred_q = _shift_feature(f_q1, vq * (dt * vel_scale))
                    c_pp = _pair_cost_feat(pred_p, f_p2, orient_weight=2.5)[0]
                    c_pq = _pair_cost_feat(pred_p, f_q2, orient_weight=2.5)[0]
                    c_qp = _pair_cost_feat(pred_q, f_p2, orient_weight=2.5)[0]
                    c_qq = _pair_cost_feat(pred_q, f_q2, orient_weight=2.5)[0]
                    cur = c_pp + c_qq
                    cur += dir_weight * (
                        (1.0 - _cosine_similarity(vp, vp2))
                        + (1.0 - _cosine_similarity(vq, vq2))
                    )
                    swp = c_pq + c_qp
                    swp += dir_weight * (
                        (1.0 - _cosine_similarity(vp, vq2))
                        + (1.0 - _cosine_similarity(vq, vp2))
                    )
                    if swp + min_gain >= cur:
                        continue
                    gain = cur - swp
                    if best is None or gain > best[0]:
                        best = (gain, p_tid, q_tid, f2)
        if best is None:
            break
        _gain, p_tid, q_tid, f2 = best
        for t in range(f2, len(frames_instances)):
            for inst in frames_instances[t]:
                if inst.track_id == p_tid:
                    inst.track_id = q_tid
                elif inst.track_id == q_tid:
                    inst.track_id = p_tid
    return frames_instances


def interpolate_track_gaps(
    frames_instances: list[list[TrackInstance]],
    max_gap: int = 2,
) -> list[list[TrackInstance]]:
    """Заполняет короткие пропуски трека линейной интерполяцией положения.

    Если трек есть в кадрах f1 и f2 (1 <= f2-f1-1 <= max_gap), в пропущенные
    кадры добавляется экземпляр с тем же track_id, сдвинутый по линейной
    интерполяции центроида. Форма берётся с предыдущего надёжного кадра.
    """
    if max_gap <= 0 or not frames_instances:
        return frames_instances
    by_track: dict[int, list[tuple[int, TrackInstance]]] = {}
    for t, frame in enumerate(frames_instances):
        for inst in frame:
            by_track.setdefault(int(inst.track_id), []).append((t, inst))
    for tid, entries in by_track.items():
        entries.sort(key=lambda pair: pair[0])
        for k in range(len(entries) - 1):
            f1, i1 = entries[k]
            f2, i2 = entries[k + 1]
            gap = f2 - f1 - 1
            if gap < 1 or gap > max_gap:
                continue
            c1 = i1.centroid
            c2 = i2.centroid
            for t in range(f1 + 1, f2):
                if t < 0 or t >= len(frames_instances):
                    continue
                # не дублируем track_id в кадре
                if any(int(it.track_id) == tid for it in frames_instances[t]):
                    continue
                alpha = float(t - f1) / float(f2 - f1)
                c = c1 * (1.0 - alpha) + c2 * alpha
                pts = np.asarray(i1.points, dtype=np.float32) + (c - c1)[None, :]
                frames_instances[t].append(
                    TrackInstance(
                        track_id=tid,
                        points=pts,
                        score=0.5 * (i1.score + i2.score),
                        width=0.5 * (i1.width + i2.width),
                        frame=t,
                    )
                )
    return frames_instances


# ---------------------------------------------------------------------------
# GT-треки из tracks.csv в ZIP
# ---------------------------------------------------------------------------

def _find_member(names: list[str], basename: str) -> str | None:
    target = basename.lower()
    for name in names:
        if Path(name).name.lower() == target:
            return name
    return None


def load_tracks_from_zip(
    zip_path: str | Path,
    n_frames: int | None = None,
) -> list[list[TrackInstance]]:
    """Читает tracks.csv из ZIP и возвращает экземпляры по кадрам."""
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = [i.filename for i in zf.infolist() if not i.is_dir()]
            member = _find_member(names, "tracks.csv")
            if member is None:
                return []
            text = zf.read(member).decode("utf-8-sig", errors="replace")
    except Exception:  # noqa: BLE001
        return []
    rows = csv.DictReader(io.StringIO(text))
    grouped: dict[tuple[int, int], list[tuple[int, float, float]]] = {}
    widths: dict[int, float] = {}
    max_frame = -1
    for row in rows:
        try:
            tid = int(row["track_id"])
            fr = int(row["frame"])
            pi = int(row.get("point_index", 0) or 0)
            y = float(row["y"])
            x = float(row["x"])
            w = float(row.get("width", 3.0) or 3.0)
        except (KeyError, TypeError, ValueError):
            continue
        grouped.setdefault((fr, tid), []).append((pi, y, x))
        widths[tid] = w
        max_frame = max(max_frame, fr)
    total = (max_frame + 1) if n_frames is None else int(n_frames)
    out: list[list[TrackInstance]] = [[] for _ in range(max(total, 0))]
    for (fr, tid), pts in grouped.items():
        if fr < 0 or fr >= len(out):
            continue
        pts_sorted = sorted(pts, key=lambda t: t[0])
        arr = np.asarray([(y, x) for _, y, x in pts_sorted], dtype=np.float32)
        if len(arr) >= 1:
            out[fr].append(
                TrackInstance(
                    track_id=tid,
                    points=arr,
                    score=1.0,
                    width=float(widths.get(tid, 3.0)),
                    frame=fr,
                )
            )
    for fr in out:
        fr.sort(key=lambda it: it.track_id)
    return out


def write_tracks_csv(
    path: str | Path,
    frames_instances: list[list[TrackInstance]],
) -> None:
    """Сохраняет треки в формате FANT: track_id,frame,point_index,y,x,width."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["track_id", "frame", "point_index", "y", "x", "width"])
        for fr, instances in enumerate(frames_instances):
            for inst in sorted(instances, key=lambda it: it.track_id):
                for pi, (y, x) in enumerate(inst.points):
                    writer.writerow([
                        int(inst.track_id),
                        int(fr),
                        int(pi),
                        f"{float(y):.2f}",
                        f"{float(x):.2f}",
                        f"{float(inst.width):.1f}",
                    ])


def extract_tracks_from_probs(
    probs: np.ndarray,
    mask_thr: float = 0.6,
    center_thr: float = 0.65,
    center_low: float | None = 0.4,
    gate_radius: int = 2,
    min_length: float = 6.0,
    spur_length: float = 3.0,
    bridge_gap: float = 5.0,
    merge_length: float = 10.0,
    touch_gap: float = 0.0,
    max_chamfer: float = 24.0,
    max_centroid: float = 45.0,
    max_age: int = 2,
    min_hits: int = 1,
    smooth: bool = True,
    match_cost: float = 40.0,
    vel_scale: float = 0.5,
    border_margin: float = 26.0,
    border_memory: int = 8,
    border_match_cost: float = 34.0,
    stitch_gap: int = 10,
    stitch_cost: float = 40.0,
    stitch_chamfer: float = 24.0,
    stitch_min_cos: float = 0.5,
    vel_dir_weight: float = 3.0,
    fused_ratio: float = 0.0,
    motion_model: str = "const_vel",
    ab_alpha: float = 0.6,
    ab_beta: float = 0.3,
    interpolate_gap: int = 2,
    subpixel: bool = False,
    repair_swaps: bool = True,
) -> list[list[TrackInstance]]:
    """Полный конвейер: вероятности (T,2,H,W) -> треки по кадрам с ID."""
    prob_mask = np.asarray(probs[:, 0], dtype=np.float32)
    prob_center = np.asarray(probs[:, 1], dtype=np.float32)
    per_frame: list[list[TrackInstance]] = []
    for t in range(prob_center.shape[0]):
        per_frame.append(
            extract_frame_instances(
                prob_center[t],
                prob_mask=prob_mask[t],
                center_thr=center_thr,
                center_low=center_low,
                mask_thr=mask_thr,
                gate_radius=gate_radius,
                min_length=min_length,
                spur_length=spur_length,
                bridge_gap=bridge_gap,
                merge_length=merge_length,
                touch_gap=touch_gap,
                smooth=smooth,
                subpixel=subpixel,
            )
        )
    tracks = track_instances(
        per_frame,
        max_chamfer=max_chamfer,
        max_centroid=max_centroid,
        max_age=max_age,
        min_hits=min_hits,
        match_cost=match_cost,
        vel_scale=vel_scale,
        border_margin=border_margin,
        border_memory=border_memory,
        border_match_cost=border_match_cost,
        vel_dir_weight=vel_dir_weight,
        fused_ratio=fused_ratio,
        motion_model=motion_model,
        ab_alpha=ab_alpha,
        ab_beta=ab_beta,
    )
    # Офлайн-склейка: один филамент не должен получать два ID подряд.
    if stitch_gap > 0:
        tracks = stitch_trajectories(
            tracks,
            max_gap=stitch_gap,
            max_centroid=max_centroid,
            max_chamfer=stitch_chamfer,
            match_cost=stitch_cost,
            min_vel_cos=stitch_min_cos,
        )
        if repair_swaps:
            tracks = repair_crossing_swaps(tracks, max_gap=stitch_gap)
    if interpolate_gap > 0:
        tracks = interpolate_track_gaps(tracks, max_gap=interpolate_gap)
    # Повторная проверка обмена ветвей после интерполяции: заполненные
    # короткие пропуски уточняют скорости, и перекрёстная привязка может
    # стать выгоднее (иначе обмен пропускается до интерполяции).
    if repair_swaps and stitch_gap > 0:
        tracks = repair_crossing_swaps(tracks, max_gap=stitch_gap)
    return tracks


# ---------------------------------------------------------------------------
# Метрики трекинга (по GT tracks.csv)
# ---------------------------------------------------------------------------

def _nearest_distances(points_a: np.ndarray, points_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Для каждой точки a — расстояние до ближайшей b (и наоборот)."""
    a = np.asarray(points_a, dtype=np.float32)
    b = np.asarray(points_b, dtype=np.float32)
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)
    return np.sqrt(d2.min(axis=1)), np.sqrt(d2.min(axis=0))


def coverage_f1(pred: TrackInstance, gt: TrackInstance, tol: float = 2.5) -> tuple[float, float, float]:
    """Точность/полнота покрытия GT-линии предсказанной (в пределах tol px)."""
    if len(pred.points) == 0 or len(gt.points) == 0:
        return 0.0, 0.0, 0.0
    d_pred, d_gt = _nearest_distances(pred.points, gt.points)
    precision = float((d_pred <= tol).mean())
    recall = float((d_gt <= tol).mean())
    denom = precision + recall
    f1 = 0.0 if denom <= 1e-9 else 2.0 * precision * recall / denom
    return precision, recall, f1


def match_instances(
    preds: list[TrackInstance],
    gts: list[TrackInstance],
    tol: float = 2.5,
    match_threshold: float = 0.5,
) -> list[tuple[int, int, float]]:
    """Сопоставляет экземпляры кадра по покрытию (возвращает (pred_idx, gt_idx, f1))."""
    if not preds or not gts:
        return []
    n, m = len(preds), len(gts)
    pred_boxes = [
        (p.points.min(axis=0), p.points.max(axis=0)) for p in preds
    ]
    gt_boxes = [(g.points.min(axis=0), g.points.max(axis=0)) for g in gts]
    f1_mat = np.zeros((n, m), dtype=np.float32)
    for i, p in enumerate(preds):
        pmin, pmax = pred_boxes[i]
        for j, g in enumerate(gts):
            gmin, gmax = gt_boxes[j]
            if (
                pmax[0] + tol < gmin[0]
                or gmax[0] + tol < pmin[0]
                or pmax[1] + tol < gmin[1]
                or gmax[1] + tol < pmin[1]
            ):
                continue
            _, _, f1 = coverage_f1(p, g, tol=tol)
            f1_mat[i, j] = f1
    cost = -f1_mat.astype(np.float64)
    rows, cols = linear_sum_assignment(cost)
    matched: list[tuple[int, int, float]] = []
    for r, c in zip(rows.tolist(), cols.tolist()):
        f1 = float(f1_mat[r, c])
        if f1 >= match_threshold:
            matched.append((r, c, f1))
    return matched


def _crossing_gt_ids(
    gts: list[TrackInstance],
    cross_dist: float = 3.0,
) -> tuple[set[int], int]:
    """GT-экземпляры, участвующие в пересечении/касании, и число пар."""
    ids: set[int] = set()
    pairs = 0
    n = len(gts)
    if n < 2:
        return ids, 0
    boxes = [(g.points.min(axis=0), g.points.max(axis=0)) for g in gts]
    for i in range(n):
        a = gts[i].points
        amin, amax = boxes[i]
        for j in range(i + 1, n):
            bmin, bmax = boxes[j]
            # Быстрый отсев по bounding box с запасом cross_dist.
            if (
                amax[0] + cross_dist < bmin[0]
                or bmax[0] + cross_dist < amin[0]
                or amax[1] + cross_dist < bmin[1]
                or bmax[1] + cross_dist < amin[1]
            ):
                continue
            b = gts[j].points
            # Прореживание до ~80 точек достаточно при шаге GT ~1 px.
            aa = a[np.linspace(0, len(a) - 1, min(len(a), 80)).astype(np.int32)]
            bb = b[np.linspace(0, len(b) - 1, min(len(b), 80)).astype(np.int32)]
            d2 = ((aa[:, None, :] - bb[None, :, :]) ** 2).sum(axis=2)
            if float(d2.min()) <= cross_dist * cross_dist:
                pairs += 1
                ids.add(int(gts[i].track_id))
                ids.add(int(gts[j].track_id))
    return ids, pairs


def evaluate_tracking(
    pred_frames: list[list[TrackInstance]],
    gt_frames: list[list[TrackInstance]],
    tol: float = 2.5,
    match_threshold: float = 0.5,
    cross_dist: float = 3.0,
) -> dict[str, float]:
    """Считает MOTA/IDF1/IDSW/фрагментацию и метрики на пересечениях."""
    n_frames = max(len(pred_frames), len(gt_frames))
    total_gt = 0
    total_pred = 0
    total_tp = 0
    sum_f1 = 0.0
    matches_by_frame: list[list[tuple[int, int, float]]] = []
    gt_ids: set[int] = set()
    pred_ids: set[int] = set()

    for t in range(n_frames):
        preds = pred_frames[t] if t < len(pred_frames) else []
        gts = gt_frames[t] if t < len(gt_frames) else []
        m = match_instances(preds, gts, tol=tol, match_threshold=match_threshold)
        matches_by_frame.append(m)
        total_gt += len(gts)
        total_pred += len(preds)
        total_tp += len(m)
        sum_f1 += sum(f1 for _, _, f1 in m)
        gt_ids.update(int(g.track_id) for g in gts)
        pred_ids.update(int(p.track_id) for p in preds)

    # MOTA, IDSW, фрагментация.
    fp = total_pred - total_tp
    fn = total_gt - total_tp
    idsw = 0
    fragmentation = 0
    last_pred_for_gt: dict[int, int] = {}
    ever_matched: set[int] = set()
    pending_gap: set[int] = set()
    for t in range(n_frames):
        preds = pred_frames[t] if t < len(pred_frames) else []
        gts = gt_frames[t] if t < len(gt_frames) else []
        gt_by_idx = {j: int(g.track_id) for j, g in enumerate(gts)}
        matched_gt_ids: set[int] = set()
        for r, c, _f1 in matches_by_frame[t]:
            gid = gt_by_idx[c]
            pid = int(preds[r].track_id)
            matched_gt_ids.add(gid)
            if gid in last_pred_for_gt and last_pred_for_gt[gid] != pid:
                idsw += 1
            if gid in pending_gap and gid in ever_matched:
                fragmentation += 1
            pending_gap.discard(gid)
            ever_matched.add(gid)
            last_pred_for_gt[gid] = pid
        for gid in gt_by_idx.values():
            if gid not in matched_gt_ids and gid in ever_matched:
                pending_gap.add(gid)
    mota_denom = total_gt if total_gt > 0 else 1
    mota = 1.0 - (fp + fn + idsw) / mota_denom
    precision = total_tp / total_pred if total_pred > 0 else 0.0
    recall = total_tp / total_gt if total_gt > 0 else 0.0
    det_f1 = 0.0 if precision + recall <= 1e-9 else 2.0 * precision * recall / (precision + recall)

    # Глобальное назначение GT ID <-> pred ID по числу совпавших кадров.
    gt_list = sorted(gt_ids)
    pred_list = sorted(pred_ids)
    gt_to_pred: dict[int, int] = {}
    idtp = 0
    if gt_list and pred_list:
        gi = {gid: i for i, gid in enumerate(gt_list)}
        pi = {pid: i for i, pid in enumerate(pred_list)}
        counts = np.zeros((len(gt_list), len(pred_list)), dtype=np.float64)
        for t in range(n_frames):
            preds = pred_frames[t] if t < len(pred_frames) else []
            gts = gt_frames[t] if t < len(gt_frames) else []
            for r, c, _f1 in matches_by_frame[t]:
                counts[gi[int(gts[c].track_id)], pi[int(preds[r].track_id)]] += 1.0
        rows, cols = linear_sum_assignment(-counts)
        for r, c in zip(rows.tolist(), cols.tolist()):
            if counts[r, c] > 0:
                gt_to_pred[gt_list[r]] = pred_list[c]
                idtp += int(counts[r, c])
    id_denom = total_gt + total_pred
    idf1 = 0.0 if id_denom == 0 else 2.0 * idtp / id_denom
    idp = idtp / total_pred if total_pred > 0 else 0.0
    idr = idtp / total_gt if total_gt > 0 else 0.0

    # Метрики на пересечениях GT-филаментов.
    cross_pairs_total = 0
    cross_gt_total = 0
    cross_tp = 0
    cross_id_correct = 0
    for t in range(n_frames):
        gts = gt_frames[t] if t < len(gt_frames) else []
        preds = pred_frames[t] if t < len(pred_frames) else []
        cross_ids, pairs = _crossing_gt_ids(gts, cross_dist=cross_dist)
        cross_pairs_total += pairs
        cross_gt_total += len(cross_ids)
        if not cross_ids:
            continue
        for r, c, _f1 in matches_by_frame[t]:
            gid = int(gts[c].track_id)
            if gid in cross_ids:
                cross_tp += 1
                if gt_to_pred.get(gid) == int(preds[r].track_id):
                    cross_id_correct += 1
    cross_recall = cross_tp / cross_gt_total if cross_gt_total > 0 else 0.0
    cross_id_consistency = (
        cross_id_correct / cross_gt_total if cross_gt_total > 0 else 0.0
    )

    return {
        "gt_instances": float(total_gt),
        "pred_instances": float(total_pred),
        "tp": float(total_tp),
        "fp": float(fp),
        "fn": float(fn),
        "instance_precision": float(precision),
        "instance_recall": float(recall),
        "instance_f1": float(det_f1),
        "mean_matched_f1": float(sum_f1 / total_tp) if total_tp else 0.0,
        "mota": float(mota),
        "idf1": float(idf1),
        "idp": float(idp),
        "idr": float(idr),
        "idtp": float(idtp),
        "idsw": float(idsw),
        "fragmentation": float(fragmentation),
        "n_gt_tracks": float(len(gt_ids)),
        "n_pred_tracks": float(len(pred_ids)),
        "crossing_pairs": float(cross_pairs_total),
        "crossing_gt_instances": float(cross_gt_total),
        "crossing_tp": float(cross_tp),
        "crossing_recall": float(cross_recall),
        "crossing_id_consistency": float(cross_id_consistency),
    }


# ---------------------------------------------------------------------------
# Визуализация треков и ID (Pillow)
# ---------------------------------------------------------------------------

_TRACK_FONT_CACHE: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def get_track_font(size: int = 14):
    if size in _TRACK_FONT_CACHE:
        return _TRACK_FONT_CACHE[size]
    candidates = [
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/segoeuib.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/DejaVuSans-Bold.ttf"),
        Path("C:/Windows/Fonts/DejaVuSans.ttf"),
    ]
    font = None
    for path in candidates:
        if path.is_file():
            try:
                font = ImageFont.truetype(str(path), int(size))
                break
            except OSError:
                pass
    if font is None:
        font = ImageFont.load_default()
    _TRACK_FONT_CACHE[size] = font
    return font


def track_color(track_id: int) -> tuple[int, int, int]:
    """Устойчивый яркий цвет, разный для соседних ID (золотое сечение)."""
    hue = ((int(track_id) * 0.618033988749895) + 0.11) % 1.0
    sat = 0.82 if int(track_id) % 3 else 0.68
    val = 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
    # Поднимаем минимальную яркость, чтобы цвета читались на тёмном фоне.
    rgb = [int(round(c * 255)) for c in (r, g, b)]
    mx, mn = max(rgb), min(rgb)
    if mx - mn < 90:
        boost = (90 - (mx - mn)) // 2
        rgb = [min(255, c + boost) for c in rgb]
    return int(rgb[0]), int(rgb[1]), int(rgb[2])


def _boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 2) -> bool:
    return not (
        a[2] + pad <= b[0]
        or b[2] + pad <= a[0]
        or a[3] + pad <= b[1]
        or b[3] + pad <= a[1]
    )


def draw_tracks_overlay(
    rgb: np.ndarray,
    instances: list[TrackInstance],
    show_labels: bool = True,
    line_width: int = 2,
    font_size: int = 14,
    dim_background: float = 0.0,
    label_prefix: str = "ID",
    labels: dict[int, str] | None = None,
    label_all: bool = True,
    trail_frames: list[list[TrackInstance]] | None = None,
    trail_max_len: int = 0,
    trail_width: int = 2,
    show_trails: bool = True,
    show_trail_skeletons: bool = True,
) -> np.ndarray:
    """Рисует цветные полилинии треков и подписи ID поверх RGB-кадра.

    Если передан ``trail_frames`` (предыдущие кадры с экземплярами), перед
    текущими линиями рисуется полная дорожка движения: полупрозрачные
    скелеты трека в прошлых кадрах и траектория его центроида от старых
    кадров к текущему (старое — бледнее, свежее — ярче). ``trail_max_len``
    > 0 ограничивает длину истории кадрами, 0 — вся переданная история.
    """
    base = np.asarray(rgb, dtype=np.uint8)
    if dim_background > 0:
        base = np.clip(base.astype(np.float32) * (1.0 - float(dim_background)), 0, 255).astype(np.uint8)
    img = Image.fromarray(base).convert("RGB")
    draw = ImageDraw.Draw(img)
    width_img, height_img = img.size
    if not instances:
        return np.asarray(img)

    ordered = sorted(instances, key=lambda it: int(it.track_id))

    # Полная дорожка движения: скелеты трека в прошлых кадрах + путь центроида.
    if show_trails and trail_frames:
        frames_used = list(trail_frames)
        if trail_max_len > 0:
            frames_used = frames_used[-int(trail_max_len):]
        trails: dict[int, list[np.ndarray]] = {}
        for frame in frames_used:
            for tr in frame:
                if len(tr.points) > 0:
                    trails.setdefault(int(tr.track_id), []).append(tr.centroid)
        for inst in ordered:
            if len(inst.points) > 0:
                trails.setdefault(int(inst.track_id), []).append(inst.centroid)
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        drew = False

        # Бледные скелеты прошлых положений — видно, какую область заметал филамент.
        if show_trail_skeletons and frames_used:
            n_frames = len(frames_used)
            for fi, frame in enumerate(frames_used):
                frac = (fi + 1) / float(n_frames + 1)  # 0 — самый старый кадр
                alpha = int(14 + 70 * frac)
                for inst in frame:
                    if len(inst.points) < 2:
                        continue
                    r, g, b = track_color(int(inst.track_id))
                    pts = [(float(x), float(y)) for y, x in inst.points]
                    odraw.line(pts, fill=(r, g, b, alpha), width=1)

        for tid, cps in trails.items():
            if len(cps) < 2:
                continue
            drew = True
            r, g, b = track_color(tid)
            n = len(cps)
            for k in range(1, n):
                frac = k / (n - 1)  # 0 — старый кадр, 1 — текущий
                alpha = int(110 + 145 * frac)
                p0 = (float(cps[k - 1][1]), float(cps[k - 1][0]))
                p1 = (float(cps[k][1]), float(cps[k][0]))
                odraw.line([p0, p1], fill=(r, g, b, alpha), width=trail_width + 1)
            for k in range(n):
                frac = k / max(1, n - 1)
                radius = 2.0 + 1.5 * frac
                x, y = float(cps[k][1]), float(cps[k][0])
                odraw.ellipse(
                    [x - radius, y - radius, x + radius, y + radius],
                    fill=(r, g, b, int(140 + 115 * frac)),
                )
        if show_trail_skeletons and frames_used:
            drew = True
        if drew:
            img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
            draw = ImageDraw.Draw(img)

    # Сначала тёмная обводка всех линий, затем цветные линии — так лучше
    # читаются пересечения, где поверх одной линии проходит другая.
    for inst in ordered:
        if len(inst.points) < 2:
            continue
        pts = [(float(x), float(y)) for y, x in inst.points]
        draw.line(pts, fill=(0, 0, 0), width=line_width + 2, joint="curve")
    for inst in ordered:
        if len(inst.points) < 2:
            continue
        color = track_color(inst.track_id)
        pts = [(float(x), float(y)) for y, x in inst.points]
        draw.line(pts, fill=color, width=line_width, joint="curve")
        # Концы филаментов — маленькие маркеры, чтобы была видна топология.
        for px, py in (pts[0], pts[-1]):
            draw.ellipse(
                [px - line_width, py - line_width, px + line_width, py + line_width],
                fill=color, outline=(0, 0, 0),
            )

    if not show_labels:
        return np.asarray(img)

    font = get_track_font(font_size)
    occupied: list[tuple[int, int, int, int]] = []
    # Для плотных кадров подписи ставим только у части треков, если не all.
    label_items = ordered if label_all else ordered[:40]
    for inst in label_items:
        if len(inst.points) == 0:
            continue
        tid = int(inst.track_id)
        color = track_color(tid)
        text = labels.get(tid, f"{label_prefix} {tid}") if labels else f"{label_prefix} {tid}"
        try:
            tb = draw.textbbox((0, 0), text, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
        except Exception:  # noqa: BLE001
            tw, th = 8 * len(text), font_size
        pad_x, pad_y = 4, 2
        box_w, box_h = tw + 2 * pad_x, th + 2 * pad_y + 1
        pts = inst.points.astype(np.float32)
        # Несколько точек-кандидатов вдоль линии + смещение по нормали.
        fractions = (0.5, 0.35, 0.65, 0.2, 0.8)
        indices = [min(len(pts) - 1, max(0, int(round(f * (len(pts) - 1))))) for f in fractions]
        placed = False
        for idx in indices:
            anchor = pts[idx]
            if len(pts) >= 2:
                a = pts[max(0, idx - 2)]
                b = pts[min(len(pts) - 1, idx + 2)]
                tangent = b - a
            else:
                tangent = np.array([1.0, 0.0], dtype=np.float32)
            norm = float(np.hypot(tangent[0], tangent[1]))
            if norm < 1e-6:
                normal = np.array([0.0, 1.0], dtype=np.float32)
            else:
                tangent = tangent / norm
                normal = np.array([-tangent[1], tangent[0]], dtype=np.float32)
            for sign in (1, -1):
                offset = normal * (sign * (font_size * 0.75 + 5.0))
                cx = float(anchor[1] + offset[1])  # x = column
                cy = float(anchor[0] + offset[0])  # y = row
                x0 = int(round(cx - box_w / 2.0))
                y0 = int(round(cy - box_h / 2.0))
                x0 = max(0, min(width_img - box_w, x0))
                y0 = max(0, min(height_img - box_h, y0))
                box = (x0, y0, x0 + box_w, y0 + box_h)
                if not any(_boxes_overlap(box, ob, pad=2) for ob in occupied):
                    draw.rounded_rectangle(
                        box, radius=3, fill=(10, 10, 14), outline=color, width=2
                    )
                    draw.text(
                        (x0 + pad_x, y0 + pad_y - 1),
                        text, font=font, fill=(255, 255, 255),
                    )
                    occupied.append(box)
                    placed = True
                    break
            if placed:
                break
        if not placed:
            # Все кандидаты заняты — ставим у середины с минимальным перекрытием.
            anchor = pts[len(pts) // 2]
            x0 = max(0, min(width_img - box_w, int(round(float(anchor[1]) - box_w / 2))))
            y0 = max(0, min(height_img - box_h, int(round(float(anchor[0]) - font_size - 3))))
            box = (x0, y0, x0 + box_w, y0 + box_h)
            draw.rounded_rectangle(box, radius=3, fill=(10, 10, 14), outline=color, width=2)
            draw.text((x0 + pad_x, y0 + pad_y - 1), text, font=font, fill=(255, 255, 255))
            occupied.append(box)
    return np.asarray(img)
