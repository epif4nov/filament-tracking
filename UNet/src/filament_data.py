#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Чтение последовательностей filament-synth прямо из ZIP-архивов и dataset.

Архив ожидается в формате FANT:
    S0001.zip
      S0001/stack.tif        # 16-битная последовательность кадров
      S0001/mask.tif         # маска филаментов (0/1)
      S0001/centerline.tif   # центральные линии (0/1), необязательно
      S0001/annotation.json  # плотность, SNR, seed, число кадров

Распаковывать архивы не нужно. Dataset группирует клипы по последовательностям
и кеширует последние загруженные последовательности в LRU-кеше.
"""

from __future__ import annotations

import io
import json
import math
import random
import zipfile
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Чтение TIFF из байтов
# ---------------------------------------------------------------------------

def _read_with_pillow_bytes(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        n_frames = int(getattr(im, "n_frames", 1))
        pages: list[np.ndarray] = []
        for i in range(n_frames):
            im.seek(i)
            im.load()
            page = im.convert("RGB") if im.mode in ("P", "PA", "RGBA", "CMYK") else im
            arr = np.array(page)
            if arr.ndim == 3 and arr.shape[2] == 1:
                arr = arr[..., 0]
            if arr.ndim != 2:
                raise ValueError(f"Ожидается grayscale TIFF, получена форма {arr.shape}")
            pages.append(arr)
        return np.stack(pages, axis=0)


def _read_with_tifffile_bytes(data: bytes) -> np.ndarray:
    import tifffile  # необязательная зависимость

    with tifffile.TiffFile(io.BytesIO(data)) as tif:
        pages = [np.asarray(page.asarray(), dtype=None) for page in tif.pages]
        if not pages:
            raise RuntimeError("TIFF не содержит страниц")
        return np.stack(pages, axis=0)


def read_tiff_bytes(data: bytes) -> np.ndarray:
    """Читает многостраничный grayscale TIFF из bytes в массив (T, H, W)."""
    try:
        return _read_with_pillow_bytes(data)
    except Exception as exc:  # noqa: BLE001 - пробуем tifffile
        pillow_error = exc
    try:
        return _read_with_tifffile_bytes(data)
    except ImportError as exc:
        raise RuntimeError(
            "Pillow не смог прочитать TIFF: "
            f"{pillow_error}. Установите tifffile: pip install tifffile"
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Не удалось прочитать TIFF: Pillow: {pillow_error}; tifffile: {exc}"
        ) from exc


def _to_stack(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return arr[None, :, :]
    if arr.ndim == 3:
        return arr
    raise ValueError(f"Неожиданная форма TIFF: {arr.shape}")


def read_sequence_from_zip(
    seq: "SequenceInfo",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Читает stack/mask/centerline одной последовательности из ZIP.

    Возвращает:
        frames: (T, H, W) в исходном типе (обычно uint16);
        masks:  (T, H, W) uint8, значения 0/1;
        centers:(T, H, W) uint8, значения 0/1.
    """
    with zipfile.ZipFile(seq.zip_path, "r") as zf:
        frames = _to_stack(read_tiff_bytes(zf.read(seq.stack_member)))
        masks = _to_stack(read_tiff_bytes(zf.read(seq.mask_member)))
        if seq.centerline_member:
            centers = _to_stack(read_tiff_bytes(zf.read(seq.centerline_member)))
        else:
            centers = np.zeros_like(masks)

    if frames.shape != masks.shape or frames.shape != centers.shape:
        raise ValueError(
            f"{seq.seq_id}: несовпадение форм stack {frames.shape}, "
            f"mask {masks.shape}, centerline {centers.shape}"
        )
    return (
        frames,
        (masks > 0).astype(np.uint8),
        (centers > 0).astype(np.uint8),
    )


# ---------------------------------------------------------------------------
# Информация о последовательностях и разбиение на train/val/test
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SequenceInfo:
    seq_id: str
    zip_path: str
    stack_member: str
    mask_member: str
    centerline_member: str | None
    density: float
    snr: float
    seed: int
    n_frames: int


def _find_member(names: list[str], basename: str) -> str | None:
    target = basename.lower()
    for name in names:
        if Path(name).name.lower() == target:
            return name
    return None


def discover_sequences(data_dir: str | Path) -> list[SequenceInfo]:
    """Находит ZIP-архивы и читает метаданные из annotation.json."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Каталог с ZIP-архивами не найден: {data_dir}")

    zip_paths = sorted(data_dir.glob("*.zip"))
    if not zip_paths:
        raise FileNotFoundError(f"В каталоге {data_dir} нет ZIP-архивов")

    sequences: list[SequenceInfo] = []
    errors: list[str] = []

    for zip_path in zip_paths:
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                names = [info.filename for info in zf.infolist() if not info.is_dir()]
                ann_member = _find_member(names, "annotation.json")
                stack_member = _find_member(names, "stack.tif")
                mask_member = _find_member(names, "mask.tif")
                center_member = _find_member(names, "centerline.tif")
                if ann_member is None or stack_member is None or mask_member is None:
                    raise ValueError(
                        "нужны annotation.json, stack.tif и mask.tif"
                    )
                ann = json.loads(zf.read(ann_member).decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{zip_path.name}: {exc}")
            continue

        synth = ann.get("synthetic") or {}
        cfg = synth.get("config") or {}
        density = float((cfg.get("filaments") or {}).get("density", 0.0))
        snr = float((cfg.get("image") or {}).get("snr", 0.0))
        seed = int(synth.get("seed", cfg.get("seed", 0)))
        seq_id = str(ann.get("sequence_id") or zip_path.stem)
        n_frames = int(ann.get("n_frames", 0))
        sequences.append(
            SequenceInfo(
                seq_id=seq_id,
                zip_path=str(zip_path),
                stack_member=stack_member,
                mask_member=mask_member,
                centerline_member=center_member,
                density=density,
                snr=snr,
                seed=seed,
                n_frames=n_frames,
            )
        )

    if errors:
        print("Предупреждения при чтении ZIP:")
        for message in errors:
            print("  -", message)

    if not sequences:
        raise RuntimeError("Не найдено ни одной корректной последовательности в ZIP")
    return sequences


def _pick_evenly(rng: random.Random, indices: list[int], count: int) -> list[int]:
    """Выбирает count индексов, равномерно распределённых по отсортированному списку."""
    if count <= 0 or not indices:
        return []
    total = len(indices)
    count = min(count, total)
    chosen: list[int] = []
    for k in range(count):
        lo = (k * total) // count
        hi = ((k + 1) * total) // count
        hi = max(hi, lo + 1)
        pos = rng.randrange(lo, min(hi, total))
        chosen.append(indices[pos])
    return chosen


def make_splits(
    sequences: list[SequenceInfo],
    split_seed: int = 42,
    val_ratio: float = 0.125,
    test_ratio: float = 0.125,
) -> dict[str, list[SequenceInfo]]:
    """Стратифицированное по плотности и SNR разбиение целых последовательностей.

    Внутри каждой плотности последовательности сортируются по SNR, после чего
    val/test выбираются равномерно по всему диапазону SNR. Кадры одной
    последовательности никогда не попадают в разные части выборки.
    """
    rng = random.Random(split_seed)
    by_density: dict[float, list[SequenceInfo]] = defaultdict(list)
    for seq in sequences:
        by_density[seq.density].append(seq)

    result: dict[str, list[SequenceInfo]] = {"train": [], "val": [], "test": []}

    for density in sorted(by_density):
        group = sorted(
            by_density[density], key=lambda s: (s.snr, s.seed, s.seq_id)
        )
        n = len(group)
        n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
        n_test = max(1, int(round(n * test_ratio))) if n >= 3 else 0
        n_val = min(n_val, max(0, n - 1))
        n_test = min(n_test, max(0, n - 1 - n_val))

        all_indices = list(range(n))
        val_idx = _pick_evenly(rng, all_indices, n_val)
        val_set = set(val_idx)
        remaining = [i for i in all_indices if i not in val_set]
        test_idx = _pick_evenly(rng, remaining, n_test)
        test_set = set(test_idx)
        train_idx = [i for i in remaining if i not in test_set]

        result["train"].extend(group[i] for i in train_idx)
        result["val"].extend(group[i] for i in val_idx)
        result["test"].extend(group[i] for i in test_idx)

    for split_name in result:
        result[split_name].sort(key=lambda s: s.seq_id)

    train_ids = {s.seq_id for s in result["train"]}
    val_ids = {s.seq_id for s in result["val"]}
    test_ids = {s.seq_id for s in result["test"]}
    if (train_ids & val_ids) or (train_ids & test_ids) or (val_ids & test_ids):
        raise RuntimeError("Ошибка разбиения: пересечение последовательностей между split")
    if not result["train"] or not result["val"]:
        raise RuntimeError("Разбиение должно содержать непустые train и val")
    return result



def make_kfold_splits(
    sequences: list[SequenceInfo],
    n_folds: int = 5,
    fold: int = 0,
    split_seed: int = 42,
) -> dict[str, list[SequenceInfo]]:
    """K-fold разбиение по целым последовательностям (стратифицировано по плотности).

    Возвращает dict с ключами train/val/test (test пустой: для кросс-валидации
    используется только train+val, тестовая выборка остаётся нетронутой).
    """
    if n_folds < 2:
        raise ValueError("n_folds должен быть >= 2")
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold должен быть в [0, {n_folds})")
    # K-fold строится только по train+val исходного split; test-последовательности
    # в кросс-валидации не участвуют (их нельзя использовать для обучения/подбора).
    base = make_splits(sequences, split_seed=split_seed)
    pool = list(base["train"]) + list(base["val"])
    test_seqs = list(base["test"])
    rng = random.Random(split_seed + 1009)
    by_density: dict[float, list[SequenceInfo]] = defaultdict(list)
    for seq in pool:
        by_density[seq.density].append(seq)
    folds: list[list[SequenceInfo]] = [[] for _ in range(n_folds)]
    offset = 0
    for density in sorted(by_density):
        group = sorted(by_density[density], key=lambda s: (s.snr, s.seed, s.seq_id))
        rng.shuffle(group)
        for i, seq in enumerate(group):
            folds[(i + offset) % n_folds].append(seq)
        offset += len(group)
    for fl in folds:
        fl.sort(key=lambda s: s.seq_id)
    val = folds[fold]
    train = [s for k, fl in enumerate(folds) if k != fold for s in fl]
    train.sort(key=lambda s: s.seq_id)
    if not train or not val:
        raise RuntimeError("K-fold разбиение должно содержать непустые train и val")
    return {"train": train, "val": val, "test": test_seqs}

def split_to_json(splits: dict[str, list[SequenceInfo]], split_seed: int) -> dict:
    def serialize(seq: SequenceInfo) -> dict:
        return {
            "seq_id": seq.seq_id,
            "zip": Path(seq.zip_path).name,
            "density": seq.density,
            "snr": seq.snr,
            "seed": seq.seed,
            "n_frames": seq.n_frames,
        }

    return {
        "split_seed": split_seed,
        "split_unit": "sequence",
        **{name: [serialize(seq) for seq in seqs] for name, seqs in splits.items()},
    }


def print_split_summary(splits: dict[str, list[SequenceInfo]]) -> None:
    for name in ("train", "val", "test"):
        seqs = splits.get(name, [])
        densities = sorted({s.density for s in seqs})
        print(f"{name:5s}: {len(seqs):3d} последовательностей, плотности {densities}")
    print("  train:", ", ".join(s.seq_id for s in splits["train"]))
    print("  val:  ", ", ".join(s.seq_id for s in splits["val"]))
    print("  test: ", ", ".join(s.seq_id for s in splits["test"]),
          "(не используется при обучении)")


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def _box_sum_2d(arr: np.ndarray, k: int = 5) -> np.ndarray:
    """Сумма в окне k x k без scipy (через интегральное изображение)."""
    pad = k // 2
    a = np.pad(arr.astype(np.float32), ((pad, pad), (pad, pad)), mode="constant")
    ii = np.zeros((a.shape[0] + 1, a.shape[1] + 1), dtype=np.float64)
    ii[1:, 1:] = a.cumsum(0).cumsum(1)
    h, w = arr.shape
    y0 = np.arange(h)
    x0 = np.arange(w)
    y1 = y0 + k
    x1 = x0 + k
    total = (
        ii[np.ix_(y1, x1)]
        - ii[np.ix_(y0, x1)]
        - ii[np.ix_(y1, x0)]
        + ii[np.ix_(y0, x0)]
    )
    return total.astype(np.float32)


def _sequence_difficulty(masks: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Оценка «сложности» кадра для hard-example mining.

    Учитывает число пикселей центральной линии и локальную плотность
    (пересечения/близкие филаменты), а также площадь маски.
    """
    n = centers.shape[0]
    diff = np.zeros(n, dtype=np.float32)
    for t in range(n):
        c = (centers[t] > 0).astype(np.float32)
        m = (masks[t] > 0).astype(np.float32)
        csum = float(c.sum())
        crowd = _box_sum_2d(c, 5)
        dense = float(((crowd >= 3.0) & (c > 0)).sum())
        dense_ratio = dense / (csum + 1.0)
        diff[t] = csum * (1.0 + 4.0 * dense_ratio) + 0.1 * float(m.sum())
    return diff


def _affine_warp_stack(
    stack: np.ndarray,
    angle_deg: float,
    scale: float,
    tx: float,
    ty: float,
    nearest: bool,
) -> np.ndarray:
    """Аффинное преобразование (поворот/масштаб/сдвиг) стека (T, H, W)."""
    t, h, w = stack.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij"
    )
    dy = yy - cy - ty
    dx = xx - cx - tx
    rad = math.radians(angle_deg)
    c, sn = math.cos(rad), math.sin(rad)
    # inverse transform: output -> input
    iy = (c * dy + sn * dx) / scale + cy
    ix = (-sn * dy + c * dx) / scale + cx
    valid = (iy >= 0) & (iy <= h - 1) & (ix >= 0) & (ix <= w - 1)
    if nearest:
        iy_i = np.clip(np.rint(iy).astype(np.int32), 0, h - 1)
        ix_i = np.clip(np.rint(ix).astype(np.int32), 0, w - 1)
        out = stack[:, iy_i, ix_i]
        out = np.where(valid[None, :, :], out, 0.0)
        return out.astype(np.float32)
    iy0 = np.clip(np.floor(iy).astype(np.int32), 0, h - 1)
    ix0 = np.clip(np.floor(ix).astype(np.int32), 0, w - 1)
    iy1 = np.clip(iy0 + 1, 0, h - 1)
    ix1 = np.clip(ix0 + 1, 0, w - 1)
    wy = np.clip(iy - iy0, 0.0, 1.0)[None, :, :]
    wx = np.clip(ix - ix0, 0.0, 1.0)[None, :, :]
    v00 = stack[:, iy0, ix0]
    v01 = stack[:, iy0, ix1]
    v10 = stack[:, iy1, ix0]
    v11 = stack[:, iy1, ix1]
    out = (
        v00 * (1 - wy) * (1 - wx)
        + v01 * (1 - wy) * wx
        + v10 * wy * (1 - wx)
        + v11 * wy * wx
    )
    out = np.where(valid[None, :, :], out, 0.0)
    return out.astype(np.float32)


def _box_blur_stack(stack: np.ndarray, radius: int = 1) -> np.ndarray:
    out = stack.astype(np.float32)
    for _ in range(max(1, radius)):
        pad = np.pad(out, ((0, 0), (1, 1), (1, 1)), mode="edge")
        acc = np.zeros_like(out)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                acc += pad[:, dy:dy + out.shape[1], dx:dx + out.shape[2]]
        out = acc / 9.0
    return out


def _strong_augment(
    image_stack: np.ndarray,
    mask_stack: np.ndarray,
    center_stack: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Микроскопические аугментации: аффинные, blur, Poisson, фон."""
    if rng.random() < 0.6:
        angle = float(rng.uniform(-25.0, 25.0))
        scale = float(rng.uniform(0.90, 1.10))
        tx = float(rng.uniform(-14.0, 14.0))
        ty = float(rng.uniform(-14.0, 14.0))
        image_stack = _affine_warp_stack(image_stack, angle, scale, tx, ty, nearest=False)
        mask_stack = _affine_warp_stack(mask_stack, angle, scale, tx, ty, nearest=True)
        center_stack = _affine_warp_stack(center_stack, angle, scale, tx, ty, nearest=True)
        mask_stack = (mask_stack > 0.5).astype(np.float32)
        center_stack = (center_stack > 0.5).astype(np.float32)

    if rng.random() < 0.35:
        radius = int(rng.integers(1, 3))
        blurred = _box_blur_stack(image_stack, radius=radius)
        alpha = float(rng.uniform(0.25, 0.75))
        image_stack = (1.0 - alpha) * image_stack + alpha * blurred

    if rng.random() < 0.30:
        # Неравномерная засветка/фон.
        h, w = image_stack.shape[1:]
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        a = float(rng.uniform(-0.18, 0.18))
        b = float(rng.uniform(-0.18, 0.18))
        field = 1.0 + a * xx + b * yy
        offset = float(rng.uniform(-0.04, 0.06))
        image_stack = np.clip(image_stack * field[None] + offset, 0.0, 1.0)

    if rng.random() < 0.35:
        # Пуассоновский шум (приближение нормальным с дисперсией сигнала).
        gain = float(rng.uniform(40.0, 300.0))
        counts = np.clip(image_stack, 0.0, 1.0) * gain
        noisy = counts + rng.normal(0.0, 1.0, size=counts.shape).astype(np.float32) * np.sqrt(
            np.maximum(counts, 0.25)
        )
        image_stack = np.clip(noisy / gain, 0.0, 1.0).astype(np.float32)

    return image_stack.astype(np.float32), mask_stack.astype(np.float32), center_stack.astype(np.float32)


@dataclass
class _SeqData:
    frames: np.ndarray      # (T, H, W), исходные значения (обычно uint16)
    masks: np.ndarray       # (T, H, W), uint8 0/1
    centers: np.ndarray     # (T, H, W), uint8 0/1
    lo: np.ndarray          # (T,), float32 — нижний перцентиль каждого кадра
    hi: np.ndarray          # (T,), float32 — верхний перцентиль каждого кадра
    difficulty: np.ndarray | None = None


class ZipFilamentDataset:
    """Dataset клипов из ZIP-архивов.

    Каждый элемент — клип длины clip_len:
        image:  FloatTensor (T, 1, image_size, image_size)
        target: FloatTensor (T, 2, image_size, image_size)
                канал 0 — mask.tif, канал 1 — centerline.tif

    Клипы одной последовательности идут подряд, чтобы LRU-кеш ZIP-чтения
    работал эффективно. Для train порядок последовательностей и клипов
    перемешивается в set_epoch().
    """

    def __init__(
        self,
        sequences: list[SequenceInfo],
        clip_len: int = 4,
        image_size: int = 256,
        augment: bool = True,
        clip_stride: int = 1,
        seed: int = 42,
        p_low: float = 1.0,
        p_high: float = 99.0,
        cache_size: int = 4,
        aug_level: str = "basic",
        hard_mining: bool = False,
    ) -> None:
        if not sequences:
            raise ValueError("Пустой список последовательностей")
        if clip_len < 1:
            raise ValueError("clip_len должен быть >= 1")
        if image_size < 32 or image_size % 32 != 0:
            raise ValueError("image_size должен быть >= 32 и кратен 32")
        if aug_level not in ("basic", "strong"):
            raise ValueError(f"Неизвестный aug_level: {aug_level}")

        self.sequences = list(sequences)
        self.clip_len = int(clip_len)
        self.image_size = int(image_size)
        self.augment = bool(augment)
        self.clip_stride = max(1, int(clip_stride))
        self.seed = int(seed)
        self.p_low = float(p_low)
        self.p_high = float(p_high)
        self.cache_size = max(1, int(cache_size))
        self.aug_level = aug_level
        self.hard_mining = bool(hard_mining)
        self._difficulty_cache: dict[str, np.ndarray] = {}
        self.epoch = 0
        self._cache: OrderedDict[str, _SeqData] = OrderedDict()

        self._clips_by_seq: list[list[int]] = []
        for seq in self.sequences:
            n = max(1, int(seq.n_frames))
            starts = list(range(0, max(1, n - self.clip_len + 1), self.clip_stride))
            self._clips_by_seq.append(starts or [0])

        self._order: list[tuple[int, int]] = []
        self._build_order(0)

    # ----- порядок обхода --------------------------------------------------

    def _build_order(self, epoch: int) -> None:
        self.epoch = int(epoch)
        rng = random.Random((self.seed * 1_000_003 + self.epoch * 97_409) & 0x7FFFFFFF)
        seq_order = list(range(len(self.sequences)))
        if self.augment:
            rng.shuffle(seq_order)

        order: list[tuple[int, int]] = []
        for seq_idx in seq_order:
            starts = list(self._clips_by_seq[seq_idx])
            if self.augment and self.hard_mining:
                seq = self.sequences[seq_idx]
                diff = self._difficulty_cache.get(seq.seq_id)
                if diff is None:
                    data = self._get_sequence_data(seq)
                    if data.difficulty is not None:
                        diff = data.difficulty
                        self._difficulty_cache[seq.seq_id] = diff
                if diff is not None and len(diff) > 0:
                    n = len(diff)
                    weights = []
                    for st in starts:
                        lo = min(st, n - 1)
                        hi = min(st + self.clip_len, n)
                        weights.append(float(diff[lo:hi].max()) + 1.0)
                    # Взвешенная выборка без повторений (ключи Гумбеля).
                    keys = {}
                    for st, w in zip(starts, weights):
                        u = max(float(rng.random()), 1e-12)
                        keys[st] = -math.log(u) / max(w, 1e-6)
                    starts.sort(key=lambda st: keys[st])
                else:
                    rng.shuffle(starts)
            elif self.augment:
                rng.shuffle(starts)
            order.extend((seq_idx, start) for start in starts)
        self._order = order

    def set_epoch(self, epoch: int) -> None:
        self._build_order(epoch)

    def __len__(self) -> int:
        return len(self._order)

    # ----- чтение ZIP и кеш ------------------------------------------------

    def _load_sequence_data(self, seq: SequenceInfo) -> _SeqData:
        frames, masks, centers = read_sequence_from_zip(seq)
        n_frames = frames.shape[0]
        lo = np.empty(n_frames, dtype=np.float32)
        hi = np.empty(n_frames, dtype=np.float32)
        for i in range(n_frames):
            frame = frames[i].astype(np.float32, copy=False)
            finite = frame[np.isfinite(frame)]
            if finite.size == 0:
                lo[i], hi[i] = 0.0, 1.0
            else:
                p_lo, p_hi = np.percentile(finite, [self.p_low, self.p_high])
                lo[i], hi[i] = float(p_lo), float(p_hi)
        difficulty = None
        if self.hard_mining:
            difficulty = _sequence_difficulty(masks, centers)
        return _SeqData(
            frames=frames, masks=masks, centers=centers, lo=lo, hi=hi,
            difficulty=difficulty,
        )

    def _get_sequence_data(self, seq: SequenceInfo) -> _SeqData:
        key = seq.seq_id
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        data = self._load_sequence_data(seq)
        self._cache[key] = data
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return data

    # ----- один пример -----------------------------------------------------

    def _rng_for(self, idx: int, seq_idx: int, start: int) -> np.random.Generator:
        value = (
            int(self.seed) * 1_000_003
            + int(self.epoch) * 97_409
            + int(idx) * 104_729
            + int(seq_idx) * 32_452_843
            + int(start) * 15_485_863
        ) & 0xFFFFFFFF
        return np.random.default_rng(value)

    def __getitem__(self, idx: int):
        seq_idx, start = self._order[idx]
        seq = self.sequences[seq_idx]
        data = self._get_sequence_data(seq)

        n_frames, height, width = data.frames.shape
        size = self.image_size
        if size > height or size > width:
            raise ValueError(
                f"{seq.seq_id}: image_size={size} больше размера кадра "
                f"({height}x{width})"
            )

        rng = self._rng_for(idx, seq_idx, start)
        if self.augment and size < height:
            top = int(rng.integers(0, height - size + 1))
        else:
            top = (height - size) // 2
        if self.augment and size < width:
            left = int(rng.integers(0, width - size + 1))
        else:
            left = (width - size) // 2

        images: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        centers: list[np.ndarray] = []

        for k in range(self.clip_len):
            t = min(start + k, n_frames - 1)
            raw = data.frames[t]
            lo = float(data.lo[t])
            hi = float(data.hi[t])
            if not np.isfinite(lo):
                lo = 0.0
            if not np.isfinite(hi) or hi <= lo:
                hi = lo + 1.0

            image = np.clip(
                (raw.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0
            )
            image = image[top:top + size, left:left + size]
            mask = data.masks[t, top:top + size, left:left + size]
            center = data.centers[t, top:top + size, left:left + size]

            images.append(image)
            masks.append(mask.astype(np.float32))
            centers.append(center.astype(np.float32))

        image_stack = np.stack(images, axis=0)      # (T, H, W)
        mask_stack = np.stack(masks, axis=0)        # (T, H, W)
        center_stack = np.stack(centers, axis=0)    # (T, H, W)

        if self.augment:
            if rng.random() < 0.5:
                image_stack = image_stack[:, :, ::-1]
                mask_stack = mask_stack[:, :, ::-1]
                center_stack = center_stack[:, :, ::-1]
            if rng.random() < 0.5:
                image_stack = image_stack[:, ::-1, :]
                mask_stack = mask_stack[:, ::-1, :]
                center_stack = center_stack[:, ::-1, :]
            k_rot = int(rng.integers(0, 4))
            if k_rot:
                image_stack = np.rot90(image_stack, k_rot, axes=(1, 2))
                mask_stack = np.rot90(mask_stack, k_rot, axes=(1, 2))
                center_stack = np.rot90(center_stack, k_rot, axes=(1, 2))

            if self.aug_level == "strong":
                image_stack, mask_stack, center_stack = _strong_augment(
                    image_stack, mask_stack, center_stack, rng
                )

            gamma = float(rng.uniform(0.85, 1.20))
            contrast = float(rng.uniform(0.90, 1.10))
            brightness = float(rng.uniform(-0.05, 0.05))
            noise_std = float(rng.uniform(0.0, 0.015)) if rng.random() < 0.7 else 0.0

            image_stack = np.clip(image_stack, 0.0, 1.0) ** gamma
            image_stack = np.clip(
                image_stack * contrast + brightness, 0.0, 1.0
            ).astype(np.float32)
            if noise_std > 0.0:
                noise = rng.normal(0.0, noise_std, size=image_stack.shape)
                image_stack = np.clip(
                    image_stack + noise.astype(np.float32), 0.0, 1.0
                )

        image_np = np.ascontiguousarray(image_stack[:, None, :, :], dtype=np.float32)
        target_np = np.ascontiguousarray(
            np.stack([mask_stack, center_stack], axis=1), dtype=np.float32
        )
        return image_np, target_np
