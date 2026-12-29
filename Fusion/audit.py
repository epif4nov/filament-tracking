"""Проверка данных перед экспериментом. Архивы test не открываются."""

import csv
import hashlib
import io
import json
import os
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import tifffile

from metrics import midpoint


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "synthetic"
TRACKS = "track_id,frame,point_index,y,x,width"
KEYS = "track_id,frame,end1_y,end1_x,mid_y,mid_x,end2_y,end2_x"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_table(archive, name, columns):
    with archive.open(name) as stream:
        check(stream.readline().decode().strip() == columns, f"{name} — неверные столбцы")
        values = np.loadtxt(stream, delimiter=",", ndmin=2)
    check(values.shape[1] == len(columns.split(",")) and np.isfinite(values).all(),
          f"{name} — пропуски или неверное число столбцов")
    return values


def audit_record(row):
    name = row["id"]
    with ZipFile(DATA / f"{name}.zip") as z:
        check(len(z.namelist()) == len(set(z.namelist())) == 6, f"{name} — состав архива")
        meta = json.loads(z.read(f"{name}/annotation.json"))
        check(meta["sequence_id"] == name and meta["n_frames"] == 30
              and meta["shape"] == [512, 512], f"{name} — метаданные")
        for field in ("seed", "n_paths", "n_tracks"):
            check(meta["synthetic"][field] == int(row[field]), f"{name} — {field}")
        # Читаем файлы целиком, чтобы ZipFile проверил CRC. По одному архиву за раз.
        for file in ("stack", "mask", "centerline"):
            raw = z.read(f"{name}/{file}.tif")
            if file == "stack":
                check(hashlib.sha256(raw).hexdigest() == meta["source_sha256"], f"{name} — SHA-256")
            with io.BytesIO(raw) as stream, tifffile.TiffFile(stream) as tif:
                arr = tif.series[0]
                check(arr.shape == (30, 512, 512) and arr.dtype == ("uint16" if file == "stack" else "uint8"),
                      f"{name} — неверный формат {file}")
        t = read_table(z, f"{name}/tracks.csv", TRACKS)
        k = read_table(z, f"{name}/keypoints.csv", KEYS)

    for data, n in [(t, 3), (k, 2)]:
        check((data[:, :n] == np.floor(data[:, :n])).all() and (data[:, 0] > 0).all(),
              f"{name} — некорректный ключ")
    check(np.array_equal(np.unique(k[:, 1]), np.arange(30)), f"{name} — номера кадров")
    check(len(k) == int(row["n_paths"]) and len(np.unique(k[:, 0])) == int(row["n_tracks"]),
          f"{name} — число линий или треков")

    # Сортируем обе таблицы по кадру и ID, точки одной линии — по point_index.
    t = t[np.lexsort((t[:, 2], t[:, 0], t[:, 1]))]
    k = k[np.lexsort((k[:, 0], k[:, 1]))]
    starts = np.r_[0, np.flatnonzero(np.any(t[1:, :2] != t[:-1, :2], axis=1)) + 1]
    ends = np.r_[starts[1:], len(t)]
    check(np.array_equal(t[starts, :2], k[:, :2]), f"{name} — дубли или несовпадение ID и кадров")
    expected = np.arange(len(t)) - np.repeat(starts, ends - starts)
    check(np.array_equal(t[:, 2], expected), f"{name} — дубли или пропуски point_index")
    check(np.array_equal(t[starts, 3:5], k[:, 2:4]) and np.array_equal(t[ends - 1, 3:5], k[:, 6:8]),
          f"{name} — расхождение координат концов")
    mids = np.array([midpoint(t[i:j, 3:5]) for i, j in zip(starts, ends)])
    errors = np.linalg.norm(mids - k[:, 4:6], axis=1)
    objects = {(int(i), int(f)) for i, f in k[:, :2]}
    links = sum((i, f + 1) in objects for i, f in objects)
    return len(t), links, errors


def main():
    with (DATA / "index.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {r["id"]: r for r in rows}
    check(len(rows) == len(index) == len({int(r["seed"]) for r in rows}) == 72, "Дубли ID или seed")
    for r in rows:
        check(r["speed_regime"] in ("slow", "fast") and all(
            v and np.isfinite(float(v)) for key, v in r.items() if key not in ("id", "speed_regime")
        ), f"{r['id']} — пропуски в index.csv")
    split = json.loads((ROOT / "split.json").read_text(encoding="utf-8"))
    sizes = {"train": 36, "val": 18, "test": 18}
    check({s: len(ids) for s, ids in split.items()} == sizes, "Неверные размеры выборок")
    all_names = [f"S{i:04d}" for ids in split.values() for i in ids]
    check(set(all_names) == set(index), "Пропуски или пересечения выборок")

    report = {"index_rows": len(index), "test_source": "index.csv only", "splits": {}}
    for part, ids in split.items():
        group = [index[f"S{i:04d}"] for i in ids]
        cells = Counter((r["cell_density"], r["cell_snr"]) for r in group)
        check(len(cells) == 9 and len(set(cells.values())) == 1, f"{part} — баланс плотности и SNR")
        counts = {
            "sequences": len(group), "per_density_snr_cell": len(group) // 9,
            "speed": dict(Counter(r["speed_regime"] for r in group)),
            "camera": dict(Counter(r["camera_regime"] for r in group)),
            "tracks": sum(int(r["n_tracks"]) for r in group),
            "objects_across_frames": sum(int(r["n_paths"]) for r in group),
        }
        report["splits"][part] = counts
        if part == "test":
            continue
        points, links, errors = zip(*(audit_record(r) for r in group))
        e = np.concatenate(errors)
        counts.update(frames=len(group) * 30, points=sum(points), adjacent_links=sum(links),
                      arcs_vs_keypoints_px={"mean": round(float(e.mean()), 6),
                                          "p95": round(float(np.percentile(e, 95)), 6),
                                          "max": round(float(e.max()), 6)})
    # При нарушении условия выше прерываем выполнение с именем записи.
    report["passed"] = ["index_unique_ids_and_seeds", "disjoint_balanced_split",
                        "train_val_zip_crc_and_stack_sha256", "train_val_tiff_shapes_and_types",
                        "train_val_finite_values", "train_val_unique_consecutive_point_keys",
                        "train_val_matching_frame_track_keys_and_endpoints"]
    report["status"] = "OK"
    out = ROOT / "results/audit.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
