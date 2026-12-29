"""Скачать filament-synth 0.1 в соседнюю папку synthetic.

Запуск в Windows: py download_synthetic.py
При обрыве связи можно повторить ту же команду. Зависимостей вне Python нет.
"""

import hashlib
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


DEST = Path(__file__).resolve().parent / "synthetic"
BASE = "https://zenodo.org/records/24190760/files"
# SHA-256 самого списка из записи 24190760, сверенного с экспортом Zenodo.
MANIFEST = "SHA256SUMS.txt"
MANIFEST_HASH = "6a57bcffcab1662253636ea9ed4d65a19071b6f46b2ee5601fb0568b57384562"


def matches(path, expected):
    if not path.is_file():
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == expected


def fetch(url, part):
    """Запросить недостающие байты. Если сервер вернул файл целиком, начать с нуля."""
    offset = part.stat().st_size if part.is_file() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    try:
        response = urlopen(Request(url, headers=headers), timeout=90)
    except HTTPError as error:
        if error.code == 416 and offset:  # остаток от неверного или слишком длинного файла
            part.unlink()
        raise

    with response:
        mode = "ab" if response.status == 206 else "wb"
        with part.open(mode) as stream:
            shutil.copyfileobj(response, stream, length=64 * 1024)
        if response.length:  # соединение закрыто раньше Content-Length
            raise OSError("файл получен не полностью")


def download(name, expected):
    target = DEST / name
    if matches(target, expected):
        return "уже есть"

    # При обрыве связи готовые файлы остаются на месте.
    part = DEST / (name + ".part")
    for attempt in range(5):
        try:
            fetch(f"{BASE}/{name}?download=1", part)
            if not matches(part, expected):
                part.unlink()
                raise OSError("не совпала сумма SHA-256")
            part.replace(target)
            return "скачано"
        except (OSError, HTTPException) as error:
            if attempt == 4:
                raise
            delay = 60 if getattr(error, "code", None) == 429 else 2 ** (attempt + 1)
            print(f"{name} — {error}. Повтор через {delay} с.", flush=True)
            time.sleep(delay)


def main():
    DEST.mkdir(exist_ok=True)
    download(MANIFEST, MANIFEST_HASH)
    lines = (DEST / MANIFEST).read_text(encoding="utf-8").splitlines()
    files = [line.split() for line in lines]
    errors = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(download, name, sha): name for sha, name in files}
        for i, job in enumerate(as_completed(jobs), start=1):
            name = jobs[job]
            try:
                status = job.result()
            except (OSError, HTTPException) as error:
                errors.append(name)
                status = f"ошибка — {error}"
            print(f"[{i}/{len(files)}] {name} — {status}", flush=True)

    if errors:
        sys.exit("Запустите скрипт повторно. Не загружены " + ", ".join(errors))
    print(f"Готово. Проверено файлов с учётом {MANIFEST} — {len(files) + 1}. Папка {DEST}")


if __name__ == "__main__":
    main()
