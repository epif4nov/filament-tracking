# Воспроизведение решения

- **ОС и версия Python / другой среды:** Windows (пути и команды ниже проверены в PowerShell), Python 3.14.8. Протестированные версии библиотек: `torch 2.14.1+cu130`, `numpy 2.5.5`, `pillow 13.0.0`, `tifffile 2026.12.12`; опционально `segmentation-models-pytorch 0.6.0`, `timm 1.0.32` (для smp-архитектур, в финальной модели не используются). На Linux команды те же, кроме активации venv.
- **CPU/GPU, память, ожидаемое время обработки:** протестировано на NVIDIA RTX 4060 (CUDA). Инференс 9 val-последовательностей (270 кадров `512×512`, тайл 256, overlap 64) занимает около 60 с на GPU; одна реальная последовательность из 30 кадров — около 7 с (без учёта сохранения PNG). На CPU будет существенно медленнее; предусмотрен флаг `--device cpu` и автоматический fallback. Обучение финальной модели `v2_256` — примерно 5–7 мин/эпоха на RTX 4060 (30 эпох ≈ 2.5–3 ч). Требуется около 4 ГБ видеопамяти (можно меньше при `--image-size 256 --batch-size 1`).
- **Установка зависимостей (точные команды):**
  ```powershell
  py -m venv .venv
  .\.venv\Scripts\python.exe -m pip install --upgrade pip
  .\.venv\Scripts\python.exe -m pip install -r requirements.txt
  ```
  Для NVIDIA GPU установите CUDA-сборку PyTorch, например:
  ```powershell
  .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu130
  ```
  (если используется CPU-сборка, CUDA-команда не нужна; `--device auto` выберет CPU).
- **Получение и размещение весов:** веса уже включены в архив: `weights/best_v2_256_int8.pt` (7.0 МБ, компактный int8-чекпоинт финальной модели `v2_256`, эпоха 30/30, SHA-256 `fe094d111276c58f91f16fcfc9905e8b0d5b3cc2fe55a36337f66b8aa0f26f94`). Внешние артефакты не требуются. Полный fp32-чекпоинт `runs/v2_256/checkpoints/best.pt` (82.9 МБ, SHA-256 `65c034486510c423675fa3fbce5ae0de62e5e825b483aca0a53108fcaef76ae1`) в архив не включён из-за лимита размера; он нужен только для продолжения обучения/тонкого анализа и лежит в рабочем каталоге проекта. Загрузка компактного чекпоинта поддерживается в `src/predict_zip.py` (`load_model`), формат описан в `weights/README.md`.
- **Входные данные и структура каталогов:**
  ```
  <корень архива>/
    src/            predict_zip.py (основная точка входа), predict_tif.py, train_zip.py,
                    filament_model.py, filament_data.py, filament_tracking.py,
                    filament_ui.py, tiffrider.py
    weights/        best_v2_256_int8.pt
    configs/        best_v2_256.json (конфиг обучения, model_config, метрики, SHA-256),
                    split.json (train/val/test ID)
    examples/       примеры результатов на синтетике и реальных данных
    RUN.md, requirements.txt
  ```
  Синтетические данные — ZIP-архивы `S0001.zip`–`S0072.zip` из набора `filament-synth 0.1.0` (Zenodo `10.5281/zenodo.24190760`) в произвольном каталоге, например `..\data\`. В каждом ZIP ожидаются `stack.tif`, `mask.tif`, `centerline.tif`, `tracks.csv`. Реальная последовательность — любой TIFF-стек (например, `motility_assay_sequence_01.tif` из Zenodo `10.5281/zenodo.21991618`). Исходные датасеты в архив не включены.
- **Команда запуска из корня архива (инференс синтетики):**
  ```powershell
  .\.venv\Scripts\python.exe src\predict_zip.py `
      --data-dir ..\data `
      --checkpoint weights\best_v2_256_int8.pt `
      --split val --limit 0 --no-frames `
      --out-dir runs\predict_val
  ```
  Одна последовательность (например, `S0005`):
  ```powershell
  .\.venv\Scripts\python.exe src\predict_zip.py `
      --data-dir ..\data --checkpoint weights\best_v2_256_int8.pt `
      --split val --seq S0005 --limit 1 --out-dir runs\predict_S0005
  ```
  (без `--no-frames` сохраняются PNG-панели по кадрам; `--gif` дополнительно сохраняет анимированный GIF). Для `--split test` нужны соответствующие ZIP из полного набора; test не использовался при обучении и подборе параметров.
- **Команда запуска на реальном TIFF (без разметки):**
  ```powershell
  .\.venv\Scripts\python.exe src\predict_tif.py `
      --tif ..\motility_assay_sequence_01.tif `
      --checkpoint weights\best_v2_256_int8.pt `
      --out-dir runs\real --frame 15
  ```
  Графический интерфейс для одиночного ZIP/TIFF:
  ```powershell
  .\.venv\Scripts\python.exe src\filament_ui.py data\S0005.zip --checkpoint weights\best_v2_256_int8.pt
  .\.venv\Scripts\python.exe src\filament_ui.py motility_assay_sequence_01.tif --checkpoint weights\best_v2_256_int8.pt
  ```
  (В `filament_ui.py` путь к данным и чекпоинту подставляйте свои; по умолчанию UI ищет последний `runs/*/checkpoints/best.pt`, поэтому в чистом каталоге архива лучше явно указывать `--checkpoint`.)
- **Выходные файлы и их расположение:**
  - `predict_zip.py`: `runs\predict_val\summary.json` (агрегированные метрики и метрики по последовательностям), `runs\predict_val\metrics_frames.csv` (метрики по кадрам), для каждой последовательности `runs\predict_val\<SEQ>\summary.json`, `metrics.csv`, `tracks_pred.csv` (формат FANT: `track_id,frame,point_index,y,x,width`), а без `--no-frames` также `frames\frame_XXXX.png` и, при `--gif`, `prediction.gif`.
  - `predict_tif.py`: `runs\real\tracks_pred.csv`, `runs\real\overlay_frame_<NNNN>.png`, `runs\real\summary.json`.
- **Параметры, seed и особенности детерминизма:** вероятностные пороги по умолчанию `mask=0.6`, `center=0.65`, `center_low=0.4`, `gate_radius=2`; трекер: `vel_dir_weight=3.0`, `interpolate_gap=2`, `stitch_gap=10`, `repair_swaps=True`, `max_age=2`, `border_memory=8`, `match_cost=40`, `max_chamfer=24`, `max_centroid=45`. Тайлинг: `tile=256`, `overlap=64` (из checkpoint `image_size=256`). Обучение и разбиение используют `seed=42` и `split_seed=42`; инференс детерминирован (eval-режим, dropout=0), небольшие различия между GPU/CPU возможны из-за порядка операций. TTA (`--tta flip4|dihedral8`), ансамбль (`--checkpoints ...`) и адаптивные пороги (`--adaptive-thresholds`) по умолчанию выключены.
- **Проверенный пример запуска (фактические результаты из корня архива):**
  1. `predict_zip.py` с `weights\best_v2_256_int8.pt` на всех 9 val-последовательностях (270 кадров): `Dice маска 0.9462 (IoU 0.8979)`, `Dice центр 0.8223 (IoU 0.6982)`, трекинг `MOTA 0.8993`, `IDF1 0.8820`, `IDSW 241`, `instance F1 0.9618`, `crossing recall 0.8400`, `crossing ID 0.7082`; время ≈ 60 с на RTX 4060. Сводка сохранена в `examples/synthetic/val_summary_int8.json` (и fp32-вариант — в `examples/synthetic/val_summary_fp32.json`).
  2. `predict_tif.py` на `motility_assay_sequence_01.tif`: 30 кадров, 1655 экземпляров, 69 треков, 7.25 с на RTX 4060; примеры — `examples/real/motility01/`.
  3. Обучение финальной модели воспроизводится из корня архива командой (требуются ZIP `S0001.zip`–`S0072.zip` в `..\data`):
     ```powershell
     .\.venv\Scripts\python.exe src\train_zip.py `
         --data-dir ..\data --out-dir runs\repro_v2_256 `
         --epochs 30 --batch-size 2 --clip-length 4 --image-size 256 `
         --base-channels 32 --heads 4 --memory-slots 3 --dropout 0.0 `
         --memory-mode bigru --gru-channels 48 --mem-aux-weight 0.25 `
         --lr 3e-4 --weight-decay 1e-4 --aux-weight 0.5 `
         --pos-weight-mask 5 --pos-weight-center 20 --grad-clip 1.0 `
         --seed 42 --split-seed 42 --p-low 1 --p-high 99 `
         --arch unet --multiscale-memory --deep-supervision `
         --extra-heads orientation dist boundary crossing `
         --center-loss focal_tversky --tversky-alpha 0.3 --tversky-beta 0.7 --tversky-gamma 0.75 `
         --cldice-weight 0.2 --deep-weight 0.25 `
         --orientation-weight 0.2 --dist-weight 0.1 --boundary-weight 0.2 --crossing-weight 0.2 `
         --ema-decay 0.995 --aug-level strong --hard-mining --temporal-weight 0.0
     ```
     Полный конфиг, `model_config`, `split.json` и метрики сохранены в `configs/best_v2_256.json` и `configs/split.json`.
