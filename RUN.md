
## Подготовка
Распакуйте архив. Примеры команд для Windows PowerShell выполняются из корня распакованного архива. Создайте папку data. В неё поместите S0001.zip, S0005.zip и остальные нужные архивы из https://zenodo.org/records/24190760 и motility_assay_sequence_01.tif из https://zenodo.org/records/21991618. Для обработки собственного TIFF укажите его путь. Используйте отдельное окружение каждого метода.

## Fusion • CPU, Python 3.12
```powershell
cd Fusion
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe run.py ../data/motility_assay_sequence_01.tif --out predictions --preview
.venv/Scripts/python.exe run.py ../data/S0005.zip --out synthetic --preview
cd ..
```
Входом также может быть каталог записей. Результаты содержат tracks.csv, keypoints.csv и motion.csv. Модели лежат в weights, настройки в config.json, разбиение в split.json. Таблицы в results разделяют валидацию и локальный тест. Для повторного обучения в отдельной копии из Fusion выполните через Python этого окружения download_synthetic.py, затем experiment.py all. Этот режим пересоздаёт веса и результаты.

## U-Net и двунаправленная ConvGRU • Python 3.14
```powershell
cd UNet
py -3.14 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe src/predict_tif.py --tif ../data/motility_assay_sequence_01.tif --checkpoint weights/best_v2_256_int8.pt --out-dir runs/real --frame 15
.venv/Scripts/python.exe src/predict_zip.py --data-dir ../data --checkpoint weights/best_v2_256_int8.pt --split val --seq S0005 --limit 1 --out-dir runs/S0005
cd ..
```
Дополнительные команды обучения и параметры среды приведены в UNet/RUN.md. Включены веса INT8 для предсказания. В examples/synthetic приведены сводки валидации для FP32 и INT8. Исходный обучающий чекпойнт FP32 не нужен для запуска INT8. Примеры сохранены в виде CSV и JSON, включая предсказания для реальной записи в examples/real.

## TSOAX и фильтр Калмана • Python 3.14, CPU
Для S0001 экспорт уже приложен. Установка TSOAX для повторения этого опыта не требуется.
```powershell
Expand-Archive data/S0001.zip -DestinationPath data
cd TSOAX
py -3.14 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe predict.py ../data/S0001/stack.tif S0001.txt predictions
.venv/Scripts/python.exe eval_one.py ../data/S0001 S0001.txt
cd ..
```
predict.py не использует разметку. В predictions сохраняются точки траекторий и прогнозы центра после обновления фильтра в пикселях при шаге в один кадр. eval_one.py использует tracks.csv только для оценки. Исходная реализация evaluate_tracking_v8.py приведена отдельно. В опыте каскад отключён. В results.csv A и B обозначают экспорт и экспорт с одиночными контурами, C — исходную настройку, D — основную, E — альтернативную. Параметры в config.json. Веса не требуются.

Для нового стека из папки TSOAX выполните .venv/Scripts/python.exe preprocess.py ../data/motility_assay_sequence_01.tif real_frangi.tif. Откройте real_frangi.tif в TSOAX 0.2.0 как временной ряд с одним срезом на кадр. Загрузите parameters.txt через Load Parameters. Выполните Initialize Snakes, Deform Snakes и Track Snakes, затем Save Snakes в real.txt. Запустите .venv/Scripts/python.exe predict.py ../data/motility_assay_sequence_01.tif real.txt predictions_real. Экспорт должен соответствовать данному стеку и содержать все кадры.

Метрики трёх решений относятся к разным протоколам. Контрольные данные организатора не использовались. Контрольные суммы весов приведены в WEIGHTS.sha256.