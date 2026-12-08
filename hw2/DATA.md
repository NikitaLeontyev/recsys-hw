# Данные и запуск

**Леонтьев Никита Сергеевич**

[Исходный архив Дзена (ссылка из задания)](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0).

Распаковать внешний архив, внутренние gzip-файлы распаковывать не нужно.
Поместить `user_ratings.gz` и `item_meta.gz` в `hw2/data/`.
`item_counts.csv` не нужен: популярность вычисляется только по обучающей истории,
чтобы не использовать статистику, потенциально содержащую тестовые взаимодействия.
Данные и веса не коммитятся.

## Windows: автоматический запуск

После размещения файлов в `hw2/data/` запустите `run_windows.bat` двойным щелчком.
Он создаст виртуальное окружение, установит зависимости, выполнит ноутбук и сохранит вывод.
Нужен установленный Python 3.11 или 3.12.

## Windows, PowerShell (ручной вариант)

Из директории `hw2` (Python 3.11 или 3.12, актуальный NVIDIA-драйвер для GPU):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name zen-hw2 --display-name "Python (zen-hw2)"
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=zen-hw2 experiments.ipynb
```

Если установлен Python 3.11, замените `-3.12` на `-3.11`.
Можно вместо последней команды открыть `jupyter lab`, выбрать ядро Python (zen-hw2),
выполнить все ячейки и сохранить ноутбук. При недоступности CUDA CatBoost
автоматически обучается на CPU. Граф и текстовый TF-IDF/SVD считаются на CPU.

Для финальной сдачи оставьте `SCAN_LIMIT=None`. Если ресурсы ограничены,
уменьшите `MAX_USERS` или `MAX_ITEMS` в первой ячейке. Все параметры
и фактические размеры выборки фиксируются в ноутбуке.
