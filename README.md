# ВКР. Анализ длительных записей физиологической активности

[Отчёт и результаты](docs/experiment-report.md) · [Инвентаризация](docs/inventory.csv) · [План и статус](docs/todo-analysis.md)

В соседней папке `../data/` находятся Apnea-ECG (70 ЭКГ, 100 Гц) и подвыборка MIMIC-III Waveform Database Matched Subset (15 записей по 1,88–114,39 ч, четыре пациента, 125 Гц). В 14 записях есть PLETH, в десяти уникальных записях доступно ≥3 ч пары II и PLETH суммарно. Сводные таблицы и два графика включены в Git. Первичные сигналы и подробные результаты хранятся локально.

## Воспроизведение из code

Проверено на macOS arm64, CPython 3.14.3 и uv 0.10.4. Из каталога `code` на рабочем Mac выполните

```bash
export UV_CACHE_DIR="$PWD/.uv_cache" PYTHONPATH=src MPLCONFIGDIR="$PWD/.mpl"
uv sync --frozen --offline
source .venv/bin/activate
python scripts/inventory.py ../data -o docs/inventory.csv
python -m vkr check
python -m vkr pilot
python -m vkr batch --workers 7
python scripts/validate_results.py
shasum -a 256 -c docs/results/checksums.sha256
pytest -q
ruff check
ruff format --check
mypy src
```

`pyproject.toml` описывает зависимости, `uv.lock` закрепляет локальный индекс `results/wheels`. В Git этих пакетов нет. В чистом клоне с доступом к PyPI замените строку синхронизации установкой `uv venv --python 3.14.3 && uv pip install -r requirements-full.txt`. Сетевую установку из терминала не удалось проверить из-за ограничений DNS. Старый `requirements.txt` относится только к предварительному эксперименту SciPy.

## Ремонт и проверка

`python -m vkr repair` использует сохранённую выборку официальных SHA-256 из `configs/physionet.sha256`. Загрузка из PhysioNet нужна при отсутствии манифеста или файлов либо при повреждении локальной копии. При наличии загрузок на диске используйте `python -m vkr repair --from-dir "$HOME/Downloads"`. В каталоге ожидаются файлы .dat без вложенных папок и по возможности SHA256SUMS.txt. Исправные сегменты остаются на месте. Проверенная замена повреждённого файла создаёт резервную копию. Сегмент 3238451_0005 имеет противоречивые метаданные даже на сервере и исключается без обрезки.

После изменения данных повторите оба прогона. Команда `python scripts/review_bundle.py` обновляет [компактный набор для ревью](docs/results/), включая контрольные суммы. Выполняйте её только после сравнения с предыдущим результатом. Окна, пики, RR и NPZ лежат в `results` локально. Параметры находятся в `configs/base.json`, для своего файла укажите `--config путь` на обоих этапах. Повторный запуск перезаписывает одноимённые результаты. Ручную разметку ведите в копии шаблона.

## Источники

- [Apnea-ECG](https://physionet.org/content/apnea-ecg/1.0.0/), DOI 10.13026/C23W2R, ODC-By 1.0.
- [MIMIC-III Waveform Database Matched Subset](https://physionet.org/content/mimic3wdb-matched/1.0/), DOI 10.13026/c2294b, ODbL 1.0.
