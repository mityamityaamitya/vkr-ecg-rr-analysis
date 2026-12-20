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

## Версия 2 (v2)

Новый браковщик RR и финальные прогоны лежат в `results/v2/20261219-v2/`. Baseline — режим `legacy`, candidate — режим `v2`; манифесты пишутся по этапам: `results/v2/20261219-v2/baseline/manifest.json`, `results/v2/20261219-v2/candidate/manifest.json` и сводный `results/v2/20261219-v2/manifest.json`. Отчёт — [docs/experiment-report-v2.md](docs/experiment-report-v2.md), методика — [docs/experiment-methods-v2.md](docs/experiment-methods-v2.md), передача — [docs/v2-handoff.md](docs/v2-handoff.md), компактные агрегаты — [docs/results/v2/20261219-v2/report/summary.md](docs/results/v2/20261219-v2/report/summary.md).

```bash
export PYTHONPATH=src MPLCONFIGDIR="$PWD/.mpl"
source .venv/bin/activate

# Финальные прогоны baseline (legacy) и candidate (v2)
python -m vkr pilot --config configs/v2.json --results-dir results/v2/20261219-v2 --run-id 20261219-v2 --workers 8 --rejection-mode legacy
python -m vkr pilot --config configs/v2.json --results-dir results/v2/20261219-v2 --run-id 20261219-v2 --workers 8 --rejection-mode v2
python -m vkr batch --config configs/v2.json --results-dir results/v2/20261219-v2 --run-id 20261219-v2 --workers 8 --rejection-mode legacy
python -m vkr batch --config configs/v2.json --results-dir results/v2/20261219-v2 --run-id 20261219-v2 --workers 8 --rejection-mode v2

# Проверка сохранённых результатов
python scripts/validate_results.py --results-dir results/v2/20261219-v2/baseline
python scripts/validate_results.py --results-dir results/v2/20261219-v2/candidate

# Отдельные расчёты v2
python scripts/reproduce_cases.py
python scripts/sample_windows.py --config configs/v2.json --out results/v2/20261219-v2/noise/windows.csv
python scripts/evaluate_synthetic.py --config configs/v2.json
python scripts/evaluate_apnea.py --config configs/v2.json --tables results/v2/20261219-v2/baseline/tables
python scripts/evaluate_mimic.py --config configs/v2.json --windows results/v2/20261219-v2/noise/windows.csv --segments results/v2/20261219-v2/baseline/tables/segments.csv
python scripts/select_threshold.py --config configs/v2.json
python scripts/evaluate_ppg.py --config configs/v2.json --windows results/v2/20261219-v2/noise/windows.csv --segments results/v2/20261219-v2/baseline/tables/segments.csv
python scripts/evaluate_long_mimic.py --config configs/v2.json --segments results/v2/20261219-v2/baseline/tables/segments.csv --records results/v2/20261219-v2/baseline/tables/records.csv --batch results/v2/20261219-v2/baseline/tables/batch
python scripts/review_set.py build
python scripts/review_set.py validate
python scripts/review_set.py resolve
python scripts/review_set.py evaluate
```

Параметры v2 и единицы измерения — в `configs/v2.json` и `docs/v2-spec.md`; порог `accept_threshold=0.75` заморожен в `results/v2/20261219-v2/ppg/frozen_params.json`. Сырые волны и данные пациентов в `docs/` не публикуются.

## Ремонт и проверка

`python -m vkr repair` использует сохранённую выборку официальных SHA-256 из `configs/physionet.sha256`. Загрузка из PhysioNet нужна при отсутствии манифеста или файлов либо при повреждении локальной копии. При наличии загрузок на диске используйте `python -m vkr repair --from-dir "$HOME/Downloads"`. В каталоге ожидаются файлы .dat без вложенных папок и по возможности SHA256SUMS.txt. Исправные сегменты остаются на месте. Проверенная замена повреждённого файла создаёт резервную копию. Сегмент 3238451_0005 имеет противоречивые метаданные даже на сервере и исключается без обрезки.

После изменения данных повторите оба прогона. Команда `python scripts/review_bundle.py` обновляет [компактный набор для ревью](docs/results/), включая контрольные суммы. Выполняйте её только после сравнения с предыдущим результатом. Окна, пики, RR и NPZ лежат в `results` локально. Параметры находятся в `configs/base.json`, для своего файла укажите `--config путь` на обоих этапах. Повторный запуск перезаписывает одноимённые результаты. Ручную разметку ведите в копии шаблона.

## Источники

- [Apnea-ECG](https://physionet.org/content/apnea-ecg/1.0.0/), DOI 10.13026/C23W2R, ODC-By 1.0.
- [MIMIC-III Waveform Database Matched Subset](https://physionet.org/content/mimic3wdb-matched/1.0/), DOI 10.13026/c2294b, ODbL 1.0.
