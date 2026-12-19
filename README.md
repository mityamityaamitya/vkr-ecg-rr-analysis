# ВКР. Анализ длительных записей физиологической активности

[Отчёт и результаты](docs/experiment-report.md) · [Инвентаризация](docs/inventory.csv) · [План и статус](docs/todo-analysis.md)

В соседней папке `../data/` находятся Apnea-ECG (70 ЭКГ, 100 Гц) и подвыборка MIMIC-III Waveform Database Matched Subset (15 записей по 1,88–114,39 ч, четыре пациента, 125 Гц). В 14 записях есть PLETH, в десяти уникальных записях доступно ≥3 ч пары II и PLETH суммарно. Данные и результаты остаются на диске вне Git.

## Воспроизведение из code

Проверено на macOS arm64, CPython 3.14.3. Локальный набор из 22 пакетов в `results/wheels` собран из кэша uv. Для установки с PyPI на другой машине уберите параметры `--no-index --find-links results/wheels`. Все команды выполняйте из корня репозитория.

```bash
export UV_CACHE_DIR="$PWD/.uv_cache" PYTHONPATH=src MPLCONFIGDIR="$PWD/.mpl"
uv venv --python 3.14.3 .venv
source .venv/bin/activate
uv pip install --no-index --find-links results/wheels -r requirements.txt
python scripts/inventory.py ../data -o docs/inventory.csv
python -m vkr check
python -m vkr pilot
python -m vkr batch --workers 7
pytest -q
ruff check
ruff format --check
mypy src
```

Если окружение уже есть, пропустите создание и установку. Для просмотра CSV в терминале можно опустить `-o docs/inventory.csv`. Только отдельная команда `python -m vkr repair` обращается к PhysioNet и может заменить повреждённые данные после проверки и резервного копирования. После ремонта повторите пилот и пакетный анализ. Для проверки неизменности исходного эксперимента на этом Mac используйте `shasum -a 256 -c results/verified.sha256`.

Параметры находятся в `configs/base.json`. Для своего файла укажите `--config путь` на обоих этапах. Пакетный запуск проверяет совпадение с параметрами пилота. Повторный запуск перезаписывает одноимённые результаты. Ручную разметку ведите в копии файла проверки.

Воспроизводимый режим использует NumPy, SciPy и Matplotlib. Из-за недоступности PyPI не проверены дополнительные зависимости из `requirements-full.txt`. С ними код автоматически выбирает WFDB и XQRS, pandas, при наличии NeuroKit2 добавляет второй детектор и оценки качества. Такой запуск даст другие таблицы и требует отдельной проверки.

## Источники

- [Apnea-ECG](https://physionet.org/content/apnea-ecg/1.0.0/), DOI 10.13026/C23W2R, ODC-By 1.0.
- [MIMIC-III Waveform Database Matched Subset](https://physionet.org/content/mimic3wdb-matched/1.0/), DOI 10.13026/c2294b, ODbL 1.0.
