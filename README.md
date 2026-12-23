# ВКР. Анализ длительных записей физиологической активности

[Результаты эксперимента](docs/experiment-report.md) · [Показ за три минуты](docs/demo-scenario.md) · [Задачи и данные](docs/todo-analysis.md)

Если один удар пропал из списка R-пиков, два интервала по 800 мс превратятся в один длиной 1 600 мс. По краям оба пика могут выглядеть безупречно. Как понять, можно ли использовать получившийся интервал?

RR — время между двумя соседними R-пиками ЭКГ. Мы проверяем весь участок сигнала между ними. Для каждого интервала RR программа выбирает одно из трёх решений — принять, отклонить или отложить для проверки. В итоговый ряд попадают только принятые RR. Время пропущенного удара она не восстанавливает.

## Что удалось выяснить

- **На контрольной синтетике** NeuroKit2 предложил 4 305 интервалов. Из автоматической выдачи исключены все 155 ошибочных и 172 верных. Осталось 3 978 RR.
- **На 70 записях Apnea-ECG** доля сопоставленных с машинными метками пар выросла с 76,27% у v1 до 81,90% у выбранного варианта v2. Расхождения среди выданных RR снизились с 1,089% до 0,818%.
- **При сильном ослаблении ЭКГ с шумом** в опыте на MIMIC покрытие относительно исходных пар пиков составило 76,08% до фильтрации и 1,58% после. Большинство предложенных интервалов алгоритм отправил на проверку.

Эти три эксперимента используют разные ориентиры. Независимой экспертной оценки на реальных записях пока нет.

**Версия проекта `v1.0.0`** сохраняет оба браковщика для будущего сравнения с нейронной сетью. Первая версия алгоритма (`legacy`) проверяет края RR, вторая (`v2_ecg`) учитывает и сигнал между ними. Оба алгоритма работают на правилах.

## Как открыть демонстрацию

Команды выполняются из корня репозитория (`code/`). В подготовленном окружении достаточно запустить

```bash
source .venv/bin/activate
streamlit run app/app.py --server.address 127.0.0.1 --server.headless true -- --role presentation
```

Откройте локальный адрес из терминала. Для первых двух примеров база данных и файлы разметки не нужны. Выберите соседний RR, чтобы увидеть, как меняются решения v1 и v2. На вкладке «Запись и настройки» можно добавить помеху. [Сценарий с точными параметрами и ожидаемыми числами](docs/demo-scenario.md).

**Проверьте источник настроек в боковой панели.** В локальном прогоне `20261221-audit` выбраны NeuroKit2, `v2_ecg` и порог 0,60. Если проверенный `frozen_config.json` недоступен, приложение показывает источник резервных параметров. В `configs/next.json` исходное значение для сравнения равно 0,75. Это объясняет различия между запуском из чистой копии и рабочим экспериментом.

### Установка с нуля

Проект рассчитан на Python 3.14. Рабочее окружение — macOS arm64, CPython 3.14.3. Для установки из индекса пакетов с помощью uv выполните

```bash
uv venv --python 3.14.3
source .venv/bin/activate
uv pip install -r requirements.txt
```

Файл [requirements.txt](requirements.txt) подключает зависимости расчёта и интерфейса. Если нужны только расчёты, достаточно `requirements-full.txt`.

На рабочем компьютере с локальным каталогом `results/wheels` можно установить основные зависимости командой `uv sync --frozen --offline`. После неё установите `uv pip install -r requirements-ui.txt`. Повторный `uv sync` удаляет пакеты интерфейса, которые отсутствуют в `uv.lock`.

## Как устроен расчёт

| Шаг | Что происходит | Где смотреть |
|---|---|---|
| 1. Чтение | Фрагмент длинной записи с контекстом по краям, исходной частотой и разрывами | [data.py](src/vkr/data.py) |
| 2. Помехи | Для эксперимента можно смоделировать потерю контакта, движение, дыхательный дрейф или ослабление с шумом | [noise.py](src/vkr/noise.py) |
| 3. Пики | NeuroKit2 находит R-пики. XQRS даёт второй список для проверки разногласий | [detection.py](src/vkr/detection.py) |
| 4. Признаки | v1 оценивает два края. v2 дополнительно проверяет сигнал между ними, соседние RR и кандидатов внутри интервала | [rejection.py](src/vkr/rejection.py), [interval_rejection.py](src/vkr/interval_rejection.py) |
| 5. Решение | Для каждой пригодной пары применяются правила и пороги. Разрывы считаются отдельно | [decision.py](src/vkr/decision.py) |
| 6. Сравнение | На одном входе считаются покрытие, расхождения и потери при фильтрации | [next_eval.py](src/vkr/next_eval.py), [протокол](docs/experiment-protocol-next.md) |

[Основной отчёт](docs/experiment-report.md) объединяет результаты трёх итераций. Для разбора формул сохранены [методика v1](docs/experiment-methods.md), [методика v2](docs/experiment-methods-v2.md) и [протокол выбора порога](docs/experiment-protocol-next.md). Параметры в методиках относятся к своим датам.

<details>
<summary>Какие скрипты нужны для каждого опыта</summary>

Для демонстрации достаточно `app/app.py`. Для текущего исследования основные команды находятся в [run_next.py](scripts/run_next.py) и [validate_results.py](scripts/validate_results.py).

| Задача | Скрипты в `scripts/` |
|---|---|
| Проверить состав баз и воспроизвести три известных сбоя | [inventory.py](scripts/inventory.py) читает заголовки. [reproduce_cases.py](scripts/reproduce_cases.py) использует исходные сигналы и сохранённые пики v1. |
| Сравнить правила и пороги | [run_next.py](scripts/run_next.py) объединяет синтетику, Apnea-ECG, короткие и длинные записи MIMIC. [validate_results.py](scripts/validate_results.py) сверяет счётчики и параметры. |
| Собрать сводки v1 | [review_bundle.py](scripts/review_bundle.py) собирает таблицы и рисунки из результатов `pilot` и `batch`. |
| Подготовить окна и контрольные сигналы v2 | [sample_windows.py](scripts/sample_windows.py) отбирает окна MIMIC. [evaluate_synthetic.py](scripts/evaluate_synthetic.py) создаёт синтетические случаи и используется также в `run_next.py`. |
| Повторить отдельные проверки v2 от 19 декабря | [evaluate_apnea.py](scripts/evaluate_apnea.py) и [evaluate_mimic.py](scripts/evaluate_mimic.py) сравнивают детекции с машинными метками и с исходным сигналом. [select_threshold.py](scripts/select_threshold.py) использует старый критерий и перезаписывает переданный конфиг. |
| Разобрать роль пульсовой волны в опыте v2 | [evaluate_ppg.py](scripts/evaluate_ppg.py) сравнивает короткие окна, [evaluate_long_mimic.py](scripts/evaluate_long_mimic.py) — длинные записи. |
| Подготовить и проверить независимую разметку | [review_set.py](scripts/review_set.py) готовит набор и согласует метки. [review_evaluate.py](scripts/review_evaluate.py) проверяет параметры прогона и рассчитывает результаты по меткам. Эту проверку параметров использует и приложение. |

Старые скрипты `evaluate_*`, `sample_windows.py` и `select_threshold.py` по умолчанию пишут в каталоги опыта от 19 декабря. Для повторения этого опыта используйте отдельную копию проекта. [Как воспроизвести архивную v2](docs/experiment-methods-v2.md#повторение-архивного-опыта).

</details>

## Данные и воспроизведение

Исходные файлы PhysioNet находятся рядом с репозиторием в `../data/apnea-ecg/` и `../data/mimic3wdb-matched/`. В Git включены [каталог записей](docs/inventory.csv), отчёт, методики и часть сводных таблиц. Исходные сигналы, полные расчёты и данные рецензентов остаются локальными.

```bash
export PYTHONPATH=src:. MPLCONFIGDIR="$PWD/.mpl"
python -m pytest -q
ruff check .
ruff format --check .
mypy src scripts/run_next.py
```

Проверки на реальных сигналах требуют локальных файлов. [Что проверено в приложении и какие ограничения остались](docs/demo-scenario.md#проверки-и-ограничения).

Для проверки конкретного прогона `20261221-audit` также нужны все входы его локального `manifest.json`, включая `docs/todo-audit.md`. Этот файл не распространяется с репозиторием и не требуется для нового прогона.

Для проверки уже сохранённых прогонов выполните

```bash
python scripts/validate_results.py --next-dir results/next/20261221-audit
python scripts/validate_results.py --results-dir results
shasum -a 256 -c docs/results/checksums.sha256
```

<details>
<summary>Повторить сравнение в новом каталоге</summary>

Для воспроизведения трёх ошибок нужны записи и сохранённые потоки пиков `results/tables/batch/`. Для полного сравнения нужны также таблицы `results/v2/20261219-v2/baseline/tables/`, включая `batch/`, и `results/v2/20261219-v2/noise/windows.csv`. Чтобы не перезаписывать сохранённые результаты, задайте новый идентификатор.

```bash
run_id="$(date +%Y%m%d-%H%M%S)-next"
run_dir="results/next/$run_id"
python scripts/reproduce_cases.py --out-dir "$run_dir/repro" --print-table
python scripts/run_next.py all --run-id "$run_id" --workers 8
python scripts/validate_results.py --next-dir "$run_dir"
```

Отдельные этапы — `synthetic`, `threshold`, `apnea`, `mimic` и `long`. Перед `threshold` нужен `synthetic`. Файл `frozen_params.json` хранит обоснование выбора и контрольную сумму `frozen_config.json`. Приложение читает контрольный прогон `20261221-audit`. Создание другого прогона само по себе источник приложения не меняет.

Для проверки чисел из отчёта при пороге **0,60** откройте `mimic/mimic_by_split_kind_target_level.csv`. Выберите `test`, `ecg`, `neurokit` и `v2_ecg`. В этой таблице есть все пороги. В подробной таблице `mimic/mimic_per_window.csv.gz` сохранены только режим без браковки и четыре режима при **0,65**.

Для короткого прогона с выбранными параметрами используйте конфигурацию из созданного каталога. Для [проверки v1](docs/experiment-methods.md) укажите режим `legacy` явно.

```bash
pilot_dir="results/next/$(date +%Y%m%d-%H%M%S)-pilot"
python -m vkr pilot --config "$run_dir/frozen_config.json" --results-dir "$pilot_dir" --workers 2
python scripts/validate_results.py --results-dir "$pilot_dir/candidate" --pilot-only
```

Команда `python -m vkr batch` использует каталог, конфигурацию и режим пилота. После полного запуска проверьте результаты без `--pilot-only`.

</details>

<details>
<summary>Проверить архив v2 и восстановить локальные файлы</summary>

```bash
python scripts/validate_results.py --results-dir results/v2/20261219-v2/baseline
python scripts/validate_results.py --results-dir results/v2/20261219-v2/candidate
```

[Методика](docs/experiment-methods-v2.md) и [таблицы](docs/results/v2/20261219-v2/report/) относятся к прогону от 19 декабря. Код этого опыта сохранён в коммите `93fb21c`.

`python -m vkr repair` использует [контрольные суммы](configs/physionet.sha256). Для уже скачанных файлов есть вариант `python -m vkr repair --from-dir "$HOME/Downloads"`. Сегмент `3238451_0005` исключён из-за несоответствия размера заголовку.

</details>

## Источники данных

- [Apnea-ECG](https://physionet.org/content/apnea-ecg/1.0.0/), DOI 10.13026/C23W2R, ODC-By 1.0.
- [MIMIC-III Waveform Database Matched Subset](https://physionet.org/content/mimic3wdb-matched/1.0/), DOI 10.13026/c2294b, ODbL 1.0.
