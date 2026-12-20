# Передача v2 (этап 6, P2)

## Что изменено

- `src/vkr/detection.py`: `METHODS = ["xqrs", "neurokit"]` — явный список запрошенных методов. При отсутствии `wfdb`/`neurokit2` запрошенный детектор даёт `ImportError` с понятным текстом; `energy`/`prominence` запускаются только по явному имени. `nk_quality` при отсутствии `neurokit2` тоже даёт `ImportError`, а не возвращает `{}`.
- `src/vkr/__main__.py`, `src/vkr/manifest.py`: манифесты по этапам. Для `pilot`/`batch` пишутся `results/v2/20261219-v2/baseline/manifest.json` и `candidate/manifest.json`, а также сводный `results/v2/20261219-v2/manifest.json` со ссылками и статусами обоих этапов. Манифест пишется только после успешного завершения; при падении этапа его манифест отсутствует.
- `tests/test_stage6.py`: новые интеграционные тесты — явная ошибка детектора без зависимости, манифесты по этапам и изоляция артефактов, отсутствие манифеста при сбое, потоковая обработка коротких блоков/NaN/плоских участков при 100 и 125 Гц, повторный запуск с тем же seed и разным числом workers, нулевое покрытие → «нет оценки», согласованность финальных результатов.
- `README.md`: добавлены команды v2 (`configs/v2.json`, `--results-dir`, `--run-id`, `--rejection-mode legacy/v2`, скрипты `reproduce_cases.py`, `sample_windows.py`, `evaluate_synthetic.py`, `evaluate_apnea.py`, `evaluate_mimic.py`, `select_threshold.py`, `evaluate_ppg.py`, `evaluate_long_mimic.py`, `review_set.py`, `validate_results.py`), пути к манифестам и отчёту.
- `docs/experiment-report-v2.md`: краткий отчёт v2.
- `docs/experiment-methods-v2.md`: отдельное приложение с формулами, знаменателями, признаками, порогами, выбором порога, выборкой и ограничениями.
- `results/v2/20261219-v2/{baseline,candidate,manifest.json,report/*}` и `docs/results/v2/20261219-v2/report/*`: финальные прогоны и компактные агрегаты без сырых волн и данных пациентов.
- Старые `results/tables/*`, `docs/results/checksums.sha256`, `../data`, `docs/todo-audit.md` не изменялись. Коммиты не делались.

## Команды финальных прогонов

Из каталога `code`:

```bash
export PYTHONPATH=src MPLCONFIGDIR="$PWD/.mpl"
source .venv/bin/activate

python -m vkr pilot --config configs/v2.json --results-dir results/v2/20261219-v2 --run-id 20261219-v2 --workers 8 --rejection-mode legacy
python -m vkr pilot --config configs/v2.json --results-dir results/v2/20261219-v2 --run-id 20261219-v2 --workers 8 --rejection-mode v2
python -m vkr batch --config configs/v2.json --results-dir results/v2/20261219-v2 --run-id 20261219-v2 --workers 8 --rejection-mode legacy
python -m vkr batch --config configs/v2.json --results-dir results/v2/20261219-v2 --run-id 20261219-v2 --workers 8 --rejection-mode v2
```

Дополнительно проверено: `pilot` с `--workers 1` для legacy и v2 даёт побайтно те же ключевые таблицы (`pilot_summary.csv`, `pilot_overall.csv`, `pilot_metrics.csv`, `pilot_curves.csv`, `pilot_groups.csv`, `pilot.json`), что и `--workers 8`.

## Результаты проверок

- `pytest -q`: **119 passed**, 3 warnings (предупреждения wfdb/pandas).
- `ruff check .`: **All checks passed!**
- `ruff format --check .`: **41 files already formatted**.
- `mypy src`: **Success: no issues found in 20 source files**.
- `python scripts/validate_results.py` (старые results): `pilot RR 12695 принято 10274`, `batch RR 267613 принято 166976`; потоковые счётчики совпадают с опубликованными.
- `python scripts/validate_results.py --results-dir results/v2/20261219-v2/baseline`: те же числа, что старые results; baseline legacy совпал с опубликованными числами Apnea-ECG (NeuroKit2 до 2 307 865 / 2 219 759 / 8 900 040 / 9 708, после 1 749 289 / 1 731 648 / 5 992 190 / 1 413; XQRS до 2 434 939 / 2 065 480 / 48 403 800 / 489 670, после 891 293 / 828 498 / 2 451 610 / 635).
- `python scripts/validate_results.py --results-dir results/v2/20261219-v2/candidate`: `pilot RR 12695 принято 8191 review 4372`, `batch RR 267613 принято 118232 review 138907`; счётчики потоков: XQRS peaks 4 815 922, rr 4 814 518, accepted 2 556 338, review 2 213 073; NeuroKit2 peaks 4 612 328, rr 4 610 960, accepted 3 021 889, review 1 509 951.
- `shasum -a 256 -c docs/results/checksums.sha256`: **20/20 OK**.
- Группы не пересекаются: в `batch_summary.csv` baseline и candidate каждый `group` имеет один `split`; `c05`/`c06` объединены в `c06`.
- Нулевое покрытие: `metrics_from_counts` при `matched=0` даёт `mae`/`over50` = `None`, статус «нет оценки»; тест в `tests/test_stage6.py`.
- Сводки `results/v2/20261219-v2/evaluation/{apnea,mimic,synthetic}/summary.json` и их копии в `docs/results/v2/20261219-v2/evaluation/` пересчитаны при финальном конфиге (`accept_threshold=0.75`). `evaluate_apnea.py` считает v2-решения блоками по 20 окон с контекстом `context_s`, как потоковый `batch`, поэтому полные записи и leave-one-out совпадают с финальным candidate-прогоном. `report/` синхронизирован с `evaluation/` (`apnea_full.csv`, `apnea_windows.csv`, `apnea_leave_one_out.csv`, `synthetic/*`, `summary.json`, `summary.md`). Legacy-этап по-прежнему использует `threshold=0.65`; `evaluation/mimic` содержит этапы `before/legacy/v2/v2_ecg`, а режим `v2_ppg` и сводная таблица MIMIC — в `ppg/summary.md` и `report/summary.md`.

## Манифесты, таблицы, рисунки

- Сводный манифест: `results/v2/20261219-v2/manifest.json` (статусы и ссылки на `baseline`/`candidate`).
- Манифесты этапов: `results/v2/20261219-v2/baseline/manifest.json`, `results/v2/20261219-v2/candidate/manifest.json`.
- Финальные таблицы: `results/v2/20261219-v2/baseline/tables/`, `results/v2/20261219-v2/candidate/tables/` (включая `pilot_*`, `batch_*`, потоки `batch/*.csv.gz`).
- Компактные агрегаты для Git: `docs/results/v2/20261219-v2/report/summary.md`, `summary.json`, `apnea_full.csv`, `apnea_windows.csv`, `apnea_leave_one_out.csv`, `synthetic/summary.md`, `ppg/summary.md`, `ppg/long_summary.md`, `ppg/frozen_params.json`, `ppg/threshold_criterion.json`, `ppg/threshold_grid.csv`, `summary.csv`, `verification.json`, `manifest_summary.json`, `noise_totals.json`, `baseline_snapshot.md`.
- Рисунки (агрегаты, без сырых волн): `docs/results/v2/20261219-v2/report/ppg/ppg_changes.png`, `threshold_vs_coverage_errors.png`; синтетические графики — локально в `results/v2/20261219-v2/report/synthetic/`.
- Отчёт: `docs/experiment-report-v2.md`; методика: `docs/experiment-methods-v2.md`.

## Статус критериев приёмки (rr-improvement-plan.md, 0–6)

| Раздел | Критерий | Статус |
|---|---|---|
| 0 | Сохранено исходное состояние, проверены 20 SHA-256, `validate_results.py`, тесты; воспроизведена таблица Apnea-ECG; зафиксированы версии/параметры/seed/HEAD/объём; добавлен выбор каталога результатов и манифест; два запуска не смешивают артефакты; сохранён legacy-режим сравнения | Выполнено: `baseline_snapshot.md`, манифесты по этапам, тесты изоляции, 20/20 OK, baseline совпал с опубликованными числами |
| 1 (P0) | Воспроизведены три сбоя до изменения алгоритма; регрессионные тесты на локальных записях и синтетике; нет проверок ID/дат в алгоритме; показаны старый сбой и новое решение; синтетика: удалённый пик, вставка, два пропуска, неравномерный ритм, единичный длинный интервал, перемена амплитуды, инверсия, край блока; 100 и 125 Гц; диагностические графики; второй детектор не выдан за истину | Выполнено: `repro/summary.csv`, `tests/test_regressions.py`, графики локально в `results/v2/20261219-v2/repro/`; три случая `reject` |
| 2 (P0) | Поиск пиков и решение по интервалам разделены; исходные пики не меняются; для RR сохранены начало/конец/длительность/решение/причины/признаки/legacy_score/версия/ppg_available; accept/reject/review; review не выдан; балл не вероятность; признаки на всём участке; разрывы на пропусках/границах/смене отведения; flat/near_constant/low_variability/saturation; пороги в секундах и относительно масштаба с учётом fs; пара равных отсчётов не бракует; причины и границы сохранены; локальная медиана/MAD соседей без самого интервала; дефицит соседей; почти двойной RR, сумма двух коротких, расхождение детекторов; одной длительности/нерегулярности недостаточно; внутренние кандидаты; лишний пик; без вымышленных пиков и склейки через отказ; коррекция — отдельным режимом, если реализована; общий код для окон и потока; решение не зависит от границы окна при одинаковом контексте; эталон/источник/сценарий/маска не передаются; приёмка: три длинных случая не принимаются, удалённый пик отмечен, нормальные соседи сохранены, контроль реальной вариабельности не штрафуется | Выполнено: `interval_rejection.py`, `structures.py`, `tests/test_interval_rejection.py`, `repro/summary.csv`; три случая `reject`; удалённый пик `reject`; неравномерный ритм `accept`; единичный длинный интервал `review`, не `reject`. Коррекция не реализована, исходные пики сохранены |
| 3 (P0) | Три способа проверки разделены: (1) известные пики — синтетика с заданными координатами, несколько частот, меняющийся ритм/форма, порча списка и волны, полная разметка считает несопоставленные принятые ошибками; (2) согласие с разметкой — отдельная команда, все 70 Apnea-ECG, ориентир 2 270 372 RR, машинные метки, старый/новый на одних предложениях, полные записи и окна отдельно, c05/c06 leave-one-out; (3) устойчивость MIMIC — искажённая ЭКГ против своих исходных, обезличенный набор окон для ручной проверки, загрузка меток/границ/согласование, явно указать отсутствие разметки; сопоставление 1:1 ±100 мс, RR только при соседстве, без повторного сопоставления, числители/знаменатели, «нет оценки» при пустом знаменателе | Выполнено: `evaluate_synthetic.py`, `evaluate_apnea.py`, `evaluate_mimic.py`, `review_set.py`, `evaluation_v2.py`; финальные числа при 0.75 — в `evaluation/`, `report/` и `ppg/summary.md`; `review_set`: 48 окон, `labels_available=false`, статус «ожидает ручной разметки» |
| 4 (P1) | Группы зафиксированы до настройки (`p000107` dev, остальные test); три сбоя — регрессия, не независимое доказательство; параметры не оптимизируются на итоговой выборке; связанные записи и варианты одного окна вместе; полные записи потоково; деление на 3 трети; до 10 чистых и 5 шумных окон на треть; воспроизводимо без возвращения; CSV со смещениями/группами/качеством/seed; дефицит показан; пилот времени/памяти; волны не размножаются; контроль + 4 сценария; contact: flat/near_constant/saturation/step/partial; motion: положение/частота/длительность; breathing: частота/фаза; weak: отношение полезной/фон; фактический SNR; длительность/доля выпадений; край окна и пересечение пика; каналы ecg/ppg/both; PPG-only исключён из общей оценки; одинаковая ЭКГ → одинаковые пики; старый/новый на идентичных реализациях | Выполнено: `sampling.py`, `sample_windows.py`, `noise.py`, `configs/v2.json`; 447 окон (300 чистых, 147 шумных, дефицит 3); `identity_check` — 0 расхождений; `tests/test_noise_v2.py` |
| 5 (P1) | Сравнение режимов no_rejection/legacy/v2_ecg/v2_ppg на одной ЭКГ и пиках; длинные записи MIMIC; задержка PPG по надёжным соседям без повторного использования импульса; плохая/отсутствующая PPG → режим ЭКГ; сохранены изменения решений, причины, правильные/ошибочные изменения; Se/PPV/F1 до браковки; issued/proposed, coverage, MAE, >50 мс, несопоставленные принятые; wrong среди всех выданных при полном эталоне; полный отказ не прячется; сетка порогов 0.65/0.85 и no_rejection; выбор на dev по заранее записанному критерию; минимум покрытия обоснован до прогона; параметры заморожены, хеш записан; результаты по пациенту/типу шума/каналу/интенсивности; dev/test; среднее по записям и суммы по интервалам; варианты одного окна не независимы; при отсутствии улучшения сохранён контроль и описан компромисс | Выполнено: `evaluate_ppg.py`, `evaluate_long_mimic.py`, `select_threshold.py`, `ppg/summary.md`, `ppg/long_summary.md`, `ppg/frozen_params.json`, `ppg/threshold_criterion.json`; порог 0.75; PPG не помогла, рекомендуется `v2_ecg`; компромисс — меньше ошибок среди выданных, но меньше покрытия и больше review |
| 6 (P2) | Общая фильтрация вынесена из visualization; параметры в проверяемой конфигурации с единицами; типизированные структуры на границах; запрошенный детектор не подменяется молча; ясная ошибка при отсутствии зависимости; альтернативы явно; рефакторинг ограничен; pytest/ruff/format/mypy; проверка потоков и интеграционные тесты (короткие блоки, NaN, плоские участки, оба fs, тот же seed и другое число workers, отсутствие пересечения групп, нулевое покрытие, совпадение счётчиков с таблицами); повторно проверены контрольные суммы; baseline сравнен с опубликованными числами; README с командами; отдельное приложение с формулами/знаменателями/ограничениями; краткий отчёт с примером, цифрами до/после, потерями покрытия и оставшимися ошибками; указаны выводы, зависящие от машинных меток; без журнала установки и без сырых волн/данных пациентов; передача со списком изменений, командами, проверками, путями, статусами, нерешёнными вопросами и четырьмя ответами | Выполнено: `signal_processing.py`, `config.py`, `structures.py`, `detection.py`, `tests/test_stage6.py`, `README.md`, `docs/experiment-report-v2.md`, `docs/experiment-methods-v2.md`, этот файл; проверки ниже |

## Ответы на четыре вопроса

**1. Исправлены ли три случая?** Да, все три переведены в `reject`:
- `3346682_0003` (XQRS, RR 75,656 с): legacy `accept` 0,9725 → v2 `reject`, причины `flat|near_constant|low_variability|saturation|detector_disagreement|internal_candidate`.
- `3034224_0060` (NeuroKit2, RR 117,288 с): legacy `accept` 0,7898 → v2 `reject`, причины `detector_disagreement|internal_candidate`.
- `x30` (NeuroKit2, RR 46,120 с): legacy `accept` 0,8663 → v2 `reject`, причины `flat|near_constant|low_variability|saturation|detector_disagreement|neighbor_deficit`.

**2. Сколько правильных RR потеряно на известной истине?**
- Синтетика (известные пики, 100 и 125 Гц): на удалённом пике, двух пропусках и вставке ложного пика v2 не теряет правильные RR — покрытие не меняется (94,29%, 88,57%, 97,14%), `wrong` на удалённом пике 2,94% → 0%, на двух пропусках 6,06% → 0%, на вставке 0% → 0%. Контроль: единичный длинный интервал без потери сигнала уходит в `review` (1 правильный RR не выдан, но не отклонён); на краю блока 2 интервала в `review`; при смене полярности и legacy, и v2 принимают 22 из 36 (v2 переводит 14 в `review`).
- Apnea-ECG (полные записи, машинные метки): покрытие NeuroKit2 legacy 76,27% → v2 47,82% (−28,45 п.п., минус 645 996 сопоставленных RR); XQRS 36,49% → 23,07% (−13,43 п.п., минус 304 817). `wrong` среди выданных: NeuroKit2 1,09% → 0,61%, XQRS 7,12% → 2,89%. `review_share` v2: 50,51% и 77,10%.
- MIMIC `own_clean` (447 окон, 154 сценария): покрытие NeuroKit2 legacy 79,29% → v2_ecg 70,01% (−9,28 п.п.); XQRS 76,43% → 68,33% (−8,10 п.п.). Это изменение относительно собственных исходных пиков, не истинная точность.

**3. Помогла ли PPG?** Нет. При переходе `v2_ecg → v2_ppg` у NeuroKit2 614 ограничений `accept→review` правильные и 114 052 ошибочные (99,46% ошибочных); у XQRS — 1 593 правильных и 115 446 ошибочных (98,64%). PPG снижает несопоставленные принятые и MAE, но теряет покрытие и повышает `review`. Рекомендуется `v2_ecg`; `v2_ppg` по умолчанию не включается.

**4. Какой порог рекомендуется?** **0,75**, заморожен в `results/v2/20261219-v2/ppg/frozen_params.json`. Критерий: минимум ошибок на размеченной синтетике при покрытии не ниже 0,85; выбрано 1505 ошибок при покрытии 0,8614. SHA-256 файла `configs/v2.json` — `3a4c9fb12d65612f6af9ca592a548ae080d4bb011b0ff5208567cd4884e97393`; канонический `config_hash` в манифестах — `165d80753a9502d674fa2e164dbd1f3c186561b21d6afb68f5de2fc9333bfab6`.

## Нерешённые вопросы

- Нет проверенной ручной разметки: `review_set` (48 окон) имеет `labels_available=false`; независимая оценка истинной точности не заявляется. Нужна ручная разметка и повторная оценка на ней.
- Высокая доля `review` на реальных данных (50,51% NeuroKit2 и 77,10% XQRS на полных Apnea-ECG; 34,44% pilot и 51,91% batch на выбранных окнах) — следствие порога 0,75 и распределения старого балла. Нужно решить, как обрабатывать `review` (отдельная очередь или другой порог) и какой компромисс покрытие/ошибки приемлем.
- Насыщение на промежуточных уровнях (не на глобальных рельсах), смена полярности, ступенька и частичный контакт остаются ограничениями.
- Порог: legacy использует `threshold=0.65`, v2 — `rejection_v2.accept_threshold=0.75`. Все `evaluation/{apnea,mimic,synthetic}` и их docs-копии пересчитаны при 0.75; `report/` синхронизирован с ними. `evaluation/mimic` не содержит режим `v2_ppg` (только `before/legacy/v2/v2_ecg`); `v2_ppg` — в `ppg/summary.md` и `report/summary.md`.
- Длинные записи MIMIC не имеют истинной разметки; там показаны только решения и изменения решений.
- Коррекция (вставка/удаление пика) не реализована; исходные пики сохраняются.
- Выводы по Apnea-ECG зависят от машинных меток N; выводы по MIMIC `own_clean` — относительные, не истинная точность.
