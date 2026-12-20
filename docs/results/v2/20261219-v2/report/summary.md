# Компактные агрегаты финальных прогонов v2 (20261219-v2)

Сырые волны, сигналы и данные пациентов здесь не публикуются. Полные локальные результаты — в `results/v2/20261219-v2/`.

## Манифесты и конфигурация

- Сводный манифест: `results/v2/20261219-v2/manifest.json`
- Baseline: `results/v2/20261219-v2/baseline/manifest.json` (status=ok)
- Candidate: `results/v2/20261219-v2/candidate/manifest.json` (status=ok)
- Порог accept_threshold: 0.75 (legacy threshold: 0.65)
- SHA-256 файла `configs/v2.json`: `3a4c9fb12d65612f6af9ca592a548ae080d4bb011b0ff5208567cd4884e97393`
- Канонический config_hash в манифестах: `165d80753a9502d674fa2e164dbd1f3c186561b21d6afb68f5de2fc9333bfab6`
- Критерий выбора: min_coverage=0.85, selected_errors=1505, selected_coverage=0.8613861386138614

## Счётчики выбранных окон (pilot/batch RR)

| Этап | Режим | RR | Принято | Review | Reject | review_share |
|---|---|---:|---:|---:|---:|---:|
| baseline | pilot | 12695 | 10274 | 0 | 0 | 0.0000 |
| baseline | batch | 267613 | 166976 | 0 | 0 | 0.0000 |
| candidate | pilot | 12695 | 8191 | 4372 | 132 | 0.3444 |
| candidate | batch | 267613 | 118232 | 138907 | 10474 | 0.5191 |

## Apnea-ECG: полные записи (машинные метки N)

| Этап | Метод | Фаза | Выдано | Сопоставлено | Покрытие | MAE, мс | >50 мс | wrong | review_share |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | neurokit | after | 1749289 | 1731648 | 0.7627 | 3.4604 | 0.0008 | 0.0109 | 0.0000 |
| baseline | neurokit | before | 2307865 | 2219759 | 0.9777 | 4.0095 | 0.0044 | 0.0424 | 0.0000 |
| baseline | xqrs | after | 891293 | 828498 | 0.3649 | 2.9591 | 0.0008 | 0.0712 | 0.0000 |
| baseline | xqrs | before | 2434939 | 2065480 | 0.9098 | 23.4346 | 0.2371 | 0.3528 | 0.0000 |
| candidate | neurokit | after | 1091973 | 1085652 | 0.4782 | 3.3874 | 0.0003 | 0.0061 | 0.5051 |
| candidate | neurokit | before | 2307865 | 2219759 | 0.9777 | 4.0095 | 0.0044 | 0.0424 | 0.0000 |
| candidate | xqrs | after | 539133 | 523681 | 0.2307 | 2.7398 | 0.0003 | 0.0289 | 0.7710 |
| candidate | xqrs | before | 2434939 | 2065480 | 0.9098 | 23.4346 | 0.2371 | 0.3528 | 0.0000 |

## Apnea-ECG: выбранные окна (420)

| Этап | Метод | Выдано | Сопоставлено | Покрытие | MAE, мс | >50 мс | wrong | review_share |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | neurokit | 7253 | 6888 | 0.6289 | 3.7500 | 0.0010 | 0.0513 | 0.0000 |
| baseline | xqrs | 3989 | 3198 | 0.2920 | 3.6679 | 0.0034 | 0.2011 | 0.0000 |
| candidate | neurokit | 4240 | 4105 | 0.3748 | 3.5128 | 0.0000 | 0.0318 | 0.5510 |
| candidate | xqrs | 2465 | 2138 | 0.1952 | 3.1993 | 0.0005 | 0.1331 | 0.7447 |

## Синтетика: ключевые случаи (fs=100; fs=125 совпадает по решениям)

| Случай | Этап | Выдано | Сопоставлено | Покрытие | wrong | review |
|---|---|---:|---:|---:|---:|---:|
| deleted_peak | legacy | 34 | 33 | 0.9429 | 0.0294 | 0 |
| deleted_peak | v2 | 33 | 33 | 0.9429 | 0.0000 | 0 |
| two_misses | legacy | 33 | 31 | 0.8857 | 0.0606 | 0 |
| two_misses | v2 | 31 | 31 | 0.8857 | 0.0000 | 0 |
| inserted_false_peak | legacy | 34 | 34 | 0.9714 | 0.0000 | 0 |
| inserted_false_peak | v2 | 34 | 34 | 0.9714 | 0.0000 | 0 |
| irregular_rhythm | legacy | 35 | 35 | 1.0000 | 0.0000 | 0 |
| irregular_rhythm | v2 | 35 | 35 | 1.0000 | 0.0000 | 0 |
| single_long_interval | legacy | 35 | 35 | 1.0000 | 0.0000 | 0 |
| single_long_interval | v2 | 34 | 34 | 0.9714 | 0.0000 | 1 |
| amplitude_change | legacy | 35 | 35 | 1.0000 | 0.0000 | 0 |
| amplitude_change | v2 | 35 | 35 | 1.0000 | 0.0000 | 0 |
| inversion | legacy | 35 | 35 | 1.0000 | 0.0000 | 0 |
| inversion | v2 | 35 | 35 | 1.0000 | 0.0000 | 0 |
| polarity_variation | legacy | 22 | 22 | 0.6111 | 0.0000 | 0 |
| polarity_variation | v2 | 22 | 22 | 0.6111 | 0.0000 | 14 |
| block_edge | legacy | 33 | 33 | 0.9429 | 0.0000 | 0 |
| block_edge | v2 | 33 | 33 | 0.9429 | 0.0000 | 2 |

## MIMIC: own_clean и PPG (447 окон, 154 сценария на окно)

| Метод | Режим | Выдано | Сопоставлено | Покрытие | MAE, мс | >50 мс | Несопоставлено принято | review_share |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| neurokit | no_rejection | 1793726 | 1725454 | 0.9035 | 1.0241 | 0.0022 | 68272 | 0.0000 |
| neurokit | legacy | 1533151 | 1514270 | 0.7929 | 0.4867 | 0.0001 | 18881 | 0.0000 |
| neurokit | v2_ecg | 1339750 | 1337048 | 0.7001 | 0.3822 | 0.0000 | 2702 | 0.2187 |
| neurokit | v2_ppg | 1269617 | 1267525 | 0.6637 | 0.3670 | 0.0000 | 2092 | 0.2573 |
| xqrs | no_rejection | 1897446 | 1778634 | 0.8876 | 1.3654 | 0.0118 | 118812 | 0.0000 |
| xqrs | legacy | 1576115 | 1531699 | 0.7643 | 0.2354 | 0.0005 | 44416 | 0.0000 |
| xqrs | v2_ecg | 1387248 | 1369216 | 0.6833 | 0.1800 | 0.0004 | 18032 | 0.2445 |
| xqrs | v2_ppg | 1315418 | 1298874 | 0.6482 | 0.1747 | 0.0003 | 16544 | 0.2821 |

## Три длинных случая (repro)

| Сегмент | Метод | RR, с | Legacy | v2 | Причины v2 |
|---|---|---:|---|---|---|
| 3346682_0003 | xqrs | 75.656 | accept (0.9725) | reject | flat, near_constant, low_variability, saturation, detector_disagreement, internal_candidate |
| 3034224_0060 | neurokit | 117.288 | accept (0.7898) | reject | detector_disagreement, internal_candidate |
| x30 | neurokit | 46.12 | accept (0.8663) | reject | flat, near_constant, low_variability, saturation, detector_disagreement, neighbor_deficit |

## Шумовая выборка и ручная разметка

- Окон выбрано: 447 (clean 300, noisy 147), дефицит: 3.
- Набор для ручной проверки: 48 окон, labels_available=False, статус: ожидает ручной разметки.

## Файлы

- `evaluation/{apnea,mimic,synthetic}/` и docs-копии — пересчитаны при финальном конфиге (v2 accept_threshold=0.75; legacy threshold=0.65).
- `apnea_full.csv`, `apnea_windows.csv`, `apnea_leave_one_out.csv` — пересчёт по финальным таблицам при пороге 0.75.
- `synthetic/summary.md`, `synthetic/summary.json` — синтетика при финальном конфиге.
- `ppg/summary.md`, `ppg/long_summary.md`, `ppg/frozen_params.json`, `ppg/threshold_criterion.json`, `ppg/threshold_grid.csv` — PPG, длинные записи и порог.
- `summary.csv` — три длинных случая и синтетические репро-случаи.
- `verification.json` — счётчики потоков и проверка групп.
- `manifest_summary.json`, `noise_totals.json`, `baseline_snapshot.md`.
