# Исходное состояние (baseline snapshot)

Снято: 2026-12-19T11:02:32.018095+00:00

## Git

- HEAD: `57ef8552fcce4bf4e6b11504ac6e57f83f38fbaf` (`57ef855`), ветка `main`
- `git status --porcelain`:
  - `?? docs/todo-audit.md`
  - `?? docs/v2-spec.md`

## Окружение и версии

- Python 3.14.3, uv 0.10.4 (079e3fd05 2026-02-17)
- wfdb 4.3.1, neurokit2 0.3.0, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, matplotlib 3.11.2
- pytest 9.0.2, ruff 0.15.2, mypy 1.19.1
- Свободно на диске: 155.9G

## Конфигурация

- seed: `20261219`
- config_sha256: `0ed261494cf4087b07f83f507382299b227c3032e6c6d2298b6a2643c142f8f9`
- config: `{"seed": 20261219, "pilot": "3805787_0212", "development": "p000107", "channels": ["II", "PLETH"], "rates": [100, 125], "seconds": 30, "bands": [[0.5, 35], [0.4, 8]], "hf": [35, 10], "flat": 0.35, "rail": 0.08, "drift": 0.55, "high": 0.18, "similarity": 0.65, "threshold": 0.65, "tolerance_ms": 100, "levels": [0.25, 0.55, 0.85], "sources": 3, "context_s": 5}`

## Объём данных

- MIMIC: 15 записей, из них пригодных 10; сегментов 1133
- Apnea-ECG: 70 записей
- Окон: pilot 1789, batch 122759 (MIMIC 53941, Apnea-ECG 68818)
- Размер `../data`: 2.7G (2949410824 байт, 2139 файлов)
- Размер `results`: 461.1M (483453591 байт, 2789 файлов)

## Проверки

- SHA-256: 20/20 OK, failed=0, all_ok=True
- `scripts/validate_results.py`: returncode=0
  - `pilot RR 12695 принято 10274`
  - `batch RR 267613 принято 166976`
  - `{('xqrs', 'peaks'): 4815922, ('xqrs', 'rr'): 4814518, ('xqrs', 'accepted'): 3181787, ('neurokit', 'peaks'): 4612328, ('neurokit', 'rr'): 4610960, ('neurokit', 'accepted'): 3987731}`
- `pytest -q`: returncode=0, 18 passed, 3 warnings in 2.31s
- `ruff check`: returncode=0, All checks passed!
- `ruff format --check`: returncode=0, 15 files already formatted
- `mypy src`: returncode=0, Success: no issues found in 11 source files

## Полная таблица Apnea-ECG

| Метод | Этап | Ориентир | Выдано RR | Сопоставлено RR | Сумма abs, мс | >50 мс | Покрытие | MAE, мс | >50 доля |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| neurokit | before | 2270372 | 2307865 | 2219759 | 8900040 | 9708 | 97.77% | 4.01 | 0.437% |
| neurokit | after | 2270372 | 1749289 | 1731648 | 5992190 | 1413 | 76.27% | 3.46 | 0.082% |
| xqrs | before | 2270372 | 2434939 | 2065480 | 48403800 | 489670 | 90.98% | 23.43 | 23.707% |
| xqrs | after | 2270372 | 891293 | 828498 | 2451610 | 635 | 36.49% | 2.96 | 0.077% |

Совпадение с docs/experiment-methods.md: **True**

## Расхождения

Не обнаружены: все 20 контрольных сумм OK, validate_results.py, pytest, ruff и mypy успешны, таблица Apnea-ECG совпала с ориентиром.
