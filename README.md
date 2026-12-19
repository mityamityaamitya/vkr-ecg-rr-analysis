# ВКР — код

Репозиторий под код ВКР «Анализ длительных записей физиологической активности».

## Данные

Лежат рядом, в `../data/` (в git не попадают, см. `.gitignore`):

- `../data/apnea-ecg/` — Apnea-ECG Database, 70 записей ЭКГ 100 Гц по 6,75–9,62 ч; у 8 записей есть SpO2 и дыхание; `.apn` — аннотации апноэ (35 learning), `.qrs` — машинные QRS-аннотации (все 70, не выверены).
- `../data/mimic3wdb-matched/` — подвыборка MIMIC-III WDB Matched Subset: 4 пациента, 15 записей (8,6–114,4 ч), 125 Гц, ЭКГ + PPG (`PLETH`), у части записей также RESP/ABP; numerics в `*n.hea`/`*n.dat`.

Полная MIMIC-III WDB Matched Subset — 2,4 ТБ, скачана подвыборка (~2,2 ГБ).

## Структура

```
code/
├── README.md
├── requirements.txt
├── docs/
│   ├── todo-analysis.md   # разбор TODO и что делать с БД
│   └── inventory.csv      # инвентаризация записей (генерируется скриптом)
└── scripts/
    └── inventory.py       # разбор WFDB-заголовков без wfdb
```

## Быстрый старт

```bash
cd code
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# инвентаризация записей по заголовкам
python3 scripts/inventory.py ../data -o docs/inventory.csv
```

## Лицензии и цитирование

- Apnea-ECG: Open Data Commons Attribution License v1.0, DOI 10.13026/C23W2R.
- MIMIC-III WDB Matched Subset: Open Data Commons Open Database License v1.0, DOI 10.13026/c2294b.
