"""Тесты подготовки слепой копии набора и проверки слепоты."""

from __future__ import annotations

import csv
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from vkr.review import KEY_COLUMNS, SESSION_LABEL_COLUMNS
from vkr.review_prepare import (
    BLIND_WINDOW_COLUMNS,
    prepare_blind_copy,
    prepare_demo_copy,
    sha256_file,
    validate_blind,
)

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_csv(path: Path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def _make_source(
    tmp_path: Path,
    *,
    n: int = 4,
    overlap: bool = False,
    missing_signal: bool = False,
    bad_shape: bool = False,
) -> Path:
    source = tmp_path / "source"
    source.mkdir(parents=True)
    windows_rows = []
    key_rows = []
    arrays: dict[str, np.ndarray] = {}
    for index in range(n):
        window_id = f"W{index + 1:04d}"
        fs = 100 if index % 2 == 0 else 125
        duration_s = 1.0
        n_samples = int(round(fs * duration_s))
        record = f"rec{index // 2}"
        segment = f"seg{index // 2}"
        segment_offset = 1000
        start = 1000 + (index % 2) * 2000
        if overlap and index == 1:
            start = 1000
        stop = start + n_samples
        windows_rows.append(
            {
                "window_id": window_id,
                "split": "dev" if index % 2 == 0 else "test",
                "fs": fs,
                "duration_s": duration_s,
                "channels": "ecg+ppg",
                "category": "clean" if index % 2 == 0 else "noisy",
                "reason": "" if index % 2 == 0 else "flat",
            }
        )
        key_rows.append(
            {
                "window_id": window_id,
                "patient": f"p{index // 2}",
                "record": record,
                "split": "dev" if index % 2 == 0 else "test",
                "third": index % 3,
                "category": "clean" if index % 2 == 0 else "noisy",
                "reason": "" if index % 2 == 0 else "flat",
                "segment": segment,
                "segment_offset": segment_offset,
                "start": start,
                "stop": stop,
                "local_start": start - segment_offset,
                "local_stop": stop - segment_offset,
                "fs": fs,
                "duration_s": duration_s,
            }
        )
        ecg = np.linspace(0.0, 1.0, n_samples)
        ppg = np.linspace(0.0, 2.0, n_samples)
        if bad_shape and index == 0:
            ecg = np.linspace(0.0, 1.0, n_samples + 1)
        arrays[f"{window_id}_ecg"] = ecg
        if not (missing_signal and index == 0):
            arrays[f"{window_id}_ppg"] = ppg
    _write_csv(
        source / "windows.csv",
        windows_rows,
        [
            "window_id",
            "split",
            "fs",
            "duration_s",
            "channels",
            "category",
            "reason",
        ],
    )
    _write_csv(source / "key.csv", key_rows, KEY_COLUMNS)
    np.savez_compressed(source / "signals.npz", **arrays)
    (source / "summary.json").write_text(
        json.dumps(
            {
                "seed": 20261219,
                "per_stratum": 4,
                "strata": ["split", "category", "third"],
                "selection_rule": "тестовая выборка",
                "n_windows": n,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return source


def _prepared(tmp_path: Path, name: str = "run") -> tuple[Path, Path]:
    source = _make_source(tmp_path, n=4)
    out = tmp_path / name
    prepare_blind_copy(source, out, run_id=name, expected_windows=4)
    return source, out


def test_prepare_blind_copy_structure_and_validation(tmp_path):
    source = _make_source(tmp_path, n=4)
    source_files = [
        "windows.csv",
        "key.csv",
        "signals.npz",
        "summary.json",
    ]
    before = {name: sha256_file(source / name) for name in source_files}
    out = tmp_path / "run"
    manifest = prepare_blind_copy(
        source,
        out,
        run_id="test-run",
        expected_windows=4,
        command=[".venv/bin/python", "scripts/review_set.py", "prepare-blind"],
    )
    assert manifest["status"] == "ok"
    assert manifest["run_id"] == "test-run"
    assert manifest["seed"] == 20261219
    assert manifest["params"]["n_windows"] == 4
    assert manifest["input_checksums"]
    assert manifest["output_checksums"]
    assert all(not Path(path).is_absolute() for path in manifest["paths"].values())
    assert all(not Path(path).is_absolute() for path in manifest["input_checksums"])
    assert all(not Path(path).is_absolute() for path in manifest["output_checksums"])

    with (out / "blind" / "windows.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == BLIND_WINDOW_COLUMNS
        blind_rows = list(reader)
    assert [row["window_id"] for row in blind_rows] == [
        "W0001",
        "W0002",
        "W0003",
        "W0004",
    ]
    assert all(set(row) == set(BLIND_WINDOW_COLUMNS) for row in blind_rows)

    with np.load(out / "blind" / "signals.npz") as archive:
        blind_keys = set(archive.files)
    assert blind_keys == {f"W{i:04d}_ecg" for i in range(1, 5)}
    assert not any("ppg" in key for key in blind_keys)

    assert sha256_file(out / "private" / "key.csv") == before["key.csv"]
    with np.load(out / "private" / "ppg.npz") as archive:
        ppg_keys = set(archive.files)
    assert ppg_keys == {f"W{i:04d}_ppg" for i in range(1, 5)}

    validation = json.loads((out / "private" / "validation.json").read_text())
    assert validation["ok"] is True
    assert validation["n_windows"] == 4
    assert validation["overlaps"] == []
    assert validation["fs"]["distribution"] == {"100": 2, "125": 2}
    assert validation["signals"]["ecg"]["count"] == 4
    assert validation["signals"]["ppg"]["count"] == 4
    assert validation["distributions"]["by_split"] == {"dev": 2, "test": 2}
    assert validation["distributions"]["by_category"] == {
        "clean": 2,
        "noisy": 2,
    }
    assert validation["distributions"]["by_patient"] == {"p0": 2, "p1": 2}
    assert validation["distributions"]["by_record"] == {"rec0": 2, "rec1": 2}

    for reviewer in ("reviewer1", "reviewer2"):
        reviewer_dir = out / "reviewers" / reviewer
        assert (reviewer_dir / "README.md").exists()
        with (reviewer_dir / "labels_template.csv").open(newline="") as stream:
            reader = csv.DictReader(stream)
            assert reader.fieldnames == SESSION_LABEL_COLUMNS
            template_rows = list(reader)
        assert [row["window_id"] for row in template_rows] == [
            "W0001",
            "W0002",
            "W0003",
            "W0004",
        ]
        assert all(
            row["reviewer"] == "" and row["status"] == "" for row in template_rows
        )

    instruction = (out / "instruction.md").read_text()
    assert "R-пик" in instruction
    assert "PPG" in instruction
    assert "unreadable" in instruction

    assert {name: sha256_file(source / name) for name in source_files} == before
    result = validate_blind(out, source_dir=source, expected_windows=4)
    assert result["ok"] is True
    assert result["errors"] == []
    assert result["n_windows"] == 4


def test_prepare_refuses_existing_out_dir(tmp_path):
    source = _make_source(tmp_path, n=4)
    out = tmp_path / "run"
    out.mkdir()
    (out / "old.txt").write_text("old")
    with pytest.raises(ValueError, match="не пуст"):
        prepare_blind_copy(source, out, expected_windows=4)


def test_prepare_rejects_overlap(tmp_path):
    source = _make_source(tmp_path, n=4, overlap=True)
    with pytest.raises(ValueError, match="пересекаются"):
        prepare_blind_copy(source, tmp_path / "run", expected_windows=4)


def test_prepare_rejects_missing_signal(tmp_path):
    source = _make_source(tmp_path, n=4, missing_signal=True)
    with pytest.raises(ValueError, match="нет PPG"):
        prepare_blind_copy(source, tmp_path / "run", expected_windows=4)


def test_prepare_rejects_bad_shape(tmp_path):
    source = _make_source(tmp_path, n=4, bad_shape=True)
    with pytest.raises(ValueError, match="форма"):
        prepare_blind_copy(source, tmp_path / "run", expected_windows=4)


def test_prepare_demo_copy_creates_synthetic_valid_run(tmp_path):
    out = tmp_path / "demo"
    manifest = prepare_demo_copy(
        out,
        n_windows=5,
        fs=100,
        duration_s=10.0,
        seed=7,
    )
    assert manifest["stage"] == "prepare_demo_review"
    assert manifest["synthetic"] is True
    peaks = manifest["params"]["demo_peaks"]
    assert len(peaks) == 5
    result = validate_blind(out, expected_windows=5)
    assert result["ok"] is True, result["errors"]
    with (out / "blind" / "windows.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["window_id"] for row in rows] == [
        "W0001",
        "W0002",
        "W0003",
        "W0004",
        "W0005",
    ]
    for row in rows:
        window_id = row["window_id"]
        n_samples = int(round(float(row["fs"]) * float(row["duration_s"])))
        assert peaks[window_id]
        assert all(0 <= int(peak) < n_samples for peak in peaks[window_id])
    with np.load(out / "blind" / "signals.npz") as archive:
        assert all(name.endswith("_ecg") for name in archive.files)
        assert len(archive.files) == 5

    with pytest.raises(ValueError, match="уже существует"):
        prepare_demo_copy(out, n_windows=5)
    other = tmp_path / "other"
    other.mkdir()
    (other / "file.txt").write_text("не демо")
    with pytest.raises(ValueError, match="не-демонстрационный"):
        prepare_demo_copy(other, force=True)


def test_validate_blind_detects_forbidden_column(tmp_path):
    source, out = _prepared(tmp_path)
    path = out / "blind" / "windows.csv"
    rows = list(csv.DictReader(path.open()))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*BLIND_WINDOW_COLUMNS, "patient"])
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "patient": "p0"})
    result = validate_blind(out, source_dir=source, expected_windows=4)
    assert result["ok"] is False
    assert any(
        "заголовок" in error or "запрещённые поля" in error
        for error in result["errors"]
    )


def test_validate_blind_detects_ppg_in_blind(tmp_path):
    source, out = _prepared(tmp_path)
    path = out / "blind" / "signals.npz"
    with np.load(path) as archive:
        arrays = {name: np.asarray(archive[name]) for name in archive.files}
    arrays["W0001_ppg"] = np.zeros(100)
    np.savez_compressed(path, **arrays)
    result = validate_blind(out, source_dir=source, expected_windows=4)
    assert result["ok"] is False
    assert any("PPG" in error or "ppg" in error for error in result["errors"])


def test_validate_blind_detects_labels_in_blind(tmp_path):
    source, out = _prepared(tmp_path)
    (out / "blind" / "labels.csv").write_text("window_id\nW0001\n")
    result = validate_blind(out, source_dir=source, expected_windows=4)
    assert result["ok"] is False
    assert any(
        "только windows.csv" in error or "метки" in error for error in result["errors"]
    )


def test_validate_blind_detects_reordered_windows(tmp_path):
    source, out = _prepared(tmp_path)
    path = out / "blind" / "windows.csv"
    rows = list(csv.DictReader(path.open()))
    rows[0], rows[1] = rows[1], rows[0]
    _write_csv(path, rows, BLIND_WINDOW_COLUMNS)
    result = validate_blind(out, source_dir=source, expected_windows=4)
    assert result["ok"] is False
    assert any("порядок" in error or "подряд" in error for error in result["errors"])


def test_validate_blind_detects_missing_private_key(tmp_path):
    source, out = _prepared(tmp_path)
    (out / "private" / "key.csv").unlink()
    result = validate_blind(out, source_dir=source, expected_windows=4)
    assert result["ok"] is False
    assert any("private/key.csv" in error for error in result["errors"])


def test_validate_blind_detects_forbidden_token_in_values(tmp_path):
    source, out = _prepared(tmp_path)
    path = out / "blind" / "windows.csv"
    rows = list(csv.DictReader(path.open()))
    rows[0]["window_id"] = "patient1"
    _write_csv(path, rows, BLIND_WINDOW_COLUMNS)
    result = validate_blind(out, source_dir=source, expected_windows=4)
    assert result["ok"] is False
    assert any("запрещённые подстроки" in error for error in result["errors"])


def test_cli_prepare_and_validate(tmp_path, capsys):
    script = _load_script("review_set.py")
    source = _make_source(tmp_path, n=4)
    out = tmp_path / "run"
    code = script.main(
        [
            "prepare-blind",
            "--source",
            str(source),
            "--out-dir",
            str(out),
            "--expected-windows",
            "4",
            "--run-id",
            "cli-run",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["run_id"] == "cli-run"
    code = script.main(
        [
            "validate-blind",
            "--run-dir",
            str(out),
            "--source",
            str(source),
            "--expected-windows",
            "4",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    shutil.copyfile(out / "blind" / "windows.csv", out / "blind" / "copy.csv")
    code = script.main(
        [
            "validate-blind",
            "--run-dir",
            str(out),
            "--source",
            str(source),
            "--expected-windows",
            "4",
        ]
    )
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False


def test_prepare_48_windows_default(tmp_path):
    source = _make_source(tmp_path, n=48)
    out = tmp_path / "run48"
    manifest = prepare_blind_copy(source, out)
    assert manifest["params"]["n_windows"] == 48
    result = validate_blind(out, source_dir=source)
    assert result["ok"] is True
    assert result["n_windows"] == 48


def test_validate_blind_detects_forbidden_signal_key(tmp_path):
    source, out = _prepared(tmp_path)
    path = out / "blind" / "signals.npz"
    with np.load(path) as archive:
        arrays = {name: np.asarray(archive[name]) for name in archive.files}
    arrays["patient_ecg"] = np.zeros(100)
    np.savez_compressed(path, **arrays)
    result = validate_blind(out, source_dir=source, expected_windows=4)
    assert result["ok"] is False
    assert any("запрещённые ключи" in error for error in result["errors"])


def test_validate_blind_detects_tampered_checksum(tmp_path):
    source, out = _prepared(tmp_path)
    path = out / "blind" / "windows.csv"
    path.write_text(path.read_text() + "\n")
    result = validate_blind(out, source_dir=source, expected_windows=4)
    assert result["ok"] is False
    assert any("SHA-256" in error for error in result["errors"])


def test_validate_blind_copy_checksums_relative_to_run_dir(tmp_path):
    source, out = _prepared(tmp_path)
    assert validate_blind(out, source_dir=source, expected_windows=4)["ok"] is True

    copy = tmp_path / "copy"
    shutil.copytree(out, copy)
    assert validate_blind(copy, source_dir=source, expected_windows=4)["ok"] is True

    signals_path = copy / "blind" / "signals.npz"
    with np.load(signals_path) as archive:
        arrays = {name: np.asarray(archive[name]) for name in archive.files}
    arrays["W0001_ecg"] = arrays["W0001_ecg"].copy()
    arrays["W0001_ecg"][0] += 1.0
    np.savez_compressed(signals_path, **arrays)
    result = validate_blind(copy, source_dir=source, expected_windows=4)
    assert result["ok"] is False
    assert any("SHA-256" in error for error in result["errors"])

    manifest_path = copy / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for key in list(manifest["output_checksums"]):
        if key.endswith("blind/signals.npz"):
            manifest["output_checksums"][key] = sha256_file(signals_path)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    result_content = validate_blind(copy, source_dir=source, expected_windows=4)
    assert result_content["ok"] is False
    assert any("не совпадает с исходным" in error for error in result_content["errors"])

    copy_windows = tmp_path / "copy_windows"
    shutil.copytree(out, copy_windows)
    windows_path = copy_windows / "blind" / "windows.csv"
    rows = list(csv.DictReader(windows_path.open()))
    rows[0]["duration_s"] = "2.0"
    _write_csv(windows_path, rows, BLIND_WINDOW_COLUMNS)
    result_windows = validate_blind(copy_windows, source_dir=source, expected_windows=4)
    assert result_windows["ok"] is False
    assert any("SHA-256" in error for error in result_windows["errors"])


def test_validate_blind_rejects_checksum_path_outside_run_dir(tmp_path):
    source, out = _prepared(tmp_path)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["output_checksums"]["../outside.txt"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    result = validate_blind(out, source_dir=source, expected_windows=4)
    assert result["ok"] is False
    assert any("вне run_dir" in error for error in result["errors"])


def test_prepare_rejects_nan_and_units(tmp_path):
    source = _make_source(tmp_path, n=4)
    path = source / "signals.npz"
    with np.load(path) as archive:
        arrays = {name: np.asarray(archive[name]) for name in archive.files}
    arrays["W0001_ecg"] = arrays["W0001_ecg"].copy()
    arrays["W0001_ecg"][0] = np.nan
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="NaN"):
        prepare_blind_copy(source, tmp_path / "run_nan", expected_windows=4)

    source2 = _make_source(tmp_path / "units", n=4)
    path2 = source2 / "signals.npz"
    with np.load(path2) as archive:
        arrays2 = {name: np.asarray(archive[name]) for name in archive.files}
    arrays2["W0001_ecg"] = arrays2["W0001_ecg"].copy()
    arrays2["W0001_ecg"][0] = 1000.0
    np.savez_compressed(path2, **arrays2)
    with pytest.raises(ValueError, match="диапазон"):
        prepare_blind_copy(source2, tmp_path / "run_units", expected_windows=4)


def test_prepare_demo_force_does_not_delete_non_demo_dir_with_demo_in_name(tmp_path):
    out = tmp_path / "my-demo-data"
    out.mkdir()
    important = out / "important.txt"
    important.write_text("важно")
    with pytest.raises(ValueError, match="не-демонстрационный"):
        prepare_demo_copy(out, force=True)
    assert important.exists()
    assert important.read_text() == "важно"


def test_prepare_demo_manifest_has_no_temp_source_path(tmp_path):
    out = tmp_path / "demo"
    manifest = prepare_demo_copy(out, n_windows=2, fs=100, duration_s=2.0, seed=1)
    text = json.dumps(manifest, ensure_ascii=False)
    assert "vkr-demo-source" not in text
    assert manifest["source"] == "synthetic:demo"
    assert manifest["input_checksums"]
    assert all(key.startswith("synthetic:") for key in manifest["input_checksums"])
    manifest2 = prepare_demo_copy(
        out, n_windows=2, fs=100, duration_s=2.0, seed=1, force=True
    )
    assert manifest2["stage"] == "prepare_demo_review"


def test_review_prepare_writes_are_atomic(tmp_path, monkeypatch):
    from vkr.review_prepare import _write_csv, _write_json

    csv_path = tmp_path / "data.csv"
    json_path = tmp_path / "data.json"
    _write_csv(csv_path, [{"a": 1, "b": 2}], ["a", "b"])
    _write_json(json_path, {"ok": True})
    original_csv = csv_path.read_bytes()
    original_json = json_path.read_bytes()

    def broken_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr("os.replace", broken_replace)
    with pytest.raises(OSError, match="disk full"):
        _write_csv(csv_path, [{"a": 3, "b": 4}], ["a", "b"])
    with pytest.raises(OSError, match="disk full"):
        _write_json(json_path, {"ok": False})
    assert csv_path.read_bytes() == original_csv
    assert json_path.read_bytes() == original_json
    leftovers = [
        path.name
        for path in tmp_path.iterdir()
        if path.name not in ("data.csv", "data.json")
    ]
    assert leftovers == []
