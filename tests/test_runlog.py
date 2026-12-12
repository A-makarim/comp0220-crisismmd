import csv

import pytest

from crisismmd.runlog import COLUMNS, RunLogger, estimate_energy_kwh


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_successful_run_is_logged(tmp_path):
    log_path = tmp_path / "runs.csv"
    with RunLogger(part="A", task="informative", model="text_cnn", run_type="debug",
                   seed=0, track_energy=False, log_path=log_path) as run:
        run.update(epochs_completed=3, val_macro_f1=0.71, lr=1e-3)

    rows = read_rows(log_path)
    assert len(rows) == 1
    row = rows[0]
    assert list(row) == COLUMNS
    assert row["experiment_id"] == "R001-A-text_cnn-s0"
    assert row["status"] == "completed"
    assert row["epochs_completed"] == "3"
    assert float(row["energy_kwh"]) >= 0
    assert row["energy_method"].startswith("estimated")
    assert "lr=0.001" in row["notes"]


def test_ids_increase_across_runs(tmp_path):
    log_path = tmp_path / "runs.csv"
    for seed in (0, 1):
        with RunLogger(part="B", task="humanitarian", model="image_mlp", run_type="final",
                       seed=seed, track_energy=False, log_path=log_path):
            pass
    ids = [r["experiment_id"] for r in read_rows(log_path)]
    assert ids == ["R001-B-image_mlp-s0", "R002-B-image_mlp-s1"]


def test_failed_run_is_logged_and_reraised(tmp_path):
    log_path = tmp_path / "runs.csv"
    with pytest.raises(RuntimeError):
        with RunLogger(part="A", task="informative", model="fusion", run_type="final",
                       track_energy=False, log_path=log_path):
            raise RuntimeError("shape mismatch")

    row = read_rows(log_path)[0]
    assert row["run_type"] == "failed"
    assert row["status"] == "failed"
    assert "planned as final" in row["notes"]
    assert "shape mismatch" in row["notes"]


def test_rejects_unknown_run_type(tmp_path):
    with pytest.raises(ValueError):
        RunLogger(part="A", task="x", model="m", run_type="quick", log_path=tmp_path / "r.csv")


def test_energy_estimate_scales_with_runtime():
    assert estimate_energy_kwh(7200, "cpu") == pytest.approx(2 * estimate_energy_kwh(3600, "cpu"))
    assert estimate_energy_kwh(3600, "cuda") > estimate_energy_kwh(3600, "cpu")
