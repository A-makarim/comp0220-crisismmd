"""The comparison at the end of reproduce.sh must not pass when a table was not rebuilt."""

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import compare_results  # noqa: E402


def run(monkeypatch, folder: Path, *extra: str) -> int:
    monkeypatch.setattr(sys, "argv", ["compare_results.py", str(folder), *extra])
    return compare_results.main()


def test_missing_table_fails_unless_it_is_skipped(tmp_path, monkeypatch):
    shutil.copytree(ROOT / "results" / "tables", tmp_path / "tables")
    assert run(monkeypatch, tmp_path) == 0
    (tmp_path / "tables" / "shortcut_mora.csv").unlink()
    assert run(monkeypatch, tmp_path) == 1
    assert run(monkeypatch, tmp_path, "--skip", "shortcut_mora.csv") == 0
    (tmp_path / "tables" / "summary_B.csv").unlink()
    assert run(monkeypatch, tmp_path, "--skip", "shortcut_mora.csv") == 1
