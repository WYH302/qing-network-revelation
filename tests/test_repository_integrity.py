"""Integrity tests for the deterministic replication repository."""
import csv
import py_compile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
TABLES_DIR = REPO_ROOT / "results" / "tables"
ASSETS_DIR = REPO_ROOT / "assets"


def test_all_scripts_compile_and_have_no_local_paths():
    scripts = sorted(SCRIPTS_DIR.glob("*.py"))
    assert len(scripts) >= 11
    for sp in scripts:
        py_compile.compile(str(sp), doraise=True)
        txt = sp.read_text(encoding="utf-8")
        for forbidden in ("D:\\Projects", "d:\\Projects", "C:\\Users", "17729", "gho_"):
            assert forbidden not in txt, f"Found forbidden token {forbidden} in {sp.name}"


def test_run_all_pipeline_targets_exist():
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_all", SCRIPTS_DIR / "run_all.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert len(mod.PIPELINE) >= 8
    for fname in mod.PIPELINE:
        assert (SCRIPTS_DIR / fname).is_file(), f"Missing pipeline script: {fname}"


def test_retained_result_tables_are_valid_csv():
    csvs = sorted(TABLES_DIR.glob("*.csv"))
    assert len(csvs) >= 40
    for cp in csvs:
        with cp.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        assert len(rows) >= 2, f"Empty table: {cp.name}"
        assert len(rows[0]) >= 2, f"Malformed header: {cp.name}"


def test_publication_figures_and_architecture_exist():
    assert (ASSETS_DIR / "architecture_overview.png").stat().st_size > 50_000
    for i in range(1, 7):
        fp = ASSETS_DIR / "figures" / f"Figure_{i}.png"
        assert fp.is_file() and fp.stat().st_size > 50_000
