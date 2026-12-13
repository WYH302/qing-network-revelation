#!/usr/bin/env python3
"""Run the complete deterministic replication pipeline end-to-end (~15.5 min CPU)."""
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
PIPELINE = [
    "01_build_clean_datasets.py",
    "02_run_all_econometrics.py",
    "04_run_v3_armor_extensions.py",
    "05_qje_network_horserace.py",
    "08_run_ssh_final_checks.py",
    "09_run_stage1_armor_checks.py",
    "10_run_kin_network_module.py",
    "11_make_final_hof_figures.py",
]


def main():
    for name in PIPELINE:
        script = SCRIPTS_DIR / name
        print(f"\n>>> Running {name} ...")
        subprocess.run([sys.executable, str(script)], check=True)
    print("\n[DONE] Full replication pipeline completed successfully.")


if __name__ == "__main__":
    main()
