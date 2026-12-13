#!/usr/bin/env python3
"""Run the complete deterministic replication pipeline end-to-end (~15.5 min CPU)."""
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
PIPELINE = [
    "01_audit_and_clean_cgedq.py",
    "02_run_core_econometrics.py",
    "04_v3_robustness_and_cbdb_extended.py",
    "05_qje_county_network_bridge.py",
    "08_audit_balance_and_fisher.py",
    "09_s1_referee_armor.py",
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
