#!/usr/bin/env python3
"""Write the last-step errors of existing steps.csv files back into results/summary.csv.

The schedule status is still written to the same table by run_*.py. This script only fills numerical columns and does not delete existing run records.
If steps.csv is missing, it only ensures that the header exists.
"""
from __future__ import annotations

import csv
from pathlib import Path

from utils import RESULTS, SUMMARY, SUMMARY_FIELDS, read_summary, upsert_summary


STEPS_COLUMNS = [
    "step",
    "time",
    "n_iter",
    "pressure_l2",
    "aperture_u_plus_l2",
    "aperture_opening_l2",
]


def summarize_steps(path: Path) -> dict[str, str]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    missing = [name for name in STEPS_COLUMNS if rows and name not in rows[0]]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")
    last = rows[-1] if rows else {}
    return {
        "n_iter": last.get("n_iter", ""),
        "pressure_l2": last.get("pressure_l2", ""),
        "aperture_u_plus_l2": last.get("aperture_u_plus_l2", ""),
        "aperture_opening_l2": last.get("aperture_opening_l2", ""),
    }


def write_summary() -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    if not SUMMARY.exists():
        with SUMMARY.open("w", newline="", encoding="utf-8-sig") as handle:
            csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS).writeheader()
    known = {row["run_id"]: row for row in read_summary()}
    for path in sorted(RESULTS.glob("*/*/steps.csv")):
        run_id = path.parent.name
        row = dict(known.get(run_id, {"run_id": run_id, "study": path.parent.parent.name}))
        row.update(summarize_steps(path))
        upsert_summary(row)
    return SUMMARY


def main() -> int:
    print(write_summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
