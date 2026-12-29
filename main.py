#!/usr/bin/env python3
"""Single-solve entry point. Batch scripts call this file in a subprocess."""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

from solver.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2D phase-field fracture fixed-stress weights, one solve")
    parser.add_argument("--config", required=True, help="Effective JSON configuration for this run")
    parser.add_argument("--output-dir", required=True, help="Independent output directory for this run")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out = Path(args.output_dir).resolve()
    try:
        cfg = load_config(args.config)
        from solver.core import solve
        metrics = solve(cfg, out)
        if _rank() == 0:
            out.mkdir(parents=True, exist_ok=True)
            (out / "metrics.json").write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
            error_file = out / "ERROR.txt"
            if error_file.exists():
                error_file.unlink()
            (out / "SUCCESS").write_text("completed\n", encoding="utf-8")
        return 0
    except Exception as exc:  # noqa: BLE001
        out.mkdir(parents=True, exist_ok=True)
        (out / "ERROR.txt").write_text(
            f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}", encoding="utf-8")
        print(f"[FAILED] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


def _rank() -> int:
    try:
        from mpi4py import MPI
        return MPI.COMM_WORLD.rank
    except ImportError:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
