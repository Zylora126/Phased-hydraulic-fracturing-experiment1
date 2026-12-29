"""Batch scheduling, run_id, restart, and summary.csv."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from solver.config import load_config


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SUMMARY = RESULTS / "summary.csv"

SUMMARY_FIELDS = [
    "run_id", "study", "case", "weight", "k", "b", "coupling",
    "status", "n_iter", "pressure_l2",
    "aperture_u_plus_l2", "aperture_opening_l2",
    "returncode", "error", "output_dir", "started_at", "finished_at",
    "kappa",
]


@dataclass(frozen=True)
class Task:
    study: str
    config_path: Path
    overrides: dict[str, Any]
    label: str

    @property
    def effective_config(self) -> dict[str, Any]:
        return load_config(self.config_path, self.overrides)

    @property
    def run_id(self) -> str:
        payload = {
            "study": self.study,
            "label": self.label,
            "config": self.effective_config,
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:12]
        safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in self.label)
        return f"{safe}-{digest}"


def paper_weights() -> list[tuple[str, dict[str, Any]]]:
    """L0, Lloc, four Lk values, and two Lmatch values. Material parameters do not appear here."""
    items: list[tuple[str, dict[str, Any]]] = [
        ("L0", {"name": "L0", "k": None, "b": None}),
        ("Lloc", {"name": "Lloc", "k": None, "b": None}),
    ]
    for k, label in (
        (1e-1, "Lk-1e-1"),
        (1e-2, "Lk-1e-2"),
        (1e-3, "Lk-1e-3"),
        (1e-4, "Lk-1e-4"),
    ):
        items.append((label, {"name": "Lk", "k": k, "b": None}))
    for b in (0, 1):
        items.append((f"Lmatch-b{b}", {"name": "Lmatch", "k": None, "b": b}))
    return items


def read_summary() -> list[dict[str, str]]:
    if not SUMMARY.exists():
        return []
    with SUMMARY.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def completed_run_ids() -> set[str]:
    return {row["run_id"] for row in read_summary() if row.get("status") == "completed"}


def upsert_summary(row: dict[str, Any]) -> None:
    """Read, modify, and rewrite the whole table. Parallel batches are serialized with a file lock so they do not overwrite each other."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:  # Batches are not run in parallel on Windows
        _upsert_unlocked(row)
        return
    with (RESULTS / ".summary.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            _upsert_unlocked(row)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _upsert_unlocked(row: dict[str, Any]) -> None:
    rows = read_summary()
    normalized = {key: row.get(key, "") for key in SUMMARY_FIELDS}
    replaced = False
    for index, old in enumerate(rows):
        if old.get("run_id") == normalized["run_id"]:
            rows[index], replaced = normalized, True
            break
    if not replaced:
        rows.append(normalized)
    temporary = SUMMARY.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, SUMMARY)


def _base_row(task: Task, cfg: dict[str, Any], out: Path) -> dict[str, Any]:
    weight = cfg["weight"]
    return {
        "run_id": task.run_id,
        "study": task.study,
        "case": cfg["case"],
        "weight": weight["name"],
        "k": "" if weight.get("k") is None else weight["k"],
        "b": "" if weight.get("b") is None else weight["b"],
        "kappa": "" if weight.get("kappa") is None else weight["kappa"],
        "coupling": cfg["coupling"],
        "output_dir": str(out),
    }


def _launcher(cfg: dict[str, Any]) -> list[str]:
    launcher = list(cfg["runtime"].get("launcher", [sys.executable]))
    if os.name == "nt" and launcher and launcher[0] in {"python", "python3"}:
        launcher[0] = sys.executable
    return launcher


def execute_task(task: Task, *, force: bool = False, dry_run: bool = False,
                 timeout_s: float | None = None) -> dict[str, Any]:
    cfg, run_id = task.effective_config, task.run_id
    out = RESULTS / task.study / run_id
    row = _base_row(task, cfg, out)
    if not force and run_id in completed_run_ids():
        row["status"] = "skipped"
        print(f"[SKIP] {run_id}")
        return row
    config_file = out / "task_config.json"
    command = _launcher(cfg) + [
        str(ROOT / "main.py"), "--config", str(config_file), "--output-dir", str(out),
    ]
    if dry_run:
        print("[DRY-RUN]", subprocess.list2cmdline(command))
        print("[DRY-RUN output]", out)
        return {**row, "status": "dry-run"}
    out.mkdir(parents=True, exist_ok=True)
    config_file.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "effective_config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    row.update(status="running", started_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    upsert_summary(row)
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(cfg["runtime"].get("omp_threads", 1))
    timeout = float(timeout_s or cfg["runtime"].get("timeout_s", 86400))
    try:
        with (out / "stdout.log").open("w", encoding="utf-8") as stdout, \
                (out / "stderr.log").open("w", encoding="utf-8") as stderr:
            process = subprocess.run(
                command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr,
                timeout=timeout, check=False, text=True)
        row["returncode"] = process.returncode
        metrics_file = out / "metrics.json"
        if process.returncode == 0 and metrics_file.exists() and (out / "SUCCESS").exists():
            row.update(json.loads(metrics_file.read_text(encoding="utf-8")))
            row["status"] = "completed"
        else:
            row["status"] = "failed"
            error_file = out / "ERROR.txt"
            row["error"] = (
                error_file.read_text(encoding="utf-8")[:2000]
                if error_file.exists() else "subprocess failed")
    except subprocess.TimeoutExpired:
        row.update(status="timeout", returncode=-9, error=f"exceeded {timeout:g} s")
    except Exception as exc:  # noqa: BLE001
        row.update(status="failed", returncode=-1, error=f"{type(exc).__name__}: {exc}")
    row["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    upsert_summary(row)
    print(f"[{row['status'].upper()}] {run_id}")
    return row


def run_tasks(tasks: list[Task], *, force: bool = False, dry_run: bool = False,
              max_runs: int | None = None, timeout_s: float | None = None) -> list[dict[str, Any]]:
    selected = tasks[:max_runs] if max_runs is not None else tasks
    rows = []
    for task in selected:
        try:
            rows.append(execute_task(
                task, force=force, dry_run=dry_run, timeout_s=timeout_s))
        except Exception as exc:  # A failed combination does not stop the scan
            print(f"[DISPATCH FAILED] {task.label}: {exc}", file=sys.stderr)
    return rows


def common_arguments(parser) -> None:
    parser.add_argument("--dry-run", action="store_true", help="Print commands and output directories without starting a solve")
    parser.add_argument("--force", action="store_true", help="Ignore completed records and rerun")
    parser.add_argument("--max-runs", type=int, help="Run only the first N tasks")
    parser.add_argument("--timeout", type=float, help="Timeout in seconds for each task")
