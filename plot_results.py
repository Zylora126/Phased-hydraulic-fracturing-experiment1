#!/usr/bin/env python3
"""Draw the paper curves from completed V1–V5 result directories.

    python3 plot_results.py

Figures go to pic/ next to this experiment folder. Labels are English
and carry no figure title; captions belong in the manuscript.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.lines import Line2D

EXPERIMENT = Path(__file__).resolve().parent
RESULTS = EXPERIMENT / "results"
PIC = EXPERIMENT.parent / "pic"

EXACT = "#1c1c1c"
SNEDDON = "#6b6b6b"
# Same four hues as v1_terzaghi, plus purple where a fifth curve is needed.
BLUE = "#1b4f72"
GREEN = "#1a7a4c"
ORANGE = "#e07b12"
RED = "#b42318"
PURPLE = "#6c3483"

TIMES = (5.0, 20.0, 50.0, 100.0)
TIME_COLORS = {
    5.0: "#1b4f72",
    20.0: "#1a7a4c",
    50.0: "#c47b17",
    100.0: "#922b21",
}

# Color separates the series. Linestyle and marker stay visible where curves lie on top of each other.
CURVE = {
    "L0": dict(color="#222222", ls="-", marker="o"),
    "Lloc": dict(color=BLUE, ls="-", marker="s"),
    "Lk-1e-1": dict(color=RED, ls="-", marker="^"),
    "Lk-1e-2": dict(color=ORANGE, ls="-", marker="D"),
    "Lk-1e-3": dict(color=GREEN, ls="-", marker="v"),
    "Lk-1e-4": dict(color=PURPLE, ls="--", marker="P"),
    "Lmatch": dict(color="#ad3a72", ls="-.", marker="X"),
    "Lkappa-1e-1": dict(color=BLUE, ls="-", marker="o"),
    "Lkappa-1e-2": dict(color=GREEN, ls="--", marker="s"),
    "Lkappa-1e-3": dict(color=ORANGE, ls="-.", marker="^"),
    "Lkappa-1e-4": dict(color=PURPLE, ls=":", marker="D"),
    "Lstar": dict(color="#922b21", ls="-.", marker="X"),
}

def _font() -> None:
    path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    if Path(path).is_file():
        fontManager.addfont(path)
        name = FontProperties(fname=path).get_name()
        plt.rcParams["font.family"] = name
    plt.rcParams.update({
        "axes.unicode_minus": False,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
    })


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def find_one(study: str, prefix: str) -> Path:
    root = RESULTS / study
    hits = [
        path for path in root.iterdir()
        if path.is_dir() and (path.name == prefix or path.name.startswith(prefix + "-"))
    ]
    if len(hits) != 1:
        raise FileNotFoundError(f"{study}/{prefix}: expected one directory, found {len(hits)}")
    return hits[0]


def column(rows: list[dict[str, str]], name: str, when: float | None = None) -> np.ndarray:
    chosen = rows if when is None else [row for row in rows if abs(float(row["time"]) - when) < 1e-9]
    return np.array([float(row[name]) for row in chosen], dtype=float)


def save(fig: plt.Figure, name: str) -> None:
    PIC.mkdir(parents=True, exist_ok=True)
    fig.savefig(PIC / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(PIC / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(name)


def _style_axes(ax: plt.Axes) -> None:
    ax.grid(True, color="#d9d9d9", lw=0.4, zorder=0)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#333333")
        spine.set_linewidth(0.6)


def curve_key(key: str) -> str:
    return "Lmatch" if key.startswith("Lmatch") else key


def add_series(ax, x, y, key: str, label: str | None, markevery, ls: str | None = None, zorder: int = 3) -> None:
    spec = CURVE[curve_key(key)]
    ax.plot(
        x, y, color=spec["color"], ls=spec["ls"] if ls is None else ls, lw=1.25,
        marker=spec["marker"], ms=3.6, mew=0.7, markevery=markevery,
        label=label, zorder=zorder,
    )


def weight_label(key: str) -> str:
    labels = {
        "L0": r"$L_0$",
        "Lloc": r"$L_{\mathrm{loc}}$",
        "Lk-1e-1": r"$L_k$, $k=10^{-1}$",
        "Lk-1e-2": r"$L_k$, $k=10^{-2}$",
        "Lk-1e-3": r"$L_k$, $k=10^{-3}$",
        "Lk-1e-4": r"$L_k$, $k=10^{-4}$",
        "Lmatch": r"$L_{\mathrm{match}}$",
        "Lkappa-1e-1": r"$L_\kappa$, $\kappa=0.1$",
        "Lkappa-1e-2": r"$L_\kappa$, $\kappa=0.01$",
        "Lkappa-1e-3": r"$L_\kappa$, $\kappa=10^{-3}$",
        "Lkappa-1e-4": r"$L_\kappa$, $\kappa=10^{-4}$",
        "Lstar": r"$L^{\ast}$",
    }
    return labels[key]


def plot_v1() -> list[dict[str, str]]:
    methods = (
        ("fixed_stress", "Fixed stress", "o"),
        ("monolithic", "Monolithic", "s"),
        ("one_pass", "One pass", "x"),
    )
    loaded = {name: read_csv(find_one("v1", name) / "centerline.csv") for name, _, _ in methods}
    exact_rows = loaded["fixed_stress"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.35), constrained_layout=True)
    for ax, field, exact_field, unit in (
        (axes[0], "pressure", "pressure_exact", "Pressure (MPa)"),
        (axes[1], "displacement_x", "displacement_exact", "Displacement (m)"),
    ):
        scale = 1e-6 if field == "pressure" else 1.0
        for time in TIMES:
            x = column(exact_rows, "x", time)
            order = np.argsort(x)
            exact = column(exact_rows, exact_field, time)[order] * scale
            ax.plot(x[order], exact, color=TIME_COLORS[time], lw=1.15, zorder=2)
            for name, _, marker in methods:
                y = column(loaded[name], field, time)[order] * scale
                ax.plot(
                    x[order], y, linestyle="none", marker=marker, color=TIME_COLORS[time],
                    ms=3.4, mew=0.6, markevery=6, zorder=3,
                )
        ax.set_xlabel(r"$x$ (m)")
        ax.set_ylabel(unit)
        _style_axes(ax)
    time_handles = [
        Line2D([0], [0], color=TIME_COLORS[time], lw=1.3, label=rf"$t={time:g}\,\mathrm{{s}}$")
        for time in TIMES
    ]
    method_handles = [
        Line2D([0], [0], color="#333333", lw=1.15, label="Exact"),
        *[
            Line2D([0], [0], color="#333333", lw=0, marker=marker, ms=4, label=label)
            for _, label, marker in methods
        ],
    ]
    axes[0].legend(handles=time_handles, loc="upper left", frameon=False)
    axes[1].legend(handles=method_handles, loc="upper right", frameon=False)
    save(fig, "v1_terzaghi")

    table = []
    for name, label, _ in methods:
        steps = read_csv(find_one("v1", name) / "steps.csv")
        niters = column(steps, "n_iter")
        table.append({
            "study": "v1",
            "item": label,
            "n_iter_mean": f"{niters.mean():.2f}",
            "n_iter_max": f"{niters.max():.0f}",
            "capped_steps": "",
            "pressure_metric": "final pressure_l2",
            "pressure_value": steps[-1]["pressure_l2"],
            "aperture_metric": "",
            "aperture_value": "",
        })
    return table


def plot_v2() -> list[dict[str, str]]:
    series = (
        ("fixed_stress", "Fixed stress", BLUE, "o", (0, 6)),
        ("monolithic", "Monolithic", GREEN, "s", (3, 6)),
    )
    fig, ax = plt.subplots(figsize=(5.2, 3.5), constrained_layout=True)
    exact_done = False
    for name, label, color, marker, every in series:
        rows = read_csv(find_one("v2", name) / "history.csv")
        time = column(rows, "time")
        if not exact_done:
            ax.plot(time, column(rows, "center_pressure_exact") / 1e6, color=EXACT, lw=1.2, ls="--", label="Exact")
            exact_done = True
        ax.plot(
            time, column(rows, "center_pressure") / 1e6, color=color, lw=1.15, ls="-",
            marker=marker, ms=3.8, mew=0.7, markevery=every, label=label,
        )
    ax.set_xlabel(r"$t$ (s)")
    ax.set_ylabel("Center pressure (MPa)")
    ax.legend(frameon=False, loc="upper right")
    _style_axes(ax)
    save(fig, "v2_mandel")

    table = []
    for name, label in (("fixed_stress", "Fixed stress"), ("monolithic", "Monolithic"), ("one_pass", "One pass")):
        rows = read_csv(find_one("v2", name) / "history.csv")
        niters = column(rows, "n_iter")
        table.append({
            "study": "v2",
            "item": label,
            "n_iter_mean": f"{niters.mean():.2f}",
            "n_iter_max": f"{niters.max():.0f}",
            "capped_steps": "",
            "pressure_metric": "final pressure_l2",
            "pressure_value": rows[-1]["pressure_l2"],
            "aperture_metric": "",
            "aperture_value": "",
        })
    return table


def _last_scanline(prefix: str) -> tuple[np.ndarray, np.ndarray]:
    rows = read_csv(find_one("v3", prefix) / "scanline.csv")
    last = max(float(row["time"]) for row in rows)
    x = column(rows, "x", last)
    order = np.argsort(x)
    return x[order], column(rows, "pressure", last)[order]


def plot_v3() -> list[dict[str, str]]:
    fig = plt.figure(figsize=(7.6, 3.7), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=(1.15, 1.0), height_ratios=(1.15, 1.0))
    scan = fig.add_subplot(grid[:, 0])
    pressure = fig.add_subplot(grid[0, 1])
    iterations = fig.add_subplot(grid[1, 1], sharex=pressure)

    for prefix, key, every in (
        ("consolidation-Lloc", "Lloc", (0, 4)),
        ("consolidation-Lk-1e-2", "Lk-1e-2", (2, 4)),
    ):
        x, values = _last_scanline(prefix)
        add_series(scan, x, values / 1e6, key, weight_label(key), every)
    scan.set_xlabel("Distance from the top (m)")
    scan.set_ylabel("Pressure (MPa)")
    scan.legend(frameon=False, loc="upper left")
    _style_axes(scan)

    injection = (
        ("injection-Lloc", "Lloc"),
        ("injection-Lk-1e-2", "Lk-1e-2"),
        ("injection-Lmatch-b0", "Lmatch"),
    )
    table = []
    for prefix, key in injection:
        rows = read_csv(find_one("v3", prefix) / "history.csv")
        time = column(rows, "time")
        every = (0, 8) if key == "Lloc" else (3, 8) if key == "Lk-1e-2" else (6, 8)
        add_series(pressure, time, column(rows, "point_pressure") / 1e6, key, weight_label(key), every)
        add_series(iterations, time, column(rows, "n_iter"), key, None, every)
        niters = column(rows, "n_iter")
        capped = int(np.sum(column(rows, "capped") > 0))
        crack_x, crack_p = _last_scanline(prefix.replace("injection", "consolidation")) if key != "Lmatch" else (None, None)
        crack_pressure = ""
        if crack_x is not None:
            crack_pressure = f"{crack_p[np.argmin(np.abs(crack_x - 7.5))]:.6e}"
        table.append({
            "study": "v3",
            "item": prefix,
            "n_iter_mean": f"{niters.mean():.2f}",
            "n_iter_max": f"{niters.max():.0f}",
            "capped_steps": str(capped),
            "pressure_metric": "final point_pressure (Pa)",
            "pressure_value": rows[-1]["point_pressure"],
            "aperture_metric": "final scanline pressure at the crack (Pa)" if crack_pressure else "",
            "aperture_value": crack_pressure,
        })
    pressure.set_ylabel("Injection pressure (MPa)")
    iterations.set_ylabel("Iterations")
    iterations.set_xlabel(r"$t$ (s)")
    pressure.legend(frameon=False, loc="center right")
    iterations.set_ylim(0, 330)
    _style_axes(pressure)
    _style_axes(iterations)
    save(fig, "v3_qualitative")
    return table


def plot_v4() -> list[dict[str, str]]:
    profile_keys = ("L0", "Lloc", "Lk-1e-1", "Lk-1e-2", "Lk-1e-3", "Lk-1e-4", "Lmatch-b0")
    fig, axes = plt.subplots(1, 2, figsize=(7.7, 4.55))
    exact_done = False
    for key in profile_keys:
        rows = read_csv(find_one("v4", f"h0-05-ell4h-{key}") / "aperture.csv")
        x = column(rows, "x")
        order = np.argsort(x)
        if not exact_done:
            axes[0].plot(
                x[order], column(rows, "opening_exact")[order] * 1e3,
                color=EXACT, lw=1.25, ls="--", label="Exact", zorder=2,
            )
            exact_done = True
        # L0, Lloc and Lk with k=1e-4 lie on one arch. Markers are staggered so each remains visible.
        every = (profile_keys.index(key) % 4, 4)
        line = "none" if key in {"Lloc", "Lk-1e-4"} else None
        add_series(
            axes[0], x[order], column(rows, "opening")[order] * 1e3,
            key, weight_label(curve_key(key)), every, ls=line, zorder=3 + profile_keys.index(key),
        )
    axes[0].set_xlabel(r"$x$ (m)")
    axes[0].set_ylabel("Opening (mm)")
    _style_axes(axes[0])

    error_keys = ("L0", "Lloc", "Lk-1e-1", "Lk-1e-2", "Lk-1e-3", "Lk-1e-4", "Lmatch-b0", "Lmatch-b1")
    ratios = (4, 2, 1)
    table = []
    for key in error_keys:
        for mesh, style in (("h0-05", "-"), ("h0-1", "--")):
            errors = []
            for ratio in ratios:
                stem = f"{mesh}-ell{ratio}h-{key}"
                steps = read_csv(find_one("v4", stem) / "steps.csv")
                errors.append(float(steps[-1]["aperture_opening_l2"]))
                table.append({
                    "study": "v4",
                    "item": stem,
                    "n_iter_mean": steps[-1]["n_iter"],
                    "n_iter_max": steps[-1]["n_iter"],
                    "capped_steps": "",
                    "pressure_metric": "",
                    "pressure_value": "",
                    "aperture_metric": "aperture_opening_l2",
                    "aperture_value": steps[-1]["aperture_opening_l2"],
                })
            if key != "Lmatch-b1":
                spec = CURVE[curve_key(key)]
                axes[1].plot(
                    ratios, errors, color=spec["color"], ls=style, marker=spec["marker"],
                    ms=4.2, mew=0.7, lw=1.15,
                    label=weight_label(curve_key(key)) if mesh == "h0-05" else None,
                )
    mesh_handles = [
        Line2D([0], [0], color="#333333", ls="-", marker="o", ms=3.4, label=r"$h=0.05\,\mathrm{m}$"),
        Line2D([0], [0], color="#333333", ls="--", marker="o", ms=3.4, label=r"$h=0.1\,\mathrm{m}$"),
    ]
    handles, labels = axes[1].get_legend_handles_labels()
    axes[0].legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False, fontsize=6.4,
    )
    axes[1].legend(
        handles + mesh_handles, labels + [handle.get_label() for handle in mesh_handles],
        loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False, fontsize=6.4,
    )
    fig.subplots_adjust(bottom=0.34, wspace=0.32, top=0.97, left=0.07, right=0.98)
    axes[1].set_xlabel(r"$\ell/h$")
    axes[1].set_ylabel(r"Relative $L^2$ opening error")
    axes[1].set_xticks(list(ratios))
    axes[1].set_ylim(-0.03, 1.08)
    _style_axes(axes[1])
    save(fig, "v4_sneddon")
    return table


def _history_stats(rows: list[dict[str, str]]) -> tuple[float, float, int, float]:
    niters = column(rows, "n_iter")
    capped = int(np.sum(column(rows, "capped") > 0))
    return float(niters.mean()), float(niters.max()), capped, float(rows[-1]["opening_shape_l2"])


def plot_v4b() -> list[dict[str, str]]:
    keys = (
        "Lloc", "Lkappa-1e-1", "Lkappa-1e-2", "Lkappa-1e-3", "Lkappa-1e-4",
        "Lstar", "Lk-1e-2", "Lk-1e-3",
    )
    fig, ax = plt.subplots(figsize=(5.6, 4.15), constrained_layout=True)
    table = []
    for key in keys:
        rows = read_csv(find_one("v4b", key) / "history.csv")
        mean_n, max_n, capped, error = _history_stats(rows)
        spec = CURVE[key]
        face = "white" if capped else spec["color"]
        ax.scatter(
            [mean_n], [error], s=42, color=face, edgecolor=spec["color"], linewidth=1.15,
            marker=spec["marker"], zorder=3, label=weight_label(key),
        )
        table.append({
            "study": "v4b",
            "item": key,
            "n_iter_mean": f"{mean_n:.2f}",
            "n_iter_max": f"{max_n:.0f}",
            "capped_steps": str(capped),
            "pressure_metric": "final pressure (Pa)",
            "pressure_value": rows[-1]["pressure"],
            "aperture_metric": "final opening_shape_l2",
            "aperture_value": f"{error:.6e}",
        })
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.30, 0.98), fontsize=7.5)
    ax.set_xlabel("Mean iteration count")
    ax.set_ylabel(r"Final opening-shape $L^2$ error")
    ax.set_xlim(-15, 360)
    ax.set_ylim(-0.08, 1.42)
    _style_axes(ax)
    save(fig, "v4b_main")
    return table


def _from_time(rows: list[dict[str, str]], name: str, start: float) -> tuple[np.ndarray, np.ndarray]:
    chosen = [row for row in rows if float(row["time"]) + 1e-12 >= start]
    return column(chosen, "time"), column(chosen, name)


def plot_v5() -> list[dict[str, str]]:
    keys = ("Lkappa-1e-1", "Lkappa-1e-2", "Lstar")
    loaded = {key: read_csv(find_one("v5", f"full-{key}") / "history.csv") for key in keys}
    reference = loaded["Lstar"]
    rupture = 0.8
    fig, axes = plt.subplots(1, 3, figsize=(8.3, 3.25), constrained_layout=True)
    panels = (
        (axes[0], "length", "length_exact", None, "Half-length (m)", 1.0),
        (axes[1], "opening", "opening_exact", "opening_sneddon", "Mouth opening (mm)", 1e3),
        (axes[2], "pressure", "pressure_exact", "pressure_sneddon", "Mouth pressure (MPa)", 1e-6),
    )
    for ax, field, exact_name, sneddon_name, ylabel, scale in panels:
        time = column(reference, "time")
        if field == "length":
            ax.plot(time, column(reference, exact_name) * scale, color=EXACT, lw=1.15, ls="--", label="KGD")
        else:
            early_t, early = _from_time(reference, sneddon_name, 0.0)
            keep = early_t <= rupture + 1e-9
            ax.plot(
                early_t[keep], early[keep] * scale, color=SNEDDON, lw=1.15, ls=":",
                marker=".", ms=3.5, label="Sneddon", zorder=4,
            )
            late_t, late = _from_time(reference, exact_name, rupture)
            ax.plot(late_t, late * scale, color=EXACT, lw=1.15, ls="--", label="KGD")
        for index, key in enumerate(keys):
            rows = loaded[key]
            add_series(
                ax, column(rows, "time"), column(rows, field) * scale,
                key, weight_label(key), markevery=(index * 3, 9), zorder=3 + index,
            )
        ax.set_xlabel(r"$t$ (s)")
        ax.set_ylabel(ylabel)
        _style_axes(ax)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.08))
    save(fig, "v5_kgd")

    table = []
    for key, rows in loaded.items():
        niters = column(rows, "n_iter")
        last = rows[-1]
        table.append({
            "study": "v5",
            "item": f"full-{key}",
            "n_iter_mean": f"{niters.mean():.2f}",
            "n_iter_max": f"{niters.max():.0f}",
            "capped_steps": str(int(np.sum(column(rows, "capped") > 0))),
            "pressure_metric": "final pressure / pressure_exact (Pa)",
            "pressure_value": f"{last['pressure']} / {last['pressure_exact']}",
            "aperture_metric": "final opening / opening_exact (m); length / length_exact (m)",
            "aperture_value": (
                f"{last['opening']} / {last['opening_exact']}; "
                f"{last['length']} / {last['length_exact']}"
            ),
        })
    return table


def write_table(rows: list[dict[str, str]]) -> None:
    fields = [
        "study", "item", "n_iter_mean", "n_iter_max", "capped_steps",
        "pressure_metric", "pressure_value", "aperture_metric", "aperture_value",
    ]
    path = PIC / "table1_summary.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(path.name, len(rows))


_COUPLING = (
    ("fixed_stress", "Fixed stress", BLUE, "o"),
    ("monolithic", "Monolithic", GREEN, "s"),
    ("one_pass", "One pass", ORANGE, "x"),
)


def plot_v1_history() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
    for name, label, color, marker in _COUPLING:
        rows = read_csv(find_one("v1", name) / "steps.csv")
        time = column(rows, "time")
        axes[0].plot(
            time, column(rows, "pressure_l2"), color=color, lw=1.15,
            marker=marker, ms=3.2, mew=0.6, markevery=(0, 40), label=label,
        )
        axes[1].plot(
            time, column(rows, "n_iter"), color=color, lw=1.15,
            marker=marker, ms=3.2, mew=0.6, markevery=(0, 40), label=label,
        )
    axes[0].set_ylabel(r"Pressure $L^2$")
    axes[0].set_yscale("log")
    axes[1].set_ylabel("Iterations")
    for ax in axes:
        ax.set_xlabel(r"$t$ (s)")
        _style_axes(ax)
    axes[0].legend(frameon=False, loc="center left", bbox_to_anchor=(0.28, 0.62))
    save(fig, "v1_history")


def plot_v2_history() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.15), constrained_layout=True)
    exact_done = False
    for name, label, color, marker in _COUPLING[:2]:
        rows = read_csv(find_one("v2", name) / "history.csv")
        time = column(rows, "time")
        if not exact_done:
            axes[0].plot(
                time, column(rows, "reaction_exact") / 1e6,
                color=EXACT, lw=1.2, ls="--", label="Exact",
            )
            exact_done = True
        axes[0].plot(
            time, column(rows, "reaction") / 1e6, color=color, lw=1.15,
            marker=marker, ms=3.4, mew=0.6, markevery=(0, 8), label=label,
        )
        axes[1].plot(
            time, column(rows, "pressure_l2"), color=color, lw=1.15,
            marker=marker, ms=3.4, mew=0.6, markevery=(0, 8), label=label,
        )
        axes[2].plot(
            time, column(rows, "n_iter"), color=color, lw=1.15,
            marker=marker, ms=3.4, mew=0.6, markevery=(0, 8), label=label,
        )
    axes[0].set_ylabel(r"Reaction ($10^{6}\,\mathrm{N/m}$)")
    axes[1].set_ylabel(r"Pressure $L^2$")
    axes[1].set_yscale("log")
    axes[2].set_ylabel("Iterations")
    for ax in axes:
        ax.set_xlabel(r"$t$ (s)")
        _style_axes(ax)
    axes[0].legend(frameon=False, loc="lower right")
    save(fig, "v2_history")

    rows = read_csv(find_one("v2", "fixed_stress") / "centerline.csv")
    times = sorted({float(row["time"]) for row in rows})
    shown = [times[i] for i in (0, len(times) // 3, 2 * len(times) // 3, len(times) - 1)]
    fig, ax = plt.subplots(figsize=(5.2, 3.4), constrained_layout=True)
    for time, color in zip(shown, (BLUE, GREEN, ORANGE, RED)):
        x = column(rows, "x", time)
        order = np.argsort(x)
        exact = column(rows, "pressure_exact", time)[order] / 1e6
        ax.plot(x[order], exact, color=color, lw=1.15, ls="--")
        mono = read_csv(find_one("v2", "monolithic") / "centerline.csv")
        ax.plot(
            x[order], column(mono, "pressure", time)[order] / 1e6,
            color=color, lw=0, marker="s", ms=3.2, markevery=4,
        )
        ax.plot(
            x[order], column(rows, "pressure", time)[order] / 1e6,
            color=color, lw=0, marker="o", ms=3.2, markevery=(2, 4),
        )
    handles = [
        Line2D([0], [0], color=color, lw=1.2, label=rf"$t={time:g}\,\mathrm{{s}}$")
        for time, color in zip(shown, (BLUE, GREEN, ORANGE, RED))
    ]
    handles += [
        Line2D([0], [0], color="#333333", lw=1.15, ls="--", label="Exact"),
        Line2D([0], [0], color="#333333", lw=0, marker="o", ms=4, label="Fixed stress"),
        Line2D([0], [0], color="#333333", lw=0, marker="s", ms=4, label="Monolithic"),
    ]
    ax.legend(handles=handles, frameon=False, loc="upper left")
    ax.set_xlabel(r"$x$ (m)")
    ax.set_ylabel("Pressure (MPa)")
    _style_axes(ax)
    save(fig, "v2_profiles")


_V3_DONE = (
    "Lloc", "Lk-1e-1", "Lk-1e-2", "Lk-1e-3", "Lk-1e-4",
    "Lmatch-b0", "Lmatch-b1", "Lkappa-1e-4",
)


def _finite_series(rows: list[dict[str, str]], field: str) -> bool:
    values = column(rows, field)
    return bool(values.size) and bool(np.isfinite(values).all())


def _v3_label(key: str) -> str:
    label = weight_label(curve_key(key))
    if key.startswith("Lmatch"):
        label += r", $b=1$" if key.endswith("b1") else r", $b=0$"
    return label


def plot_v3_all() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.5), constrained_layout=True)
    for index, key in enumerate(_V3_DONE):
        ls = ":" if key.endswith("b1") else None
        label = _v3_label(key)
        x, pressure = _last_scanline(f"consolidation-{key}")
        add_series(axes[0], x, pressure / 1e6, key, label, (index % 5, 6), ls=ls)
        rows = read_csv(find_one("v3", f"consolidation-{key}") / "history.csv")
        add_series(axes[1], column(rows, "time"), column(rows, "n_iter"), key, label, (index % 5, 8), ls=ls)
    axes[0].set_xlabel(r"Distance from the drained face (m)")
    axes[0].set_ylabel("Pressure (MPa)")
    axes[1].set_xlabel(r"$t$ (s)")
    axes[1].set_ylabel("Iterations")
    for ax in axes:
        _style_axes(ax)
    axes[1].legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    save(fig, "v3_consolidation_all")

    fig, axes = plt.subplots(2, 1, figsize=(6.6, 5.4), sharex=True, constrained_layout=True)
    for index, key in enumerate(_V3_DONE):
        rows = read_csv(find_one("v3", f"injection-{key}") / "history.csv")
        if not _finite_series(rows, "point_pressure"):
            continue
        ls = ":" if key.endswith("b1") else None
        label = _v3_label(key)
        add_series(
            axes[0], column(rows, "time"), column(rows, "point_pressure") / 1e6,
            key, label, (index % 5, 8), ls=ls,
        )
        add_series(
            axes[1], column(rows, "time"), column(rows, "n_iter"),
            key, label, ((index + 3) % 5, 8), ls=ls,
        )
    axes[0].set_ylabel("Injection pressure (MPa)")
    axes[1].set_ylabel("Iterations")
    axes[1].set_xlabel(r"$t$ (s)")
    for ax in axes:
        _style_axes(ax)
    axes[0].legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    save(fig, "v3_injection_all")


def plot_v4_profiles() -> None:
    weights = ("L0", "Lloc", "Lk-1e-1", "Lk-1e-2", "Lk-1e-3", "Lk-1e-4", "Lmatch-b0")
    fig, axes = plt.subplots(2, 3, figsize=(8.6, 5.6), sharex=True, sharey=True)
    meshes = (("h0-05", r"$h=0.05\,\mathrm{m}$"), ("h0-1", r"$h=0.1\,\mathrm{m}$"))
    ratios = (4, 2, 1)
    for row, (mesh, mesh_label) in enumerate(meshes):
        for col, ratio in enumerate(ratios):
            ax = axes[row, col]
            exact_done = False
            for index, key in enumerate(weights):
                rows = read_csv(find_one("v4", f"{mesh}-ell{ratio}h-{key}") / "aperture.csv")
                x = column(rows, "x")
                if not exact_done:
                    ax.plot(x, column(rows, "opening_exact") * 1e3, color=EXACT, lw=1.15, ls="--")
                    exact_done = True
                add_series(
                    ax, x, column(rows, "opening") * 1e3, key,
                    weight_label(curve_key(key)), (index % 4, 4), zorder=3 + index,
                )
            ax.text(0.5, 1.03, f"{mesh_label}, $\\ell/h={ratio}$", transform=ax.transAxes, ha="center", va="bottom")
            _style_axes(ax)
            if row == 1:
                ax.set_xlabel(r"$x$ (m)")
            if col == 0:
                ax.set_ylabel("Opening (mm)")
    handles = [
        Line2D([0], [0], color=EXACT, lw=1.15, ls="--", label="Exact"),
        *[
            Line2D(
                [0], [0], color=CURVE[curve_key(key)]["color"],
                ls=CURVE[curve_key(key)]["ls"], marker=CURVE[curve_key(key)]["marker"],
                ms=4, label=weight_label(curve_key(key)),
            )
            for key in weights
        ],
    ]
    fig.legend(handles=handles, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(bottom=0.16, top=0.94, hspace=0.32, wspace=0.12)
    save(fig, "v4_profiles")


def plot_v4b_history() -> None:
    keys = (
        "Lloc", "Lkappa-1e-1", "Lkappa-1e-2", "Lkappa-1e-3", "Lkappa-1e-4",
        "Lstar", "Lk-1e-2", "Lk-1e-3",
    )
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.6), sharex=True, constrained_layout=True)
    panels = (
        (axes[0, 0], "pressure", 1e-6, "Pressure (MPa)", "pressure_sneddon"),
        (axes[0, 1], "opening", 1e3, "Opening (mm)", "opening_sneddon"),
        (axes[1, 0], "n_iter", 1.0, "Iterations", None),
        (axes[1, 1], "opening_shape_l2", 1.0, r"Opening-shape $L^2$", None),
    )
    reference = False
    for key in keys:
        path = find_one("v4b", key) / "history.csv"
        if not path.exists():
            continue
        rows = read_csv(path)
        for ax, field, scale, _, reference_field in panels:
            if reference_field and not reference:
                ax.plot(
                    column(rows, "time"), column(rows, reference_field) * scale,
                    color=EXACT, lw=1.15, ls="--", label="Sneddon",
                )
            add_series(
                ax, column(rows, "time"), column(rows, field) * scale,
                key, weight_label(key), (0, 2),
            )
        reference = True
    for ax, _, _, ylabel, _ in panels:
        ax.set_ylabel(ylabel)
        _style_axes(ax)
    for ax in axes[1]:
        ax.set_xlabel(r"$t$ (s)")
    axes[0, 1].legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.15))
    save(fig, "v4b_history")


def main() -> None:
    _font()
    rows = []
    rows.extend(plot_v1())
    rows.extend(plot_v2())
    rows.extend(plot_v3())
    rows.extend(plot_v4())
    rows.extend(plot_v4b())
    rows.extend(plot_v5())
    write_table(rows)
    plot_v1_history()
    plot_v2_history()
    plot_v3_all()
    plot_v4_profiles()
    plot_v4b_history()


if __name__ == "__main__":
    main()
