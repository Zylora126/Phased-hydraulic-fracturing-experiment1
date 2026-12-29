#!/usr/bin/env python3
"""Draw the paper curves from completed V1-V4b result directories.

    python3 plot_results.py

Figures go to experiment/figures/. Labels are English and carry no
figure title; captions belong in the manuscript. The KGD histories stay
in results/v5 and are not drawn as paper curves.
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
PIC = EXPERIMENT / "figures"
V3_MONO = {
    "consolidation": "consolidation-monolithic-b3533ddb77a4",
    "injection": "injection-monolithic-db8474cfd6c6",
}
V4B_MONO = "monolithic-d5b556556da1"
TEXT_WIDTH = 160.0 / 25.4

EXACT = "#1c1c1c"
SNEDDON = "#6b6b6b"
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
TIME_STYLES = {
    5.0: ("-", "o"),
    20.0: ("--", "s"),
    50.0: ("-.", "^"),
    100.0: (":", "D"),
}

# Color, line style, and marker together identify each series.
CURVE = {
    "L0": dict(color="#222222", ls="-", marker="o"),
    "Lloc": dict(color=BLUE, ls="-", marker="s"),
    "Lk-1e-1": dict(color=RED, ls="-", marker="^"),
    "Lk-1e-2": dict(color=ORANGE, ls="--", marker="D"),
    "Lk-1e-3": dict(color=GREEN, ls="-.", marker="v"),
    "Lk-1e-4": dict(color=PURPLE, ls=":", marker="P"),
    "Lmatch": dict(color="#ad3a72", ls="-.", marker="X"),
    "Lkappa-1e-1": dict(color=BLUE, ls="-", marker="o"),
    "Lkappa-1e-2": dict(color=GREEN, ls="--", marker="s"),
    "Lkappa-1e-3": dict(color=ORANGE, ls="-.", marker="^"),
    "Lkappa-1e-4": dict(color=PURPLE, ls=":", marker="D"),
    "Lstar": dict(color="#922b21", ls="-", marker="X"),
}

# The injected-stationary history draws solver-axis and constitutive-axis curves together.
HISTORY = {
    "Lloc": dict(color=BLUE, ls="-", marker="s"),
    "Lkappa-1e-1": dict(color=GREEN, ls="-", marker="o"),
    "Lkappa-1e-2": dict(color="#0e6b5c", ls="--", marker="D"),
    "Lkappa-1e-3": dict(color=ORANGE, ls="-.", marker="^"),
    "Lkappa-1e-4": dict(color=PURPLE, ls=":", marker="v"),
    "Lstar": dict(color="#922b21", ls="-", marker="X"),
    "Lk-1e-2": dict(color=RED, ls="--", marker="P"),
    "Lk-1e-3": dict(color="#ad3a72", ls="-.", marker="*"),
}


def _font() -> None:
    regular = Path("/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf")
    bold = Path("/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf")
    for path in (regular, bold):
        if path.is_file():
            fontManager.addfont(str(path))
    if regular.is_file():
        plt.rcParams["font.family"] = FontProperties(fname=str(regular)).get_name()
    plt.rcParams.update({
        "axes.unicode_minus": False,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.titlesize": 9,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.15,
        "grid.linewidth": 0.5,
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
    fig.savefig(PIC / f"{name}.png", dpi=600, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(PIC / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(name)


def _style_axes(ax: plt.Axes) -> None:
    ax.grid(True, color="#d0d0d0", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#333333")
        spine.set_linewidth(0.6)


def _panel(ax: plt.Axes, letter: str) -> None:
    ax.annotate(
        f"({letter})",
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=(0, 3),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        annotation_clip=False,
        zorder=6,
    )


def _figure_legend(fig: plt.Figure, handles, labels=None, ncol: int = 4) -> None:
    kwargs = dict(
        handles=handles, frameon=False, loc="lower center",
        bbox_to_anchor=(0.5, 0.01), ncol=ncol, fontsize=8,
    )
    if labels is not None:
        kwargs["labels"] = labels
    fig.legend(**kwargs)


def curve_key(key: str) -> str:
    return "Lmatch" if key.startswith("Lmatch") else key


def add_series(
    ax, x, y, key: str, label: str | None, markevery, ls: str | None = None,
    zorder: int = 3, open_marker: bool = False, styles: dict | None = None,
) -> None:
    spec = (styles or CURVE)[curve_key(key) if styles is None else key]
    color = spec["color"]
    ax.plot(
        x, y, color=color, ls=spec["ls"] if ls is None else ls, lw=1.25,
        marker=spec["marker"], ms=3.8, mew=0.8, markevery=markevery,
        mfc="white" if open_marker else color,
        label=label, zorder=zorder,
    )


def _v4_label(key: str) -> str:
    if key.startswith("Lmatch"):
        return r"$L_{\mathrm{match}}$, $b=0$"
    return weight_label(curve_key(key))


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
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 4.15))
    for ax, field, exact_field, unit, letter in (
        (axes[0], "pressure", "pressure_exact", "Pressure (MPa)", "a"),
        (axes[1], "displacement_x", "displacement_exact", "Displacement (m)", "b"),
    ):
        scale = 1e-6 if field == "pressure" else 1.0
        for time in TIMES:
            linestyle, marker = TIME_STYLES[time]
            x = column(exact_rows, "x", time)
            order = np.argsort(x)
            exact = column(exact_rows, exact_field, time)[order] * scale
            ax.plot(x[order], exact, color=TIME_COLORS[time], lw=1.15, ls=linestyle, zorder=2)
            for name, _, method_marker in methods:
                y = column(loaded[name], field, time)[order] * scale
                ax.plot(
                    x[order], y, linestyle="none", marker=method_marker, color=TIME_COLORS[time],
                    ms=3.6, mew=0.7, markevery=6, zorder=3,
                )
        ax.set_xlabel(r"$x$ (m)")
        ax.set_ylabel(unit)
        _style_axes(ax)
        _panel(ax, letter)
    time_handles = [
        Line2D(
            [0], [0], color=TIME_COLORS[time], lw=1.3, ls=TIME_STYLES[time][0],
            label=rf"$t={time:g}\,\mathrm{{s}}$",
        )
        for time in TIMES
    ]
    method_handles = [
        Line2D([0], [0], color="#333333", lw=1.15, label="Exact"),
        *[
            Line2D([0], [0], color="#333333", lw=0, marker=marker, ms=4.2, label=label)
            for _, label, marker in methods
        ],
    ]
    _figure_legend(fig, time_handles + method_handles, ncol=4)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.24, wspace=0.28)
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
        ("fixed_stress", "Fixed stress", BLUE, "o", "-", (0, 6)),
        ("monolithic", "Monolithic", GREEN, "s", "--", (3, 6)),
    )
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH * 0.78, 3.55), layout="constrained")
    exact_done = False
    for name, label, color, marker, linestyle, every in series:
        rows = read_csv(find_one("v2", name) / "history.csv")
        time = column(rows, "time")
        if not exact_done:
            ax.plot(time, column(rows, "center_pressure_exact") / 1e6, color=EXACT, lw=1.2, ls=":", label="Exact")
            exact_done = True
        ax.plot(
            time, column(rows, "center_pressure") / 1e6, color=color, lw=1.15, ls=linestyle,
            marker=marker, ms=3.8, mew=0.7, markevery=every, label=label,
        )
    ax.set_xlabel(r"$t$ (s)")
    ax.set_ylabel("Center pressure (MPa)")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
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


def _scanline_rows(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = read_csv(path)
    last = max(float(row["time"]) for row in rows)
    x = column(rows, "x", last)
    order = np.argsort(x)
    return x[order], column(rows, "pressure", last)[order]


def _last_scanline(prefix: str) -> tuple[np.ndarray, np.ndarray]:
    return _scanline_rows(find_one("v3", prefix) / "scanline.csv")


def _mono_scanline(scenario: str) -> tuple[np.ndarray, np.ndarray]:
    return _scanline_rows(RESULTS / "v3_mono" / V3_MONO[scenario] / "scanline.csv")


def plot_v3() -> list[dict[str, str]]:
    fig = plt.figure(figsize=(TEXT_WIDTH, 4.35), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1.15, 1.0), height_ratios=(1.15, 1.0))
    scan = fig.add_subplot(grid[:, 0])
    pressure = fig.add_subplot(grid[0, 1])
    iterations = fig.add_subplot(grid[1, 1], sharex=pressure)

    mono_x, mono_p = _mono_scanline("consolidation")
    scan.plot(mono_x, mono_p / 1e6, color=EXACT, lw=1.35, ls="--", label="Monolithic", zorder=4)
    for prefix, key, every in (
        ("consolidation-Lloc", "Lloc", (0, 4)),
        ("consolidation-Lstar", "Lstar", (2, 4)),
    ):
        x, values = _last_scanline(prefix)
        add_series(scan, x, values / 1e6, key, weight_label(key), every)
    scan.set_xlabel("Distance from the top (m)")
    scan.set_ylabel("Pressure (MPa)")
    scan.legend(frameon=False, loc="upper left", fontsize=8)
    _style_axes(scan)
    _panel(scan, "a")

    mono = _mono_history("injection")
    pressure.plot(
        column(mono, "time"), column(mono, "point_pressure") / 1e6,
        color=EXACT, lw=1.2, ls="--", label="Monolithic", zorder=2,
    )
    iterations.plot(
        column(mono, "time"), column(mono, "n_iter"),
        color=EXACT, lw=1.2, ls="--", zorder=2,
    )
    injection = (
        ("injection-Lloc", "Lloc"),
        ("injection-Lstar", "Lstar"),
    )
    table = []
    for prefix, key in injection:
        rows = read_csv(find_one("v3", prefix) / "history.csv")
        time = column(rows, "time")
        every = (0, 8) if key == "Lloc" else (3, 8)
        label = weight_label(key)
        add_series(pressure, time, column(rows, "point_pressure") / 1e6, key, label, every)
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
    pressure.legend(frameon=False, loc="center right", fontsize=8)
    iterations.legend(
        handles=[
            Line2D([0], [0], color=EXACT, lw=1.2, ls="--", label="Monolithic"),
            Line2D([0], [0], color=CURVE["Lloc"]["color"], lw=1.2, marker="s", ms=3.6, label=weight_label("Lloc")),
            Line2D([0], [0], color=CURVE["Lstar"]["color"], lw=1.2, marker="X", ms=3.6, label=weight_label("Lstar")),
        ],
        frameon=False, loc="center right", fontsize=8,
    )
    iterations.set_ylim(0, 330)
    _style_axes(pressure)
    _style_axes(iterations)
    _panel(pressure, "b")
    _panel(iterations, "c")
    save(fig, "v3_qualitative")
    return table


def plot_v4() -> list[dict[str, str]]:
    profile_keys = ("L0", "Lloc", "Lk-1e-1", "Lk-1e-2", "Lk-1e-3", "Lk-1e-4", "Lmatch-b0")
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH - 0.08, 5.15))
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
        every = (profile_keys.index(key) % 4, 4)
        line = "none" if key in {"Lloc", "Lk-1e-4"} else None
        add_series(
            axes[0], x[order], column(rows, "opening")[order] * 1e3,
            key, _v4_label(key), every, ls=line, zorder=3 + profile_keys.index(key),
        )
    axes[0].set_xlabel(r"$x$ (m)")
    axes[0].set_ylabel("Opening (mm)")
    _style_axes(axes[0])
    _panel(axes[0], "a")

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
                    ratios, errors, color=spec["color"], ls=style if style == "--" else spec["ls"],
                    marker=spec["marker"], ms=4.4, mew=0.8, lw=1.15,
                    label=_v4_label(key) if mesh == "h0-05" else None,
                )
    handles = [
        Line2D([0], [0], color=EXACT, lw=1.25, ls="--", label="Exact"),
        *[
            Line2D(
                [0], [0], color=CURVE[curve_key(key)]["color"],
                ls="none" if key in {"Lloc", "Lk-1e-4"} else CURVE[curve_key(key)]["ls"],
                marker=CURVE[curve_key(key)]["marker"], ms=4.2,
                label=_v4_label(key),
            )
            for key in profile_keys
        ],
        Line2D([0], [0], color="#333333", ls="-", marker="o", ms=3.6, label=r"$h=0.05\,\mathrm{m}$"),
        Line2D([0], [0], color="#333333", ls="--", marker="o", ms=3.6, label=r"$h=0.1\,\mathrm{m}$"),
    ]
    fig.legend(handles=handles, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.01), fontsize=8)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.28, wspace=0.28)
    axes[1].set_xlabel(r"$\ell/h$")
    axes[1].set_ylabel(r"Relative $L^2$ opening error")
    axes[1].set_xticks(list(ratios))
    axes[1].set_ylim(-0.03, 1.08)
    _style_axes(axes[1])
    _panel(axes[1], "b")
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
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 4.35))
    table = []
    capped_rows = []
    for key in keys:
        rows = read_csv(find_one("v4b", key) / "history.csv")
        mean_n, max_n, capped, error = _history_stats(rows)
        last = rows[-1]
        pressure = float(last["pressure"])
        sneddon = float(last["pressure_sneddon"])
        pressure_rel = abs(pressure - sneddon) / sneddon
        balance = float(last["opening_balance_l2"])
        spec = HISTORY[key]
        if capped:
            capped_rows.append((key, pressure_rel, balance, spec))
        else:
            axes[0].scatter(
                [mean_n], [error], s=46, facecolor=spec["color"], edgecolor=spec["color"],
                linewidth=1.15, marker=spec["marker"], zorder=3, label=weight_label(key),
            )
        table.append({
            "study": "v4b",
            "item": key,
            "n_iter_mean": f"{mean_n:.2f}",
            "n_iter_max": f"{max_n:.0f}",
            "capped_steps": str(capped),
            "pressure_metric": "final pressure (Pa)",
            "pressure_value": last["pressure"],
            "aperture_metric": "final opening_shape_l2",
            "aperture_value": f"{error:.6e}",
        })
    axes[0].legend(frameon=False, loc="upper left", fontsize=8)
    axes[0].set_xlabel("Mean iteration count")
    axes[0].set_ylabel(r"Final opening-shape $L^2$ error")
    axes[0].set_xlim(-2, 90)
    axes[0].set_ylim(-0.02, 0.48)
    _style_axes(axes[0])
    _panel(axes[0], "a")

    positions = np.arange(len(capped_rows), dtype=float)
    for index, (key, pressure_rel, balance, spec) in enumerate(capped_rows):
        axes[1].scatter(
            [positions[index] - 0.12], [pressure_rel], s=46, facecolor=spec["color"],
            edgecolor=spec["color"], linewidth=1.15, marker=spec["marker"], zorder=3,
        )
        axes[1].scatter(
            [positions[index] + 0.12], [balance], s=46, facecolor="white",
            edgecolor=spec["color"], linewidth=1.15, marker=spec["marker"], zorder=3,
        )
        axes[1].scatter(
            [], [], s=46, facecolor=spec["color"], edgecolor=spec["color"],
            linewidth=1.15, marker=spec["marker"], label=weight_label(key),
        )
    axes[1].scatter([], [], s=46, facecolor="#333333", edgecolor="#333333", marker="o", label="Mouth-pressure error")
    axes[1].scatter([], [], s=46, facecolor="white", edgecolor="#333333", marker="o", label="Volume-balance error")
    short = {
        "Lloc": r"$L_{\mathrm{loc}}$",
        "Lkappa-1e-3": r"$\kappa=10^{-3}$",
        "Lkappa-1e-4": r"$\kappa=10^{-4}$",
        "Lk-1e-3": r"$k=10^{-3}$",
    }
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels([short[key] for key, *_ in capped_rows])
    axes[1].set_ylabel(r"Final relative $L^2$ error")
    axes[1].set_ylim(-0.05, 1.22)
    axes[1].legend(
        frameon=False, loc="center", bbox_to_anchor=(0.40, 0.62),
        fontsize=8,
    )
    _style_axes(axes[1])
    _panel(axes[1], "b")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.16, wspace=0.32)
    save(fig, "v4b_main")
    return table


def _v5_table() -> list[dict[str, str]]:
    """Keep the V5 summary rows. The KGD curves are not paper figures."""
    table = []
    for key in ("Lkappa-1e-1", "Lkappa-1e-2", "Lstar"):
        rows = read_csv(find_one("v5", f"full-{key}") / "history.csv")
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
    ("fixed_stress", "Fixed stress", BLUE, "o", "-"),
    ("monolithic", "Monolithic", GREEN, "s", "--"),
    ("one_pass", "One pass", ORANGE, "x", "-."),
)


def plot_v1_history() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 3.95))
    for name, label, color, marker, linestyle in _COUPLING:
        rows = read_csv(find_one("v1", name) / "steps.csv")
        time = column(rows, "time")
        axes[0].plot(
            time, column(rows, "pressure_l2"), color=color, lw=1.15, ls=linestyle,
            marker=marker, ms=3.4, mew=0.7, markevery=(0, 40), label=label,
        )
        axes[1].plot(
            time, column(rows, "n_iter"), color=color, lw=1.15, ls=linestyle,
            marker=marker, ms=3.4, mew=0.7, markevery=(0, 40), label=label,
        )
    axes[0].set_ylabel(r"Pressure $L^2$")
    axes[0].set_yscale("log")
    axes[1].set_ylabel("Iterations")
    for ax, letter in zip(axes, "ab"):
        ax.set_xlabel(r"$t$ (s)")
        _style_axes(ax)
        _panel(ax, letter)
    handles, labels = axes[0].get_legend_handles_labels()
    _figure_legend(fig, handles, labels, ncol=3)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.22, wspace=0.28)
    save(fig, "v1_history")


def plot_v2_history() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH * 0.98, 3.95))
    exact_done = False
    for name, label, color, marker, linestyle in _COUPLING[:2]:
        rows = read_csv(find_one("v2", name) / "history.csv")
        time = column(rows, "time")
        if not exact_done:
            axes[0].plot(
                time, column(rows, "reaction_exact") / 1e6,
                color=EXACT, lw=1.2, ls=":", label="Exact",
            )
            exact_done = True
        axes[0].plot(
            time, column(rows, "reaction") / 1e6, color=color, lw=1.15, ls=linestyle,
            marker=marker, ms=3.5, mew=0.7, markevery=(0, 8), label=label,
        )
        axes[1].plot(
            time, column(rows, "pressure_l2"), color=color, lw=1.15, ls=linestyle,
            marker=marker, ms=3.5, mew=0.7, markevery=(0, 8), label=label,
        )
        axes[2].plot(
            time, column(rows, "n_iter"), color=color, lw=1.15, ls=linestyle,
            marker=marker, ms=3.5, mew=0.7, markevery=(0, 8), label=label,
        )
    axes[0].set_ylabel(r"Reaction ($10^{6}\,\mathrm{N/m}$)")
    axes[1].set_ylabel(r"Pressure $L^2$")
    axes[1].set_yscale("log")
    axes[2].set_ylabel("Iterations")
    for ax, letter in zip(axes, "abc"):
        ax.set_xlabel(r"$t$ (s)")
        _style_axes(ax)
        _panel(ax, letter)
    handles, labels = axes[0].get_legend_handles_labels()
    _figure_legend(fig, handles, labels, ncol=3)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.24, wspace=0.38)
    save(fig, "v2_history")

    rows = read_csv(find_one("v2", "fixed_stress") / "centerline.csv")
    times = sorted({float(row["time"]) for row in rows})
    shown = [times[i] for i in (0, len(times) // 3, 2 * len(times) // 3, len(times) - 1)]
    colors = (BLUE, GREEN, ORANGE, RED)
    styles = ("-", "--", "-.", ":")
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH * 0.855, 4.75))
    for time, color, linestyle in zip(shown, colors, styles):
        x = column(rows, "x", time)
        order = np.argsort(x)
        exact = column(rows, "pressure_exact", time)[order] / 1e6
        ax.plot(x[order], exact, color=color, lw=1.15, ls=linestyle)
        mono = read_csv(find_one("v2", "monolithic") / "centerline.csv")
        ax.plot(
            x[order], column(mono, "pressure", time)[order] / 1e6,
            color=color, lw=0, marker="s", ms=3.4, markevery=4,
        )
        ax.plot(
            x[order], column(rows, "pressure", time)[order] / 1e6,
            color=color, lw=0, marker="o", ms=3.4, markevery=(2, 4),
        )
    handles = [
        Line2D([0], [0], color=color, lw=1.2, ls=linestyle, label=rf"$t={time:g}\,\mathrm{{s}}$")
        for time, color, linestyle in zip(shown, colors, styles)
    ]
    handles += [
        Line2D([0], [0], color="#333333", lw=0, marker="o", ms=4.2, label="Fixed stress"),
        Line2D([0], [0], color="#333333", lw=0, marker="s", ms=4.2, label="Monolithic"),
    ]
    _figure_legend(fig, handles, ncol=3)
    ax.set_xlabel(r"$x$ (m)")
    ax.set_ylabel("Pressure (MPa)")
    _style_axes(ax)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.96, bottom=0.24)
    save(fig, "v2_profiles")


_V3_SOLVER = (
    "Lloc", "Lkappa-1e-1", "Lkappa-1e-2", "Lkappa-1e-3", "Lkappa-1e-4", "Lstar",
)
_V3_CONST = (
    "Lk-1e-1", "Lk-1e-2", "Lk-1e-3", "Lk-1e-4", "Lmatch-b0", "Lmatch-b1",
)
_V3_INJECT_SOLVER = ("L0",) + _V3_SOLVER


def _finite_series(rows: list[dict[str, str]], field: str) -> bool:
    values = column(rows, field)
    return bool(values.size) and bool(np.isfinite(values).all())


def _v3_label(key: str) -> str:
    label = weight_label(curve_key(key))
    if key.startswith("Lmatch"):
        label += r", $b=1$" if key.endswith("b1") else r", $b=0$"
    return label


def _mono_history(scenario: str) -> list[dict[str, str]]:
    return read_csv(RESULTS / "v3_mono" / V3_MONO[scenario] / "history.csv")


def _draw_v3_group(ax_left, ax_right, keys, scenario: str, left_kind: str) -> None:
    for index, key in enumerate(keys):
        ls = ":" if key.endswith("b1") else None
        label = _v3_label(key)
        if left_kind == "scan":
            x, pressure = _last_scanline(f"{scenario}-{key}")
            add_series(ax_left, x, pressure / 1e6, key, label, (index % 4, 5), ls=ls)
        else:
            rows = read_csv(find_one("v3", f"{scenario}-{key}") / "history.csv")
            if not _finite_series(rows, "point_pressure"):
                continue
            add_series(
                ax_left, column(rows, "time"), column(rows, "point_pressure") / 1e6,
                key, label, (index % 4, 8), ls=ls,
            )
        rows = read_csv(find_one("v3", f"{scenario}-{key}") / "history.csv")
        add_series(ax_right, column(rows, "time"), column(rows, "n_iter"), key, label, (index % 4, 8), ls=ls)


def plot_v3_all() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 6.55))
    mono_x, mono_p = _mono_scanline("consolidation")
    axes[0, 0].plot(mono_x, mono_p / 1e6, color=EXACT, lw=1.25, ls="--", label="Monolithic", zorder=2)
    _draw_v3_group(axes[0, 0], axes[0, 1], _V3_SOLVER, "consolidation", "scan")
    _draw_v3_group(axes[1, 0], axes[1, 1], _V3_CONST, "consolidation", "scan")
    axes[0, 0].set_ylabel("Pressure (MPa)")
    axes[1, 0].set_ylabel("Pressure (MPa)")
    axes[0, 1].set_ylabel("Iterations")
    axes[1, 1].set_ylabel("Iterations")
    for ax in axes[1]:
        ax.set_xlabel(r"Distance from the drained face (m)" if ax is axes[1, 0] else r"$t$ (s)")
    for ax, letter in zip(axes.ravel(), "abcd"):
        _style_axes(ax)
        _panel(ax, letter)
    solver_handles, solver_labels = axes[0, 0].get_legend_handles_labels()
    const_handles, const_labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(
        solver_handles + const_handles, solver_labels + const_labels,
        frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.01), fontsize=8,
    )
    fig.subplots_adjust(left=0.10, right=0.98, top=0.94, bottom=0.22, hspace=0.42, wspace=0.32)
    save(fig, "v3_consolidation_all")

    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 6.55), sharex=True)
    mono = _mono_history("injection")
    for ax in (axes[0, 0],):
        ax.plot(
            column(mono, "time"), column(mono, "point_pressure") / 1e6,
            color=EXACT, lw=1.2, ls="--", label="Monolithic", zorder=2,
        )
    axes[0, 1].plot(column(mono, "time"), column(mono, "n_iter"), color=EXACT, lw=1.2, ls="--", zorder=2)
    _draw_v3_group(axes[0, 0], axes[0, 1], _V3_INJECT_SOLVER, "injection", "history")
    _draw_v3_group(axes[1, 0], axes[1, 1], _V3_CONST, "injection", "history")
    axes[0, 0].set_ylabel("Injection pressure (MPa)")
    axes[1, 0].set_ylabel("Injection pressure (MPa)")
    axes[0, 1].set_ylabel("Iterations")
    axes[1, 1].set_ylabel("Iterations")
    axes[1, 0].set_xlabel(r"$t$ (s)")
    axes[1, 1].set_xlabel(r"$t$ (s)")
    for ax, letter in zip(axes.ravel(), "abcd"):
        _style_axes(ax)
        _panel(ax, letter)
    solver_handles, solver_labels = axes[0, 0].get_legend_handles_labels()
    const_handles, const_labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(
        solver_handles + const_handles, solver_labels + const_labels,
        frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.01), fontsize=8,
    )
    fig.subplots_adjust(left=0.10, right=0.98, top=0.94, bottom=0.22, hspace=0.42, wspace=0.32)
    save(fig, "v3_injection_all")


def plot_v4_profiles() -> None:
    weights = ("L0", "Lloc", "Lk-1e-1", "Lk-1e-2", "Lk-1e-3", "Lk-1e-4", "Lmatch-b0")
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH, 5.85), sharex=True, sharey=True)
    meshes = ("h0-05", "h0-1")
    ratios = (4, 2, 1)
    letters = "abcdef"
    index_letter = 0
    for row, mesh in enumerate(meshes):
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
                    _v4_label(key), (index % 4, 4), zorder=3 + index,
                )
            _style_axes(ax)
            _panel(ax, letters[index_letter])
            index_letter += 1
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
                ms=4.2, label=_v4_label(key),
            )
            for key in weights
        ],
    ]
    fig.legend(handles=handles, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.01), fontsize=8)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.93, bottom=0.18, hspace=0.32, wspace=0.18)
    save(fig, "v4_profiles")


def plot_v4b_history() -> None:
    keys = (
        "Lloc", "Lkappa-1e-1", "Lkappa-1e-2", "Lkappa-1e-3", "Lkappa-1e-4",
        "Lstar", "Lk-1e-2", "Lk-1e-3",
    )
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 6.15), sharex=True)
    panels = (
        (axes[0, 0], "pressure", 1e-6, "Pressure (MPa)", "pressure_sneddon", "a"),
        (axes[0, 1], "opening", 1e3, "Opening (mm)", "opening_sneddon", "b"),
        (axes[1, 0], "n_iter", 1.0, "Iterations", None, "c"),
        (axes[1, 1], "opening_shape_l2", 1.0, r"Opening-shape $L^2$", None, "d"),
    )
    reference = False
    for index, key in enumerate(keys):
        path = find_one("v4b", key) / "history.csv"
        if not path.exists():
            continue
        rows = read_csv(path)
        capped = bool(np.any(column(rows, "capped") > 0))
        for ax, field, scale, _, reference_field, _ in panels:
            if reference_field and not reference:
                ax.plot(
                    column(rows, "time"), column(rows, reference_field) * scale,
                    color=EXACT, lw=1.15, ls="--", label="Sneddon",
                )
            add_series(
                ax, column(rows, "time"), column(rows, field) * scale,
                key, weight_label(key), (index % 2, 2), open_marker=capped, styles=HISTORY,
            )
        reference = True
    for ax, _, _, ylabel, _, letter in panels:
        ax.set_ylabel(ylabel)
        _style_axes(ax)
        _panel(ax, letter)
    for ax in axes[1]:
        ax.set_xlabel(r"$t$ (s)")
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.01), fontsize=8)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.94, bottom=0.18, hspace=0.28, wspace=0.30)
    save(fig, "v4b_history")


def _v4b_rows(study: str, key: str) -> list[dict[str, str]]:
    if study == "v4b_mono":
        return read_csv(RESULTS / "v4b_mono" / V4B_MONO / "history.csv")
    return read_csv(find_one(study, key) / "history.csv")


def _aligned(rows: list[dict[str, str]], reference: list[dict[str, str]], field: str) -> tuple[np.ndarray, np.ndarray]:
    ref = {round(float(row["time"]), 10): float(row[field]) for row in reference}
    time = []
    values = []
    base = []
    for row in rows:
        stamp = round(float(row["time"]), 10)
        if stamp not in ref:
            continue
        time.append(float(row["time"]))
        values.append(float(row[field]))
        base.append(ref[stamp])
    return np.array(time), (np.array(values) - np.array(base)) / np.array(base)


def plot_v4b_reference() -> None:
    """Relative mouth-pressure and opening differences against the monolithic solve."""
    series = (
        ("Lkappa-1e-1", weight_label("Lkappa-1e-1")),
        ("Lkappa-1e-2", weight_label("Lkappa-1e-2")),
        ("Lstar", weight_label("Lstar")),
    )
    mono = _v4b_rows("v4b_mono", "monolithic")
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 4.05))
    panels = (
        (axes[0], "pressure", r"Relative pressure difference ($10^{-6}$)", "a"),
        (axes[1], "opening", r"Relative opening difference ($10^{-6}$)", "b"),
    )
    for ax, field, ylabel, letter in panels:
        for index, (key, label) in enumerate(series):
            time, relative = _aligned(_v4b_rows("v4b", key), mono, field)
            add_series(ax, time, relative * 1e6, key, label, (index, 2))
        ax.axhline(0.0, color=EXACT, lw=0.8, ls="--", zorder=1)
        ax.set_xlabel(r"$t$ (s)")
        ax.set_ylabel(ylabel)
        _style_axes(ax)
        _panel(ax, letter)
    handles, labels = axes[0].get_legend_handles_labels()
    _figure_legend(fig, handles, labels, ncol=3)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.90, bottom=0.22, wspace=0.32)
    save(fig, "v4b_reference")


def plot_v4b_dt() -> None:
    """Halved-step pressure and opening relative to the original schedule, plus iteration counts."""
    pairs = (
        ("Lkappa-1e-1", r"$\kappa=10^{-1}$"),
        ("Lstar", r"$L^\ast$"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 4.35))
    for key, label in pairs:
        spec = CURVE[key]
        coarse = read_csv(find_one("v4b", key) / "history.csv")
        fine = read_csv(find_one("v4b_dt", key) / "history.csv")
        time_p, rel_p = _aligned(fine, coarse, "pressure")
        time_w, rel_w = _aligned(fine, coarse, "opening")
        axes[0].plot(
            time_p, rel_p * 100.0, color=spec["color"], ls=spec["ls"], lw=1.2,
            marker=spec["marker"], ms=3.6, mew=0.7, markevery=2, label=label,
        )
        axes[1].plot(
            time_w, rel_w * 100.0, color=spec["color"], ls=spec["ls"], lw=1.2,
            marker=spec["marker"], ms=3.6, mew=0.7, markevery=2, label=label,
        )
        axes[2].plot(
            column(coarse, "time"), column(coarse, "n_iter"),
            color=spec["color"], ls="-", lw=1.2, marker=spec["marker"],
            ms=3.5, mew=0.7, markevery=2, label=f"{label}, original",
        )
        axes[2].plot(
            column(fine, "time"), column(fine, "n_iter"),
            color=spec["color"], ls="--", lw=1.15, marker=spec["marker"],
            ms=3.4, mew=0.7, mfc="white", markevery=3, label=f"{label}, halved",
        )
    axes[0].set_ylabel("Pressure difference (%)")
    axes[1].set_ylabel("Opening difference (%)")
    axes[2].set_ylabel("Iterations")
    for ax, letter in zip(axes, "abc"):
        ax.set_xlabel(r"$t$ (s)")
        _style_axes(ax)
        _panel(ax, letter)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    handles, labels = axes[2].get_legend_handles_labels()
    _figure_legend(fig, handles, labels, ncol=2)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.28, wspace=0.42)
    save(fig, "v4b_dt")


def plot_v4b_storage() -> None:
    """Storage injection. Open markers are runs that did not meet the tolerance."""
    finished = (
        ("v4b_storage_mono", "monolithic", "Monolithic", False),
        ("v4b_storage", "Lstar", weight_label("Lstar"), False),
        ("v4b_storage", "Lkappa-1e-2", weight_label("Lkappa-1e-2"), False),
        ("v4b_storage", "Lkappa-1e-3", weight_label("Lkappa-1e-3"), True),
        ("v4b_storage", "Lkappa-1e-4", weight_label("Lkappa-1e-4"), True),
        ("v4b_storage", "Lloc", weight_label("Lloc"), True),
    )
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 4.15))
    panels = (
        (axes[0], "pressure", 1e-6, "Mouth pressure (MPa)", "a"),
        (axes[1], "opening", 1e3, "Mouth opening (mm)", "b"),
        (axes[2], "n_iter", 1.0, "Iterations", "c"),
    )
    for ax, field, scale, ylabel, letter in panels:
        for index, (study, key, label, open_marker) in enumerate(finished):
            rows = _v4b_rows(study, key if key != "monolithic" else "monolithic")
            if key == "monolithic":
                ax.plot(
                    column(rows, "time"), column(rows, field) * scale,
                    color=EXACT, lw=1.25, ls="--", label=label, zorder=2,
                )
                continue
            spec = CURVE[key]
            y = column(rows, field) * scale
            ax.plot(
                column(rows, "time"), y, color=spec["color"], ls=spec["ls"], lw=1.15,
                marker=spec["marker"], ms=4.0, mew=0.8,
                mfc="white" if open_marker else spec["color"],
                markevery=(index % 2, 2), label=label, zorder=3,
            )
        ax.set_xlabel(r"$t$ (s)")
        ax.set_ylabel(ylabel)
        _style_axes(ax)
        _panel(ax, letter)
    axes[2].set_ylim(-10, 330)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.01), fontsize=8)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.28, wspace=0.42)
    save(fig, "v4b_storage")


def main() -> None:
    _font()
    rows = []
    rows.extend(plot_v1())
    rows.extend(plot_v2())
    rows.extend(plot_v3())
    rows.extend(plot_v4())
    rows.extend(plot_v4b())
    rows.extend(_v5_table())
    write_table(rows)
    plot_v1_history()
    plot_v2_history()
    plot_v3_all()
    plot_v4_profiles()
    plot_v4b_history()
    plot_v4b_reference()
    plot_v4b_dt()
    plot_v4b_storage()


if __name__ == "__main__":
    main()
