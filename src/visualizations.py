"""Matplotlib visualization generators for RNA Secondary Structure Prediction.

Produces publication-ready figures for:
    1. Upper-triangular DP Table heatmap with highlighted backtracking path.
    2. 2D RNA Arc Diagram showing color-coded base-pairing arcs above sequence.
    3. Runtime scaling plot comparing measured execution times vs. O(n^3).
    4. Parameter comparison bar chart across scoring modes and min_loop_length.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from src.nussinov_dp import (
    NussinovResult,
    SCORING_MODE_LABELS,
    ScoringMode,
    classify_pair_type,
)

# Color palettes designed for clarity and colorblind-friendly distinction
BASE_COLORS: Dict[str, str] = {
    "A": "#10B981",  # Emerald
    "U": "#EF4444",  # Coral Red
    "G": "#F59E0B",  # Amber
    "C": "#3B82F6",  # Royal Blue
}

PAIR_ARC_STYLES: Dict[str, Dict[str, object]] = {
    "GC": {"color": "#1D4ED8", "linestyle": "-", "linewidth": 2.2, "label": "G-C (3 H-bonds)"},
    "AU": {"color": "#059669", "linestyle": "-", "linewidth": 1.8, "label": "A-U (2 H-bonds)"},
    "GU": {"color": "#D97706", "linestyle": "--", "linewidth": 1.8, "label": "G-U (Wobble)"},
}

ACTION_HIGHLIGHT_COLORS: Dict[str, Dict[str, object]] = {
    "PAIR": {"edgecolor": "#DC2626", "linewidth": 2.4, "linestyle": "-"},
    "BIFURCATE": {"edgecolor": "#F97316", "linewidth": 2.2, "linestyle": "--"},
    "SKIP_LEFT": {"edgecolor": "#1E293B", "linewidth": 1.4, "linestyle": "-"},
    "SKIP_RIGHT": {"edgecolor": "#1E293B", "linewidth": 1.4, "linestyle": "-"},
    "BASE_CASE": {"edgecolor": "#64748B", "linewidth": 1.2, "linestyle": ":"},
}


def _create_figure(figsize: Tuple[float, float], dpi: int = 130) -> Figure:
    """Create a standalone Matplotlib Figure attached to an Agg canvas."""
    fig = Figure(figsize=figsize, dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    return fig


def plot_dp_heatmap(
    result: NussinovResult,
    show_values: Optional[bool] = None,
    max_annot_n: int = 24,
    figsize: Optional[Tuple[float, float]] = None,
) -> Figure:
    """Plot the upper-triangular DP matrix heatmap with backtracking highlights.

    Args:
        result: Completed NussinovResult from solve_nussinov().
        show_values: Force numeric cell annotations on/off. If None, enabled
            automatically when sequence length n <= max_annot_n.
        max_annot_n: Maximum sequence length for automatic numeric cell text.
        figsize: Optional (width, height) tuple in inches.

    Returns:
        Matplotlib Figure object.
    """
    seq = result.sequence
    n = len(seq)
    dp = result.dp_table.astype(float)

    if figsize is None:
        side = min(max(6.2, n * 0.34), 10.5)
        figsize = (side + 1.2, side)

    fig = _create_figure(figsize=figsize)
    ax = fig.add_subplot(111)

    # Mask strict lower triangle (i > j) so only valid intervals [i..j] are colored
    mask = np.tril(np.ones((n, n), dtype=bool), k=-1)
    masked_dp = np.ma.masked_array(dp, mask=mask)

    cmap = fig.canvas.figure.gca()  # unused; fetch matplotlib colormap cleanly
    del cmap
    from matplotlib import colormaps

    ylgnbu = colormaps["YlGnBu"].copy()
    ylgnbu.set_bad(color="#F8FAFC")

    vmax = max(float(np.max(dp)), 1.0)
    im = ax.imshow(
        masked_dp,
        cmap=ylgnbu,
        vmin=0.0,
        vmax=vmax,
        origin="upper",
        interpolation="nearest",
        aspect="equal",
    )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("dp[i][j] Score", fontsize=10, fontweight="bold")

    # Map each visited backtracking cell to its highest-priority action for coloring
    cell_actions: Dict[Tuple[int, int], str] = {}
    for step in result.trace:
        cell_actions[(step.i, step.j)] = step.action

    for (ci, cj), action in cell_actions.items():
        style = ACTION_HIGHLIGHT_COLORS.get(
            action, ACTION_HIGHLIGHT_COLORS["SKIP_LEFT"]
        )
        rect = Rectangle(
            (cj - 0.5, ci - 0.5),
            1.0,
            1.0,
            fill=False,
            edgecolor=style["edgecolor"],
            linewidth=style["linewidth"],
            linestyle=style["linestyle"],
            zorder=4 if action in ("PAIR", "BIFURCATE") else 3,
        )
        ax.add_patch(rect)

    # Annotate numeric DP scores for compact matrices
    annotate = (n <= max_annot_n) if show_values is None else show_values
    if annotate:
        font_size = max(6.5, min(10.0, 140.0 / max(n, 1)))
        for i in range(n):
            for j in range(i, n):
                val = int(result.dp_table[i, j])
                norm_val = val / vmax if vmax > 0 else 0.0
                text_color = "white" if norm_val > 0.58 else "#0F172A"
                weight = "bold" if (i, j) in cell_actions else "normal"
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=font_size,
                    fontweight=weight,
                    zorder=5,
                )

    # Configure axis ticks with index:base labels for readable sizes
    if n <= 32:
        tick_positions = np.arange(n)
        tick_labels = [f"{idx}:{base}" for idx, base in enumerate(seq)]
        tick_fs = max(7.0, min(9.5, 180.0 / max(n, 1)))
        ax.set_xticks(tick_positions)
        ax.set_yticks(tick_positions)
        ax.set_xticklabels(tick_labels, rotation=90, fontsize=tick_fs)
        ax.set_yticklabels(tick_labels, fontsize=tick_fs)
    else:
        step = max(5, n // 12)
        ticks = np.arange(0, n, step)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels([f"{t}:{seq[t]}" for t in ticks], rotation=45, fontsize=8.5)
        ax.set_yticklabels([f"{t}:{seq[t]}" for t in ticks], fontsize=8.5)

    # Subtle grid lines for small matrices
    if n <= 35:
        ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
        ax.grid(which="minor", color="#E2E8F0", linestyle="-", linewidth=0.5)
        ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_xlabel("End Index j (Base)", fontsize=10, fontweight="bold", labelpad=8)
    ax.set_ylabel("Start Index i (Base)", fontsize=10, fontweight="bold", labelpad=8)
    ax.set_title(
        f"Upper-Triangular DP Matrix & Backtracking Path\n"
        f"n={n} | Mode: {result.scoring_mode.value} | min_loop={result.min_loop_length} | "
        f"Optimal Score={result.optimal_score}",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )

    legend_handles = [
        Patch(facecolor="none", edgecolor="#DC2626", linewidth=2.2, label="Backtrack: PAIR"),
        Patch(
            facecolor="none",
            edgecolor="#F97316",
            linewidth=2.0,
            linestyle="--",
            label="Backtrack: BIFURCATE",
        ),
        Patch(
            facecolor="none",
            edgecolor="#1E293B",
            linewidth=1.4,
            label="Backtrack: SKIP / Path",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower left",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=8.5,
    )

    fig.tight_layout()
    return fig


def plot_rna_arc_diagram(
    result: NussinovResult,
    figsize: Optional[Tuple[float, float]] = None,
) -> Figure:
    """Plot a 2D RNA Arc Diagram with color-coded base-pairing arcs above sequence.

    Args:
        result: Completed NussinovResult from solve_nussinov().
        figsize: Optional (width, height) tuple in inches.

    Returns:
        Matplotlib Figure object.
    """
    seq = result.sequence
    n = len(seq)
    pairs = result.base_pairs
    dot_bracket = result.dot_bracket

    if figsize is None:
        width = min(max(8.5, n * 0.24), 14.0)
        figsize = (width, 4.8)

    fig = _create_figure(figsize=figsize)
    ax = fig.add_subplot(111)

    xs = np.arange(n, dtype=float)
    # Draw RNA backbone line along y = 0
    ax.plot(xs, np.zeros(n), color="#CBD5E1", linewidth=2.0, zorder=1)

    max_arc_height = 1.0
    theta = np.linspace(0.0, np.pi, 120)

    for i, j in pairs:
        pair_type = classify_pair_type(seq[i], seq[j])
        style = PAIR_ARC_STYLES[pair_type]
        center = 0.5 * (i + j)
        radius = 0.5 * (j - i)
        arc_x = center + radius * np.cos(theta)
        # Compress height gently for very long sequences so arcs stay proportional
        height_scale = 0.72 if n > 40 else 0.85
        arc_y = radius * height_scale * np.sin(theta)
        max_arc_height = max(max_arc_height, float(np.max(arc_y)))
        ax.plot(
            arc_x,
            arc_y,
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=style["linewidth"],
            alpha=0.9,
            zorder=2,
        )

    # Plot nucleotide nodes along the backbone
    marker_size = max(24, min(210, int(1900 / max(n, 8))))
    node_colors = [BASE_COLORS.get(ch, "#64748B") for ch in seq]
    ax.scatter(
        xs,
        np.zeros(n),
        s=marker_size,
        c=node_colors,
        edgecolors="#0F172A",
        linewidths=0.6 if n <= 50 else 0.3,
        zorder=3,
    )

    # Add nucleotide letters, dot-bracket row, and index ticks
    y_span = max(max_arc_height, 2.5)
    if n <= 65:
        base_fs = max(6.5, min(10.0, 260.0 / max(n, 15)))
        db_fs = max(6.5, min(9.5, 240.0 / max(n, 15)))
        idx_fs = max(6.0, min(8.0, 200.0 / max(n, 15)))
        for idx, (base, db_ch) in enumerate(zip(seq, dot_bracket)):
            ax.text(
                idx,
                -0.11 * y_span,
                base,
                ha="center",
                va="top",
                fontsize=base_fs,
                fontweight="bold",
                color="#0F172A",
            )
            ax.text(
                idx,
                -0.21 * y_span,
                db_ch,
                ha="center",
                va="top",
                fontsize=db_fs,
                fontfamily="monospace",
                color="#334155",
            )
            if n <= 30 or idx % 5 == 0 or idx == n - 1:
                ax.text(
                    idx,
                    -0.31 * y_span,
                    str(idx),
                    ha="center",
                    va="top",
                    fontsize=idx_fs,
                    color="#64748B",
                )
        bottom_lim = -0.42 * y_span
    else:
        # Compact labeling for very long RNA sequences (e.g., 76-nt tRNA)
        tick_step = max(5, n // 15)
        for idx in range(0, n, tick_step):
            ax.text(
                idx,
                -0.12 * y_span,
                f"{idx}:{seq[idx]}",
                ha="center",
                va="top",
                fontsize=7.5,
                color="#334155",
            )
        bottom_lim = -0.26 * y_span

    if not pairs:
        ax.text(
            0.5 * (n - 1),
            0.55 * y_span,
            "No base pairs formed under current constraints",
            ha="center",
            va="center",
            fontsize=10.5,
            style="italic",
            color="#64748B",
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
        )

    ax.set_xlim(-1.0, max(n, 1))
    ax.set_ylim(bottom_lim, max_arc_height * 1.18 + 0.4)
    ax.axis("off")

    breakdown = result.pair_breakdown
    ax.set_title(
        f"2D RNA Secondary Structure Arc Diagram (n={n} nt)\n"
        f"Pairs: {len(pairs)} (G-C: {breakdown['GC']}, A-U: {breakdown['AU']}, "
        f"G-U: {breakdown['GU']}) | Optimal Score: {result.optimal_score}",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=style["linewidth"],
            label=f"{style['label']} ({breakdown[ptype]})",
        )
        for ptype, style in PAIR_ARC_STYLES.items()
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=8.5,
    )

    fig.tight_layout()
    return fig


def plot_runtime_scaling(
    benchmark_df: pd.DataFrame,
    fit_stats: Optional[Dict[str, float]] = None,
    figsize: Tuple[float, float] = (11.5, 4.6),
) -> Figure:
    """Plot empirical DP execution time against theoretical O(n^3) scaling.

    Displays a dual-panel chart:
        - Left: Linear scale with measured runtime vs. least-squares fitted c * n^3.
        - Right: Log-log scale showing empirical power-law slope vs. theoretical slope 3.

    Args:
        benchmark_df: DataFrame with columns ['n', 'mean_time_ms', 'theoretical_n3_ms']
            and optional 'std_time_ms'.
        fit_stats: Optional dict containing 'c_coeff', 'r_squared', 'empirical_exponent'.
        figsize: Figure size in inches.

    Returns:
        Matplotlib Figure object.
    """
    fig = _create_figure(figsize=figsize)
    ax_lin = fig.add_subplot(121)
    ax_log = fig.add_subplot(122)

    ns = benchmark_df["n"].to_numpy(dtype=float)
    times = benchmark_df["mean_time_ms"].to_numpy(dtype=float)
    stds = (
        benchmark_df["std_time_ms"].to_numpy(dtype=float)
        if "std_time_ms" in benchmark_df.columns
        else None
    )

    # Smooth theoretical c * n^3 curve
    if fit_stats and "c_coeff" in fit_stats:
        c_coeff = fit_stats["c_coeff"]
        r2 = fit_stats.get("r_squared", float("nan"))
        emp_exp = fit_stats.get("empirical_exponent", float("nan"))
    else:
        n3 = ns ** 3
        c_coeff = float(np.dot(n3, times) / np.dot(n3, n3)) if np.dot(n3, n3) > 0 else 0.0
        pred = c_coeff * n3
        ss_res = float(np.sum((times - pred) ** 2))
        ss_tot = float(np.sum((times - np.mean(times)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
        pos_mask = (ns > 0) & (times > 0)
        emp_exp = (
            float(np.polyfit(np.log10(ns[pos_mask]), np.log10(times[pos_mask]), 1)[0])
            if np.sum(pos_mask) >= 2
            else float("nan")
        )

    n_dense = np.linspace(float(np.min(ns)), float(np.max(ns)), 200)
    t_dense = c_coeff * (n_dense ** 3)

    # Panel 1: Linear scale
    if stds is not None:
        ax_lin.errorbar(
            ns,
            times,
            yerr=stds,
            fmt="o-",
            color="#1D4ED8",
            ecolor="#93C5FD",
            capsize=3.5,
            linewidth=2.0,
            markersize=6,
            label="Measured Runtime (mean ± std)",
            zorder=3,
        )
    else:
        ax_lin.plot(
            ns,
            times,
            "o-",
            color="#1D4ED8",
            linewidth=2.0,
            markersize=6,
            label="Measured Runtime",
            zorder=3,
        )

    ax_lin.plot(
        n_dense,
        t_dense,
        "--",
        color="#DC2626",
        linewidth=2.0,
        label=f"Theoretical O(n³): c·n³ (R²={r2:.4f})",
        zorder=2,
    )
    ax_lin.set_title("Runtime Scaling vs. Theoretical O(n³)", fontsize=11, fontweight="bold")
    ax_lin.set_xlabel("Sequence Length (n)", fontsize=10, fontweight="bold")
    ax_lin.set_ylabel("Execution Time (ms)", fontsize=10, fontweight="bold")
    ax_lin.grid(True, linestyle=":", alpha=0.6)
    ax_lin.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")

    # Panel 2: Log-log scale
    pos_mask = (ns > 0) & (times > 0)
    if np.any(pos_mask):
        ax_log.loglog(
            ns[pos_mask],
            times[pos_mask],
            "o-",
            color="#059669",
            linewidth=2.0,
            markersize=6,
            label=f"Empirical (slope ≈ {emp_exp:.2f})",
            zorder=3,
        )
        t_ref = c_coeff * (n_dense ** 3)
        valid_ref = t_ref > 0
        if np.any(valid_ref):
            ax_log.loglog(
                n_dense[valid_ref],
                t_ref[valid_ref],
                "--",
                color="#DC2626",
                linewidth=1.8,
                label="Reference Slope = 3.0 (O(n³))",
                zorder=2,
            )
    ax_log.set_title("Log-Log Complexity Verification", fontsize=11, fontweight="bold")
    ax_log.set_xlabel("Sequence Length n (log scale)", fontsize=10, fontweight="bold")
    ax_log.set_ylabel("Execution Time ms (log scale)", fontsize=10, fontweight="bold")
    ax_log.grid(True, which="both", linestyle=":", alpha=0.55)
    ax_log.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")

    fig.tight_layout()
    return fig


def plot_parameter_comparison(
    comparison_df: pd.DataFrame,
    metric: str = "optimal_score",
    figsize: Tuple[float, float] = (9.8, 4.4),
) -> Figure:
    """Plot a grouped bar chart comparing scoring modes across min_loop_length values.

    Args:
        comparison_df: DataFrame returned by experiments.run_parameter_comparison().
        metric: Column name to plot ('optimal_score' or 'total_pairs').
        figsize: Figure size in inches.

    Returns:
        Matplotlib Figure object.
    """
    fig = _create_figure(figsize=figsize)
    ax = fig.add_subplot(111)

    loop_values = sorted(comparison_df["min_loop_length"].unique())
    modes = [
        ScoringMode.WATSON_CRICK.value,
        ScoringMode.WOBBLE.value,
        ScoringMode.WEIGHTED_HBONDS.value,
    ]
    mode_colors = {
        ScoringMode.WATSON_CRICK.value: "#2563EB",
        ScoringMode.WOBBLE.value: "#059669",
        ScoringMode.WEIGHTED_HBONDS.value: "#D97706",
    }

    x = np.arange(len(loop_values), dtype=float)
    bar_width = 0.25

    for idx, mode_val in enumerate(modes):
        sub = comparison_df[comparison_df["scoring_mode"] == mode_val].set_index(
            "min_loop_length"
        )
        heights = [float(sub.loc[lv, metric]) if lv in sub.index else 0.0 for lv in loop_values]
        offset = (idx - 1) * bar_width
        bars = ax.bar(
            x + offset,
            heights,
            width=bar_width,
            color=mode_colors[mode_val],
            label=SCORING_MODE_LABELS[ScoringMode(mode_val)],
            edgecolor="#0F172A",
            linewidth=0.5,
        )
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + max(heights + [1.0]) * 0.015,
                f"{int(h)}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color="#1E293B",
            )

    metric_title = (
        "Optimal DP Score" if metric == "optimal_score" else "Total Base Pairs"
    )
    ax.set_xticks(x)
    ax.set_xticklabels([f"min_loop = {lv}" for lv in loop_values], fontsize=9.5)
    ax.set_ylabel(metric_title, fontsize=10, fontweight="bold")
    ax.set_title(
        f"Parameter Sensitivity: {metric_title} Across Scoring Modes & Loop Lengths",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white")

    fig.tight_layout()
    return fig
