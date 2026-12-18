"""Automated experimental runner for SBES 252 Project 2.

Executes:
    1. Core curated test cases & edge-case validation suite.
    2. Parameter sensitivity comparison across scoring modes and min_loop_length.
    3. Empirical runtime scaling benchmark vs. theoretical O(n^3) complexity.
    4. Optional CSV and PNG artifact export for reports and presentations.

Can be imported by the Streamlit GUI (`app.py`) or executed directly via:
    python src/experiments.py [--output-dir outputs]
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Allow direct execution via `python src/experiments.py` from the project root
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.datasets import ALL_TEST_CASES, CORE_TEST_CASES, RNATestCase
from src.nussinov_dp import ScoringMode, solve_nussinov
from src.visualizations import (
    plot_dp_heatmap,
    plot_parameter_comparison,
    plot_rna_arc_diagram,
    plot_runtime_scaling,
)


def run_core_and_edge_suite(
    test_cases: Sequence[RNATestCase] = ALL_TEST_CASES,
) -> pd.DataFrame:
    """Run all curated core test cases and edge cases and verify behavior.

    Returns:
        DataFrame summarizing pass/fail status, optimal score, base-pair counts,
        dot-bracket notation, runtime, and notices/errors for every test case.
    """
    rows: List[Dict[str, object]] = []

    for tc in test_cases:
        if tc.expect_error:
            try:
                solve_nussinov(
                    tc.sequence,
                    scoring_mode=tc.default_scoring_mode,
                    min_loop_length=tc.default_min_loop_length,
                    auto_convert_t_to_u=tc.auto_convert_t_to_u,
                )
                rows.append(
                    {
                        "id": tc.id,
                        "name": tc.name,
                        "category": tc.category,
                        "length": len(tc.sequence),
                        "scoring_mode": tc.default_scoring_mode.value,
                        "min_loop_length": tc.default_min_loop_length,
                        "status": "FAIL",
                        "optimal_score": None,
                        "total_pairs": None,
                        "dot_bracket": "",
                        "runtime_ms": None,
                        "message": "Expected ValueError was NOT raised.",
                    }
                )
            except ValueError as exc:
                err_msg = str(exc)
                matched = (
                    tc.expected_error_substring is None
                    or tc.expected_error_substring.lower() in err_msg.lower()
                )
                rows.append(
                    {
                        "id": tc.id,
                        "name": tc.name,
                        "category": tc.category,
                        "length": len(tc.sequence),
                        "scoring_mode": tc.default_scoring_mode.value,
                        "min_loop_length": tc.default_min_loop_length,
                        "status": "PASS" if matched else "FAIL",
                        "optimal_score": None,
                        "total_pairs": None,
                        "dot_bracket": "N/A (Error Raised)",
                        "runtime_ms": 0.0,
                        "message": f"Caught expected ValueError: {err_msg}",
                    }
                )
        else:
            try:
                res = solve_nussinov(
                    tc.sequence,
                    scoring_mode=tc.default_scoring_mode,
                    min_loop_length=tc.default_min_loop_length,
                    auto_convert_t_to_u=tc.auto_convert_t_to_u,
                    verify=True,
                )
                msg = res.notice if res.notice else "Verified optimal & non-crossing."
                rows.append(
                    {
                        "id": tc.id,
                        "name": tc.name,
                        "category": tc.category,
                        "length": len(res.sequence),
                        "scoring_mode": res.scoring_mode.value,
                        "min_loop_length": res.min_loop_length,
                        "status": "PASS",
                        "optimal_score": res.optimal_score,
                        "total_pairs": len(res.base_pairs),
                        "dot_bracket": res.dot_bracket,
                        "runtime_ms": round(res.execution_time_ms, 3),
                        "message": msg,
                    }
                )
            except Exception as exc:  # pragma: no cover - defensive reporting
                rows.append(
                    {
                        "id": tc.id,
                        "name": tc.name,
                        "category": tc.category,
                        "length": len(tc.sequence),
                        "scoring_mode": tc.default_scoring_mode.value,
                        "min_loop_length": tc.default_min_loop_length,
                        "status": "FAIL",
                        "optimal_score": None,
                        "total_pairs": None,
                        "dot_bracket": "",
                        "runtime_ms": None,
                        "message": f"Unexpected error: {exc}",
                    }
                )

    return pd.DataFrame(rows)


def run_parameter_comparison(
    raw_sequence: str,
    min_loop_lengths: Iterable[int] = (0, 1, 2, 3, 4, 5),
    auto_convert_t_to_u: bool = False,
) -> pd.DataFrame:
    """Compare optimal folding across all 3 scoring modes and loop length settings.

    Args:
        raw_sequence: Valid RNA (or DNA if auto_convert_t_to_u=True) sequence.
        min_loop_lengths: Sequence of min_loop_length values to evaluate.
        auto_convert_t_to_u: Whether to convert DNA 'T' -> RNA 'U'.

    Returns:
        DataFrame with one row per (scoring_mode, min_loop_length) combination.
    """
    rows: List[Dict[str, object]] = []
    for mode in ScoringMode:
        for min_loop in min_loop_lengths:
            res = solve_nussinov(
                raw_sequence,
                scoring_mode=mode,
                min_loop_length=int(min_loop),
                auto_convert_t_to_u=auto_convert_t_to_u,
                verify=True,
            )
            rows.append(
                {
                    "scoring_mode": mode.value,
                    "min_loop_length": int(min_loop),
                    "optimal_score": res.optimal_score,
                    "total_pairs": len(res.base_pairs),
                    "gc_pairs": res.pair_breakdown["GC"],
                    "au_pairs": res.pair_breakdown["AU"],
                    "gu_pairs": res.pair_breakdown["GU"],
                    "runtime_ms": round(res.execution_time_ms, 3),
                    "dot_bracket": res.dot_bracket,
                }
            )
    return pd.DataFrame(rows)


def generate_random_rna(length: int, rng: random.Random) -> str:
    """Generate a uniform random RNA sequence over {A, U, C, G}."""
    bases = ("A", "U", "C", "G")
    return "".join(rng.choice(bases) for _ in range(length))


def run_runtime_benchmark(
    lengths: Sequence[int] = (10, 20, 30, 40, 50, 60, 70, 80),
    scoring_mode: ScoringMode = ScoringMode.WEIGHTED_HBONDS,
    min_loop_length: int = 3,
    repeats: int = 3,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Benchmark DP execution time across sequence lengths and fit O(n^3).

    Args:
        lengths: Sequence lengths n to benchmark.
        scoring_mode: Scoring mode to use during benchmarking.
        min_loop_length: Minimum loop length parameter.
        repeats: Number of random sequences timed per length n.
        seed: Random seed for reproducible benchmarking.

    Returns:
        Tuple of (benchmark_df, fit_stats) where fit_stats contains:
            - c_coeff: Least-squares coefficient c in time ≈ c * n^3
            - r_squared: Coefficient of determination (R^2) for the n^3 fit
            - empirical_exponent: Log-log regression slope (expected ≈ 3.0)
    """
    rng = random.Random(seed)
    rows: List[Dict[str, object]] = []

    for n in lengths:
        timings: List[float] = []
        scores: List[int] = []
        for _ in range(max(1, repeats)):
            seq = generate_random_rna(int(n), rng)
            res = solve_nussinov(
                seq,
                scoring_mode=scoring_mode,
                min_loop_length=min_loop_length,
                verify=False,  # Benchmark pure DP + backtracking speed
            )
            timings.append(res.execution_time_ms)
            scores.append(res.optimal_score)

        rows.append(
            {
                "n": int(n),
                "mean_time_ms": float(np.mean(timings)),
                "min_time_ms": float(np.min(timings)),
                "std_time_ms": float(np.std(timings)),
                "mean_score": float(np.mean(scores)),
            }
        )

    df = pd.DataFrame(rows)
    ns = df["n"].to_numpy(dtype=float)
    mean_t = df["mean_time_ms"].to_numpy(dtype=float)
    n3 = ns ** 3

    # Fit t(n) = c * n^3 through the origin via least squares
    denom = float(np.dot(n3, n3))
    c_coeff = float(np.dot(n3, mean_t) / denom) if denom > 0 else 0.0
    theoretical = c_coeff * n3
    df["theoretical_n3_ms"] = theoretical

    ss_res = float(np.sum((mean_t - theoretical) ** 2))
    ss_tot = float(np.sum((mean_t - np.mean(mean_t)) ** 2))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0

    # Empirical exponent from log-log regression on n >= 20 (or all positive points)
    fit_mask = (ns >= 20) & (mean_t > 0)
    if np.sum(fit_mask) < 2:
        fit_mask = (ns > 0) & (mean_t > 0)
    empirical_exponent = (
        float(np.polyfit(np.log10(ns[fit_mask]), np.log10(mean_t[fit_mask]), 1)[0])
        if np.sum(fit_mask) >= 2
        else float("nan")
    )

    fit_stats = {
        "c_coeff": c_coeff,
        "r_squared": r_squared,
        "empirical_exponent": empirical_exponent,
    }
    return df, fit_stats


def export_experiment_artifacts(
    output_dir: Optional[Path] = None,
    benchmark_lengths: Sequence[int] = (10, 20, 30, 40, 50, 60, 70, 80),
) -> Dict[str, Path]:
    """Run all experiments and export summary CSV tables and PNG plots.

    Args:
        output_dir: Directory where CSV and PNG files will be written.
            Defaults to `<project_root>/outputs`.
        benchmark_lengths: Lengths to include in the runtime benchmark.

    Returns:
        Dictionary mapping artifact names to their written file paths.
    """
    out = Path(output_dir) if output_dir is not None else (_PROJECT_ROOT / "outputs")
    out.mkdir(parents=True, exist_ok=True)
    artifacts: Dict[str, Path] = {}

    # 1. Core & Edge-Case Suite
    suite_df = run_core_and_edge_suite()
    suite_csv = out / "test_suite_results.csv"
    suite_df.to_csv(suite_csv, index=False)
    artifacts["test_suite_csv"] = suite_csv

    # 2. Parameter Comparison on Classic Hairpin & Teaching Example
    teaching_case = CORE_TEST_CASES[0]
    param_df = run_parameter_comparison(
        teaching_case.sequence, min_loop_lengths=(0, 1, 2, 3, 4, 5)
    )
    param_csv = out / "parameter_comparison.csv"
    param_df.to_csv(param_csv, index=False)
    artifacts["parameter_comparison_csv"] = param_csv

    param_fig = plot_parameter_comparison(param_df, metric="optimal_score")
    param_png = out / "parameter_comparison.png"
    param_fig.savefig(param_png, dpi=150, bbox_inches="tight")
    artifacts["parameter_comparison_png"] = param_png

    # 3. Showcase Figures for Teaching Example & Bifurcation Example
    teaching_res = solve_nussinov(
        teaching_case.sequence,
        scoring_mode=ScoringMode.WOBBLE,
        min_loop_length=3,
    )
    heatmap_fig = plot_dp_heatmap(teaching_res)
    heatmap_png = out / "teaching_dp_heatmap.png"
    heatmap_fig.savefig(heatmap_png, dpi=150, bbox_inches="tight")
    artifacts["teaching_heatmap_png"] = heatmap_png

    bif_case = CORE_TEST_CASES[2]
    bif_res = solve_nussinov(
        bif_case.sequence,
        scoring_mode=ScoringMode.WATSON_CRICK,
        min_loop_length=3,
    )
    arc_fig = plot_rna_arc_diagram(bif_res)
    arc_png = out / "bifurcation_arc_diagram.png"
    arc_fig.savefig(arc_png, dpi=150, bbox_inches="tight")
    artifacts["bifurcation_arc_png"] = arc_png

    # 4. Runtime Scaling Benchmark
    bench_df, fit_stats = run_runtime_benchmark(lengths=benchmark_lengths, repeats=3)
    bench_csv = out / "runtime_benchmark.csv"
    bench_df.to_csv(bench_csv, index=False)
    artifacts["runtime_benchmark_csv"] = bench_csv

    scale_fig = plot_runtime_scaling(bench_df, fit_stats=fit_stats)
    scale_png = out / "runtime_scaling.png"
    scale_fig.savefig(scale_png, dpi=150, bbox_inches="tight")
    artifacts["runtime_scaling_png"] = scale_png

    return artifacts


def main() -> None:
    """CLI entrypoint for running the full experimental pipeline."""
    parser = argparse.ArgumentParser(
        description="Run SBES 252 RNA Secondary Structure DP experiments."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_PROJECT_ROOT / "outputs",
        help="Directory to export CSV tables and PNG plots (default: outputs/).",
    )
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="Run and print summaries to stdout without writing output files.",
    )
    args = parser.parse_args()

    print("=" * 78)
    print("SBES 252 - Project 2: RNA Secondary Structure Prediction (Nussinov DP)")
    print("=" * 78)

    # 1. Core & Edge-Case Suite
    print("\n[1/3] Running Core Test Cases & Edge-Case Suite...")
    suite_df = run_core_and_edge_suite()
    display_cols = [
        "id",
        "category",
        "length",
        "scoring_mode",
        "status",
        "optimal_score",
        "total_pairs",
        "runtime_ms",
    ]
    print(suite_df[display_cols].to_string(index=False))
    passed = int((suite_df["status"] == "PASS").sum())
    print(f"Summary: {passed}/{len(suite_df)} test cases PASSED.")
    if passed != len(suite_df):
        sys.exit(1)

    # 2. Parameter Comparison on Bifurcation & Teaching Case
    print("\n[2/3] Parameter Comparison on Teaching Example (GGGAAAUCC)...")
    param_df = run_parameter_comparison("GGGAAAUCC", min_loop_lengths=(0, 1, 2, 3, 4))
    print(
        param_df[
            [
                "scoring_mode",
                "min_loop_length",
                "optimal_score",
                "total_pairs",
                "gc_pairs",
                "au_pairs",
                "gu_pairs",
                "dot_bracket",
            ]
        ].to_string(index=False)
    )

    # 3. Runtime Benchmark
    print("\n[3/3] Running Empirical Runtime Scaling Benchmark (n = 10..80)...")
    bench_df, fit_stats = run_runtime_benchmark(
        lengths=(10, 20, 30, 40, 50, 60, 70, 80), repeats=3
    )
    print(
        bench_df[["n", "mean_time_ms", "std_time_ms", "theoretical_n3_ms"]].to_string(
            index=False, float_format=lambda v: f"{v:.3f}"
        )
    )
    print(
        f"O(n^3) Fit -> c = {fit_stats['c_coeff']:.3e} ms/nt^3 | "
        f"R^2 = {fit_stats['r_squared']:.4f} | "
        f"Log-Log Empirical Exponent = {fit_stats['empirical_exponent']:.2f}"
    )

    if not args.no_export:
        artifacts = export_experiment_artifacts(output_dir=args.output_dir)
        print(f"\nExported {len(artifacts)} experiment artifacts to: {args.output_dir}")
        for key, path in artifacts.items():
            print(f"  - {key}: {path.name}")


if __name__ == "__main__":
    main()
