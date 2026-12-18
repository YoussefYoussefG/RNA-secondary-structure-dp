"""Interactive Streamlit GUI for SBES 252 - Project 2.

RNA Secondary Structure Prediction Using Dynamic Programming
(Nussinov / Weighted Nussinov Bottom-Up Interval DP Algorithm).

Launch with:
    streamlit run app.py
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from src.datasets import ALL_TEST_CASES, CORE_TEST_CASES, TEST_CASE_BY_NAME, parse_fasta_or_text
from src.experiments import (
    run_core_and_edge_suite,
    run_parameter_comparison,
    run_runtime_benchmark,
)
from src.nussinov_dp import (
    NussinovResult,
    SCORING_MODE_LABELS,
    ScoringMode,
    solve_nussinov,
)
from src.visualizations import (
    plot_dp_heatmap,
    plot_parameter_comparison,
    plot_rna_arc_diagram,
    plot_runtime_scaling,
)

# -----------------------------------------------------------------------------
# Page Configuration & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="SBES 252 | RNA Secondary Structure DP Predictor",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .dot-bracket-box {
            background-color: #0F172A;
            color: #F8FAFC;
            padding: 1rem 1.25rem;
            border-radius: 0.6rem;
            font-family: "JetBrains Mono", "Fira Code", "Consolas", monospace;
            font-size: 0.96rem;
            line-height: 1.55;
            overflow-x: auto;
            white-space: pre;
            border: 1px solid #334155;
        }
        .section-caption {
            color: #64748B;
            font-size: 0.9rem;
            margin-top: -0.4rem;
            margin-bottom: 0.8rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Session State Helpers
# -----------------------------------------------------------------------------
def _init_session_state() -> None:
    default_case = CORE_TEST_CASES[0]
    if "selected_case_name" not in st.session_state:
        st.session_state["selected_case_name"] = default_case.name
    if "sequence_input" not in st.session_state:
        st.session_state["sequence_input"] = default_case.sequence
    if "last_uploaded_key" not in st.session_state:
        st.session_state["last_uploaded_key"] = None
    if "suite_df" not in st.session_state:
        st.session_state["suite_df"] = None
    if "bench_result" not in st.session_state:
        st.session_state["bench_result"] = None


def _on_test_case_change() -> None:
    choice = st.session_state["selected_case_name"]
    if choice in TEST_CASE_BY_NAME:
        st.session_state["sequence_input"] = TEST_CASE_BY_NAME[choice].sequence


def _format_aligned_structure(sequence: str, dot_bracket: str, width: int = 60) -> str:
    """Format sequence, dot-bracket notation, and 0-based index ruler in aligned blocks."""
    lines: List[str] = []
    n = len(sequence)
    for start in range(0, n, width):
        end = min(start + width, n)
        chunk_seq = sequence[start:end]
        chunk_db = dot_bracket[start:end]
        ruler_chars = [" "] * len(chunk_seq)
        for offset in range(0, len(chunk_seq), 10):
            label = str(start + offset)
            for idx, ch in enumerate(label):
                if offset + idx < len(ruler_chars):
                    ruler_chars[offset + idx] = ch
        lines.append(f"Pos  : {''.join(ruler_chars)}")
        lines.append(f"RNA  : {chunk_seq}")
        lines.append(f"Fold : {chunk_db}")
        if end < n:
            lines.append("")
    return "\n".join(lines)


def _build_dp_slice_dataframe(
    result: NussinovResult, start_idx: int, end_idx: int
) -> Tuple[pd.DataFrame, Dict[Tuple[int, int], str]]:
    """Build a display DataFrame for DP slice [start_idx..end_idx] (inclusive)."""
    seq = result.sequence
    sub_dp = result.dp_table[start_idx : end_idx + 1, start_idx : end_idx + 1]
    labels = [f"{idx}:{seq[idx]}" for idx in range(start_idx, end_idx + 1)]
    size = end_idx - start_idx + 1

    data: List[List[str]] = []
    for r in range(size):
        row_vals: List[str] = []
        for c in range(size):
            if r > c:
                row_vals.append("")
            else:
                row_vals.append(str(int(sub_dp[r, c])))
        data.append(row_vals)

    df = pd.DataFrame(data, index=labels, columns=labels)

    cell_actions: Dict[Tuple[int, int], str] = {}
    for step in result.trace:
        if start_idx <= step.i <= end_idx and start_idx <= step.j <= end_idx:
            cell_actions[(step.i - start_idx, step.j - start_idx)] = step.action

    return df, cell_actions


def _style_dp_dataframe(
    df: pd.DataFrame, cell_actions: Dict[Tuple[int, int], str]
) -> pd.io.formats.style.Styler:
    """Highlight backtracking cells (PAIR, BIFURCATE, SKIP) in the DP DataFrame."""
    nrows, ncols = df.shape

    def _highlight_matrix(_: pd.DataFrame) -> pd.DataFrame:
        styles = pd.DataFrame("", index=df.index, columns=df.columns)
        for r in range(nrows):
            for c in range(ncols):
                if r > c:
                    styles.iat[r, c] = "background-color: #F8FAFC; color: #CBD5E1;"
                elif (r, c) in cell_actions:
                    action = cell_actions[(r, c)]
                    if action == "PAIR":
                        styles.iat[r, c] = (
                            "background-color: #FEE2E2; color: #991B1B; font-weight: 700;"
                        )
                    elif action == "BIFURCATE":
                        styles.iat[r, c] = (
                            "background-color: #FFEDD5; color: #9A3412; font-weight: 700;"
                        )
                    else:
                        styles.iat[r, c] = (
                            "background-color: #DBEAFE; color: #1E3A8A; font-weight: 600;"
                        )
        return styles

    return df.style.apply(_highlight_matrix, axis=None)


# -----------------------------------------------------------------------------
# Main Application
# -----------------------------------------------------------------------------
def main() -> None:
    _init_session_state()

    # Header
    st.title("🧬 RNA Secondary Structure Prediction Using Dynamic Programming")
    st.caption(
        "SBES 252 — Project 2: Dynamic Programming in Biomedical Applications | "
        "Bottom-Up Nussinov & Weighted Nussinov Interval DP Engine — O(n³) Time, O(n²) Space"
    )

    with st.expander("Algorithm Specification & Recurrence Relation", expanded=False):
        st.latex(
            r"\text{dp}[i][j] = \max\Big("
            r"\text{dp}[i+1][j],\;"
            r"\text{dp}[i][j-1],\;"
            r"\text{dp}[i+1][j-1] + w(S_i, S_j),\;"
            r"\max_{i < k < j}\big(\text{dp}[i][k] + \text{dp}[k+1][j]\big)"
            r"\Big)"
        )
        st.markdown(
            "- **Base cases:** `dp[i][j] = 0` whenever `j - i <= min_loop_length` or `i >= j`.\n"
            "- **Fill order:** Increasing interval span `j - i` from `min_loop_length + 1` to `n - 1`.\n"
            "- **Guarantees:** Non-crossing (pseudoknot-free) optimal structure verified programmatically against `dp[0][n - 1]`."
        )

    # Sidebar Controls
    with st.sidebar:
        st.header("DP Solver Parameters")
        mode_options = list(ScoringMode)
        selected_mode: ScoringMode = st.selectbox(
            "Base-Pairing Scoring Mode",
            options=mode_options,
            index=2,  # Default to Weighted H-Bonds for rich biological scoring
            format_func=lambda m: SCORING_MODE_LABELS[m],
            help="Select canonical Watson-Crick, Wobble-enabled, or Hydrogen-Bond weighted scoring.",
        )

        min_loop_length: int = st.slider(
            "Minimum Hairpin Loop Length",
            min_value=0,
            max_value=6,
            value=3,
            step=1,
            help="Bases i and j can pair only if j - i > min_loop_length (steric minimum in RNA is typically 3).",
        )

        auto_convert_t_to_u: bool = st.toggle(
            "Auto-convert DNA 'T' → RNA 'U'",
            value=False,
            help="Automatically transcribe thymine ('T') in DNA inputs into RNA uracil ('U').",
        )

        st.divider()
        st.subheader("Scoring Reference")
        st.markdown(
            "| Mode | G-C | A-U | G-U |\n"
            "| :--- | :---: | :---: | :---: |\n"
            "| `watson_crick` | 1 | 1 | 0 |\n"
            "| `wobble` | 1 | 1 | 1 |\n"
            "| `weighted_hbonds` | 3 | 2 | 1 |"
        )
        st.info(
            "Complexity: **O(n³)** time and **O(n²)** space for an RNA sequence of length *n*."
        )

    # Four Main Tabs
    tab_solver, tab_dp_trace, tab_validator, tab_benchmark = st.tabs(
        [
            "1. Solver & Structure Visualizer",
            "2. DP Table & Backtracking Steps",
            "3. Test Cases & Edge-Case Validator",
            "4. Parameter Comparison & Complexity Benchmark",
        ]
    )

    # -------------------------------------------------------------------------
    # TAB 1: Solver & Structure Visualizer
    # -------------------------------------------------------------------------
    with tab_solver:
        col_preset, col_upload = st.columns([1.3, 1.0], gap="large")

        with col_preset:
            case_names = ["Custom Sequence"] + [tc.name for tc in ALL_TEST_CASES]
            st.selectbox(
                "Load Built-in Curated Test Case",
                options=case_names,
                key="selected_case_name",
                on_change=_on_test_case_change,
            )
            chosen_name = st.session_state["selected_case_name"]
            if chosen_name in TEST_CASE_BY_NAME:
                tc_info = TEST_CASE_BY_NAME[chosen_name]
                st.caption(f"ℹ️ {tc_info.description}")

        with col_upload:
            uploaded = st.file_uploader(
                "Upload FASTA or Plain-Text RNA File (.fasta, .fa, .txt)",
                type=["fasta", "fa", "txt"],
            )
            if uploaded is not None:
                try:
                    raw_text = uploaded.getvalue().decode("utf-8")
                    records = parse_fasta_or_text(raw_text)
                    record_labels = [
                        f"{idx + 1}. {hdr} ({len(seq)} nt)"
                        for idx, (hdr, seq) in enumerate(records)
                    ]
                    chosen_rec_idx = 0
                    if len(records) > 1:
                        chosen_label = st.selectbox(
                            "Select FASTA Record", options=record_labels
                        )
                        chosen_rec_idx = record_labels.index(chosen_label)
                    file_key = f"{uploaded.name}:{uploaded.size}:{chosen_rec_idx}"
                    if st.session_state["last_uploaded_key"] != file_key:
                        hdr, seq_text = records[chosen_rec_idx]
                        st.session_state["sequence_input"] = f">{hdr}\n{seq_text}"
                        st.session_state["last_uploaded_key"] = file_key
                        st.rerun()
                except Exception as exc:
                    st.error(f"Could not parse uploaded file: {exc}")

        raw_sequence = st.text_area(
            "RNA Sequence Input (Plain Text or FASTA — whitespace & headers stripped automatically)",
            key="sequence_input",
            height=95,
            placeholder="Enter RNA sequence over {A, U, C, G}, e.g., GGGAAAUCC",
        )

        # Solve current sequence live
        result: Optional[NussinovResult] = None
        solve_error: Optional[str] = None
        try:
            result = solve_nussinov(
                raw_sequence,
                scoring_mode=selected_mode,
                min_loop_length=min_loop_length,
                auto_convert_t_to_u=auto_convert_t_to_u,
                verify=True,
            )
        except ValueError as exc:
            solve_error = str(exc)

        if solve_error is not None:
            st.error(f"Validation Error: {solve_error}")
        elif result is not None:
            if result.notice:
                st.warning(f"ℹ️ {result.notice}")
            if result.header:
                st.caption(f"FASTA Header: **{result.header}**")

            # Key Metrics Row
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Optimal DP Score", f"{result.optimal_score}")
            m2.metric("Total Base Pairs", f"{len(result.base_pairs)}")
            bd = result.pair_breakdown
            m3.metric("GC / AU / GU Pairs", f"{bd['GC']} / {bd['AU']} / {bd['GU']}")
            m4.metric("Execution Time", f"{result.execution_time_ms:.2f} ms")
            m5.metric("Sequence Length (n)", f"{len(result.sequence)} nt")

            # Dot-Bracket Notation Display
            st.subheader("Predicted Secondary Structure (Dot-Bracket Notation)")
            aligned_text = _format_aligned_structure(
                result.sequence, result.dot_bracket, width=65
            )
            st.markdown(
                f'<div class="dot-bracket-box">{aligned_text}</div>',
                unsafe_allow_html=True,
            )

            with st.expander(
                f"View Reconstructed Base Pairs ({len(result.base_pairs)} pairs)",
                expanded=False,
            ):
                if result.base_pairs:
                    pair_rows = [
                        {
                            "Pair #": idx + 1,
                            "Left Index (i)": i,
                            "Left Base": result.sequence[i],
                            "Right Index (j)": j,
                            "Right Base": result.sequence[j],
                            "Span (j - i)": j - i,
                            "Pair Type": f"{result.sequence[i]}-{result.sequence[j]}",
                        }
                        for idx, (i, j) in enumerate(result.base_pairs)
                    ]
                    st.dataframe(
                        pd.DataFrame(pair_rows),
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    st.info("No base pairs formed for this sequence and parameter setting.")

            # Visualizers
            st.subheader("2D RNA Arc Diagram")
            fig_arc = plot_rna_arc_diagram(result)
            st.pyplot(fig_arc, width="stretch")

            st.subheader("Upper-Triangular DP Matrix Heatmap (Backtracking Path Highlighted)")
            show_annot = st.checkbox(
                "Show numeric DP values inside cells",
                value=len(result.sequence) <= 22,
                help="Recommended for sequences up to ~25 nucleotides for readability.",
            )
            fig_hm = plot_dp_heatmap(result, show_values=show_annot)
            st.pyplot(fig_hm, width="stretch")

    # -------------------------------------------------------------------------
    # TAB 2: DP Table & Backtracking Steps
    # -------------------------------------------------------------------------
    with tab_dp_trace:
        if solve_error is not None or result is None:
            st.warning(
                "Enter a valid RNA sequence in Tab 1 to inspect the numeric DP table "
                "and step-by-step backtracking trace."
            )
        else:
            n = len(result.sequence)
            st.subheader("Interactive Upper-Triangular DP Table")
            st.caption(
                "Color legend: Red = PAIR decision | Orange = BIFURCATE split | "
                "Blue = SKIP / visited backtracking cell."
            )

            start_idx, end_idx = 0, n - 1
            if n > 40:
                st.warning(
                    f"Sequence length is n = {n} (> 40). Rendering the full {n}×{n} "
                    "styled table at once can be hard to read — choose a window of up to "
                    "40 nucleotides below to inspect."
                )
                window_start = st.slider(
                    "Window Start Index",
                    min_value=0,
                    max_value=n - 40,
                    value=0,
                    step=1,
                )
                window_size = st.slider(
                    "Window Size (nt)",
                    min_value=10,
                    max_value=40,
                    value=25,
                    step=1,
                )
                start_idx = window_start
                end_idx = min(n - 1, window_start + window_size - 1)

            dp_df, cell_actions = _build_dp_slice_dataframe(result, start_idx, end_idx)
            st.dataframe(
                _style_dp_dataframe(dp_df, cell_actions),
                width="stretch",
                height=min(620, 42 + 35 * len(dp_df)),
            )

            st.subheader("Step-by-Step Backtracking Trace")
            trace_rows = [
                {
                    "Step": step.step,
                    "Interval (i, j)": f"({step.i}, {step.j})",
                    "Subsequence": (
                        step.subsequence
                        if len(step.subsequence) <= 24
                        else f"{step.subsequence[:10]}...{step.subsequence[-10:]}"
                    ),
                    "dp[i][j]": step.cell_value,
                    "Action": (
                        f"BIFURCATE at k={step.split_k}"
                        if step.action == "BIFURCATE"
                        else step.action
                    ),
                    "Pair Formed": (
                        f"({step.pair[0]}, {step.pair[1]}) {step.pair_bases} (+{step.pair_weight})"
                        if step.pair is not None
                        else "—"
                    ),
                    "Decision Explanation": step.details,
                }
                for step in result.trace
            ]
            st.dataframe(
                pd.DataFrame(trace_rows),
                width="stretch",
                hide_index=True,
            )

    # -------------------------------------------------------------------------
    # TAB 3: Test Cases & Edge-Case Validator
    # -------------------------------------------------------------------------
    with tab_validator:
        st.subheader("Automated Curated Suite & Edge-Case Validation")
        st.write(
            "Runs all built-in biological/pedagogical test cases and input validation "
            "edge cases (empty string, invalid characters, too-short sequence, "
            "unpairable homopolymer, and DNA 'T' handling) with full structural verification."
        )

        if st.button("Run All Built-in Test Cases & Edge Cases", type="primary"):
            st.session_state["suite_df"] = run_core_and_edge_suite(ALL_TEST_CASES)

        suite_df: Optional[pd.DataFrame] = st.session_state["suite_df"]
        if suite_df is not None:
            total = len(suite_df)
            passed = int((suite_df["status"] == "PASS").sum())
            failed = total - passed

            c1, c2, c3 = st.columns(3)
            c1.metric("Total Cases Executed", total)
            c2.metric("Passed", passed)
            c3.metric("Failed", failed)

            if failed == 0:
                st.success(f"All {passed}/{total} curated and edge-case tests PASSED.")
            else:
                st.error(f"{failed} test case(s) FAILED — inspect details below.")

            def _color_status(val: str) -> str:
                if val == "PASS":
                    return "background-color: #DCFCE7; color: #166534; font-weight: 700;"
                return "background-color: #FEE2E2; color: #991B1B; font-weight: 700;"

            styled_suite = suite_df.style.map(_color_status, subset=["status"])
            st.dataframe(styled_suite, width="stretch", hide_index=True)
        else:
            st.info(
                "Click **Run All Built-in Test Cases & Edge Cases** above to execute "
                "the complete validation suite."
            )

    # -------------------------------------------------------------------------
    # TAB 4: Parameter Comparison & Complexity Benchmark
    # -------------------------------------------------------------------------
    with tab_benchmark:
        st.subheader("Part A: Parameter Sensitivity Comparison (Current Sequence)")
        if solve_error is not None or result is None:
            st.warning(
                "Enter a valid RNA sequence in Tab 1 to run the side-by-side parameter comparison."
            )
        else:
            loop_choices = st.multiselect(
                "Select min_loop_length values to compare",
                options=[0, 1, 2, 3, 4, 5, 6],
                default=[0, 1, 2, 3, 4, 5],
            )
            if not loop_choices:
                st.info("Select at least one `min_loop_length` value.")
            else:
                comp_df = run_parameter_comparison(
                    result.sequence,
                    min_loop_lengths=sorted(loop_choices),
                    auto_convert_t_to_u=False,
                )
                chart_metric = st.radio(
                    "Chart Metric",
                    options=["optimal_score", "total_pairs"],
                    format_func=lambda m: (
                        "Optimal DP Score" if m == "optimal_score" else "Total Base Pairs"
                    ),
                    horizontal=True,
                )
                fig_comp = plot_parameter_comparison(comp_df, metric=chart_metric)
                st.pyplot(fig_comp, width="stretch")
                st.dataframe(comp_df, width="stretch", hide_index=True)

        st.divider()
        st.subheader("Part B: Live Empirical Runtime Benchmark vs. Theoretical O(n³)")
        b_col1, b_col2, b_col3 = st.columns(3)
        with b_col1:
            max_n = st.slider(
                "Maximum Sequence Length (n)",
                min_value=40,
                max_value=120,
                value=80,
                step=10,
            )
        with b_col2:
            step_n = st.selectbox("Length Step Size", options=[5, 10, 20], index=1)
        with b_col3:
            repeats = st.slider("Repeats per Length", min_value=1, max_value=5, value=3)

        if st.button("Run Live O(n³) Runtime Benchmark", type="primary"):
            lengths = tuple(range(10, max_n + 1, step_n))
            with st.spinner(
                f"Benchmarking Nussinov DP for n = 10..{max_n} ({len(lengths)} sizes × {repeats} repeats)..."
            ):
                bench_df, fit_stats = run_runtime_benchmark(
                    lengths=lengths,
                    scoring_mode=selected_mode,
                    min_loop_length=min_loop_length,
                    repeats=repeats,
                    seed=42,
                )
                st.session_state["bench_result"] = (bench_df, fit_stats)

        if st.session_state["bench_result"] is not None:
            bench_df, fit_stats = st.session_state["bench_result"]
            k1, k2, k3 = st.columns(3)
            k1.metric("O(n³) Fit Coefficient c", f"{fit_stats['c_coeff']:.2e} ms/nt³")
            k2.metric("Goodness of Fit (R²)", f"{fit_stats['r_squared']:.4f}")
            k3.metric(
                "Empirical Log-Log Slope",
                f"{fit_stats['empirical_exponent']:.2f} (Theory: 3.00)",
            )

            fig_scale = plot_runtime_scaling(bench_df, fit_stats=fit_stats)
            st.pyplot(fig_scale, width="stretch")
            st.dataframe(
                bench_df.style.format(
                    {
                        "mean_time_ms": "{:.3f}",
                        "min_time_ms": "{:.3f}",
                        "std_time_ms": "{:.3f}",
                        "mean_score": "{:.1f}",
                        "theoretical_n3_ms": "{:.3f}",
                    }
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info(
                "Click **Run Live O(n³) Runtime Benchmark** to measure execution times "
                "and compare them against the theoretical cubic scaling curve."
            )


if __name__ == "__main__":
    main()
