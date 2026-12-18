"""Comprehensive unit tests, edge-case tests, and brute-force optimality stress tests.

Run with:
    pytest -v
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

# Ensure project root is importable when invoking `pytest -v` directly
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.datasets import (
    ALL_TEST_CASES,
    CORE_TEST_CASES,
    get_test_case,
    parse_fasta_or_text,
)
from src.experiments import (
    run_core_and_edge_suite,
    run_parameter_comparison,
    run_runtime_benchmark,
)
from src.nussinov_dp import (
    ScoringMode,
    dot_bracket_from_pairs,
    is_valid_pair,
    pair_score,
    sanitize_rna_sequence,
    solve_nussinov,
    verify_structure,
)
from src.visualizations import (
    plot_dp_heatmap,
    plot_parameter_comparison,
    plot_rna_arc_diagram,
    plot_runtime_scaling,
)


# =============================================================================
# Independent Brute-Force Exhaustive Non-Crossing Oracle (For Stress Testing)
# =============================================================================
def brute_force_max_score(
    sequence: str,
    scoring_mode: ScoringMode,
    min_loop_length: int,
) -> int:
    """Exhaustively enumerate all valid non-crossing RNA structures on `sequence`.

    Uses ZERO DP tables or memoization so it serves as a completely independent
    mathematical ground-truth oracle for sequences of length n <= 12.
    """
    n = len(sequence)

    def _search(left: int, right: int) -> int:
        if right - left <= min_loop_length:
            return 0

        # Branch 1: base `left` is unpaired
        best = _search(left + 1, right)

        # Branch 2: pair `left` with any valid partner `p` respecting min_loop_length
        # Non-crossing constraint guarantees remaining pairs lie strictly inside
        # (left, p) or strictly after p in [p + 1, right].
        for p in range(left + min_loop_length + 1, right + 1):
            w = pair_score(sequence[left], sequence[p], scoring_mode)
            if w > 0:
                candidate = w + _search(left + 1, p - 1) + _search(p + 1, right)
                if candidate > best:
                    best = candidate

        return best

    return _search(0, n - 1)


# =============================================================================
# 1. Scoring Rules & Input Validation Tests
# =============================================================================
class TestScoringAndValidation:
    """Verify base-pairing scores and input sanitization/validation behavior."""

    def test_watson_crick_scores(self) -> None:
        assert pair_score("A", "U", ScoringMode.WATSON_CRICK) == 1
        assert pair_score("U", "A", ScoringMode.WATSON_CRICK) == 1
        assert pair_score("G", "C", ScoringMode.WATSON_CRICK) == 1
        assert pair_score("C", "G", ScoringMode.WATSON_CRICK) == 1
        assert pair_score("G", "U", ScoringMode.WATSON_CRICK) == 0
        assert pair_score("U", "G", ScoringMode.WATSON_CRICK) == 0
        assert pair_score("A", "G", ScoringMode.WATSON_CRICK) == 0
        assert not is_valid_pair("G", "U", "watson_crick")

    def test_wobble_scores(self) -> None:
        assert pair_score("A", "U", "wobble") == 1
        assert pair_score("G", "C", "wobble") == 1
        assert pair_score("G", "U", "wobble") == 1
        assert pair_score("U", "G", "wobble") == 1
        assert pair_score("A", "C", "wobble") == 0

    def test_weighted_hbonds_scores(self) -> None:
        assert pair_score("G", "C", "weighted_hbonds") == 3
        assert pair_score("C", "G", "weighted_hbonds") == 3
        assert pair_score("A", "U", "weighted_hbonds") == 2
        assert pair_score("U", "A", "weighted_hbonds") == 2
        assert pair_score("G", "U", "weighted_hbonds") == 1
        assert pair_score("U", "G", "weighted_hbonds") == 1
        assert pair_score("C", "U", "weighted_hbonds") == 0

    def test_invalid_scoring_mode_raises(self) -> None:
        with pytest.raises(ValueError, match="Invalid scoring_mode"):
            solve_nussinov("GGGAAAUCC", scoring_mode="invalid_mode")

    def test_invalid_min_loop_length_raises(self) -> None:
        with pytest.raises(ValueError, match="min_loop_length"):
            solve_nussinov("GGGAAAUCC", min_loop_length=-1)
        with pytest.raises(ValueError, match="min_loop_length"):
            solve_nussinov("GGGAAAUCC", min_loop_length=True)  # type: ignore[arg-type]

    def test_sanitize_case_whitespace_and_fasta(self) -> None:
        raw = ">sample_rna_header\n  ggg aaa \n ucc\t\n"
        sanitized = sanitize_rna_sequence(raw)
        assert sanitized.sequence == "GGGAAAUCC"
        assert sanitized.header == "sample_rna_header"
        assert not sanitized.converted_t_to_u
        assert sanitized.notice is None

    def test_empty_input_raises(self) -> None:
        for bad in ("", "   \n\t  ", ">header_only\n"):
            with pytest.raises(ValueError, match="empty"):
                solve_nussinov(bad)

    def test_invalid_characters_raise(self) -> None:
        with pytest.raises(ValueError, match="Invalid character"):
            solve_nussinov("AUGX12")

    def test_dna_t_handling_toggle(self) -> None:
        with pytest.raises(ValueError, match="Auto-convert T -> U"):
            solve_nussinov("ATGCGTAC", auto_convert_t_to_u=False)

        res = solve_nussinov("ATGCGTAC", auto_convert_t_to_u=True)
        assert res.sequence == "AUGCGUAC"
        assert res.converted_t_to_u is True
        assert res.notice is not None and "2 DNA thymine" in res.notice


# =============================================================================
# 2. Exact Known-Answer & Edge-Case DP Tests
# =============================================================================
class TestExactNussinovBehavior:
    """Verify exact DP scores, structures, bifurcation traces, and edge cases."""

    def test_teaching_example_all_three_scoring_modes(self) -> None:
        seq = "GGGAAAUCC"

        res_wc = solve_nussinov(seq, scoring_mode="watson_crick", min_loop_length=3)
        assert res_wc.optimal_score == 2
        assert res_wc.dot_bracket == "((.....))"
        assert res_wc.base_pairs == [(0, 8), (1, 7)]
        assert res_wc.pair_breakdown == {"GC": 2, "AU": 0, "GU": 0}

        res_wobble = solve_nussinov(seq, scoring_mode="wobble", min_loop_length=3)
        assert res_wobble.optimal_score == 3
        assert res_wobble.dot_bracket == "(((...)))"
        assert res_wobble.base_pairs == [(0, 8), (1, 7), (2, 6)]
        assert res_wobble.pair_breakdown == {"GC": 2, "AU": 0, "GU": 1}

        res_hb = solve_nussinov(seq, scoring_mode="weighted_hbonds", min_loop_length=3)
        assert res_hb.optimal_score == 7  # 3 + 3 + 1
        assert res_hb.dot_bracket == "(((...)))"
        assert res_hb.base_pairs == [(0, 8), (1, 7), (2, 6)]

    def test_classic_hairpin_stem_loop(self) -> None:
        tc = get_test_case("classic_hairpin_24nt")
        res = solve_nussinov(tc.sequence, scoring_mode="watson_crick", min_loop_length=3)
        assert res.optimal_score == 9
        assert res.dot_bracket == "(((((((((......)))))))))"
        assert res.pair_breakdown == {"GC": 6, "AU": 3, "GU": 0}

    def test_strict_bifurcation_triggers_k_split(self) -> None:
        tc = get_test_case("bifurcation_multiloop_28nt")
        res = solve_nussinov(tc.sequence, scoring_mode="watson_crick", min_loop_length=3)
        assert res.optimal_score == 8
        assert len(res.base_pairs) == 8
        assert res.dot_bracket == "((((.....))))..((((.....))))"
        # Confirm that a BIFURCATE step was recorded in the backtracking trace
        bif_steps = [s for s in res.trace if s.action == "BIFURCATE"]
        assert len(bif_steps) >= 1
        assert all(s.split_k is not None for s in bif_steps)

    def test_biological_longer_sequences(self) -> None:
        for tc_id in ("pre_mirna_hairpin_60nt", "yeast_trna_phe_76nt"):
            tc = get_test_case(tc_id)
            res = solve_nussinov(
                tc.sequence,
                scoring_mode=tc.default_scoring_mode,
                min_loop_length=tc.default_min_loop_length,
                verify=True,
            )
            assert res.optimal_score > 0
            assert len(res.base_pairs) > 0
            assert res.dp_table.shape == (len(tc.sequence), len(tc.sequence))
            assert res.dp_table[0, len(tc.sequence) - 1] == res.optimal_score

    def test_edge_too_short_and_unpairable(self) -> None:
        res_short = solve_nussinov("AUG", min_loop_length=3)
        assert res_short.optimal_score == 0
        assert res_short.base_pairs == []
        assert res_short.dot_bracket == "..."

        res_poly_a = solve_nussinov("AAAAAAAA", min_loop_length=3)
        assert res_poly_a.optimal_score == 0
        assert res_poly_a.base_pairs == []
        assert res_poly_a.dot_bracket == "........"

        res_single = solve_nussinov("G", min_loop_length=0)
        assert res_single.optimal_score == 0
        assert res_single.dot_bracket == "."

    def test_min_loop_length_zero_adjacent_pairing(self) -> None:
        # With min_loop_length=0, adjacent complementary bases (j - i == 1 > 0) can pair
        res = solve_nussinov("AUAU", scoring_mode="watson_crick", min_loop_length=0)
        assert res.optimal_score == 2
        assert len(res.base_pairs) == 2

        # With min_loop_length=1, adjacent bases cannot pair; only (0, 3) can pair
        res1 = solve_nussinov("AUAU", scoring_mode="watson_crick", min_loop_length=1)
        assert res1.optimal_score == 1
        assert res1.base_pairs == [(0, 3)]
        assert res1.dot_bracket == "(..)"

    def test_verify_structure_catches_pseudoknot(self) -> None:
        # Manually craft crossing pairs (0, 5) and (2, 7) on sequence "GAGAGCCC"
        with pytest.raises(AssertionError, match="Crossing base pairs"):
            verify_structure(
                sequence="GAGAGCCC",
                base_pairs=[(0, 5), (2, 7)],
                dot_bracket=dot_bracket_from_pairs(8, [(0, 5), (2, 7)]),
                expected_score=2,
                scoring_mode="watson_crick",
                min_loop_length=0,
            )


# =============================================================================
# 3. Brute-Force Optimality Stress Test (Random RNA Sequences, n <= 12)
# =============================================================================
@pytest.mark.parametrize(
    "scoring_mode",
    [ScoringMode.WATSON_CRICK, ScoringMode.WOBBLE, ScoringMode.WEIGHTED_HBONDS],
)
@pytest.mark.parametrize("min_loop_length", [0, 1, 2, 3])
def test_brute_force_stress_random_sequences(
    scoring_mode: ScoringMode,
    min_loop_length: int,
) -> None:
    """Verify 100% optimality of Bottom-Up DP against exhaustive brute-force search.

    Tests random RNA sequences of lengths n in [1..12] across every scoring mode
    and min_loop_length in {0, 1, 2, 3}. Each trial asserts:
        1. dp_result.optimal_score == brute_force_max_score(...)
        2. Reconstructed base pairs pass full non-crossing, loop, and score verification.
    """
    rng = random.Random(2025 + min_loop_length * 100 + len(scoring_mode.value))
    bases = ("A", "U", "C", "G")

    for n in range(1, 13):
        # Run 3 random sequences per length (36 sequences per parameter combo = 432 total)
        for _ in range(3):
            seq = "".join(rng.choice(bases) for _ in range(n))
            dp_res = solve_nussinov(
                seq,
                scoring_mode=scoring_mode,
                min_loop_length=min_loop_length,
                verify=True,
            )
            bf_score = brute_force_max_score(seq, scoring_mode, min_loop_length)
            assert dp_res.optimal_score == bf_score, (
                f"Optimality mismatch on seq={seq}, mode={scoring_mode.value}, "
                f"min_loop={min_loop_length}: DP={dp_res.optimal_score} vs BF={bf_score}"
            )


# =============================================================================
# 4. Datasets, Visualizations, and Experiments Smoke Tests
# =============================================================================
class TestIntegrationModules:
    """Ensure datasets, FASTA parser, plotting, and experiment runners work cleanly."""

    def test_fasta_and_plain_text_parser(self) -> None:
        fasta = ">seq1 first RNA\nGGGA\nAAUCC\n>seq2 second RNA\nAUGC\n"
        records = parse_fasta_or_text(fasta)
        assert records == [("seq1 first RNA", "GGGAAAUCC"), ("seq2 second RNA", "AUGC")]

        plain = "gggaaa\nucc"
        plain_records = parse_fasta_or_text(plain)
        assert plain_records == [("Plain Text Sequence", "gggaaaucc")]

        with pytest.raises(ValueError):
            parse_fasta_or_text("   ")

    def test_curated_suite_all_pass(self) -> None:
        df = run_core_and_edge_suite(ALL_TEST_CASES)
        assert len(df) == len(ALL_TEST_CASES)
        assert (df["status"] == "PASS").all(), df[df["status"] != "PASS"].to_string()

    def test_parameter_comparison_and_benchmark(self) -> None:
        comp_df = run_parameter_comparison("GGGAAAUCC", min_loop_lengths=(0, 2, 3))
        assert len(comp_df) == 9  # 3 modes x 3 loop lengths

        bench_df, fit_stats = run_runtime_benchmark(
            lengths=(10, 20, 30), repeats=2, seed=7
        )
        assert len(bench_df) == 3
        assert "theoretical_n3_ms" in bench_df.columns
        assert fit_stats["c_coeff"] >= 0.0

    def test_visualizations_render_cleanly(self) -> None:
        # Normal sequence with pairs
        res = solve_nussinov(
            CORE_TEST_CASES[0].sequence, scoring_mode="wobble", min_loop_length=3
        )
        fig_hm = plot_dp_heatmap(res)
        fig_arc = plot_rna_arc_diagram(res)
        assert fig_hm is not None and fig_arc is not None

        # Zero-pair edge case
        res_zero = solve_nussinov("AAAAAAAA", min_loop_length=3)
        fig_arc_zero = plot_rna_arc_diagram(res_zero)
        assert fig_arc_zero is not None

        # Scaling and parameter comparison charts
        comp_df = run_parameter_comparison("GGGAAAUCC", min_loop_lengths=(1, 3))
        fig_comp = plot_parameter_comparison(comp_df)
        bench_df, fit_stats = run_runtime_benchmark(lengths=(10, 20, 30), repeats=1)
        fig_scale = plot_runtime_scaling(bench_df, fit_stats=fit_stats)
        assert fig_comp is not None and fig_scale is not None
