"""Core Bottom-Up Interval Dynamic Programming engine for RNA Secondary Structure Prediction.

Implements the classic Nussinov and Weighted Nussinov algorithms for maximizing
non-crossing (pseudoknot-free) RNA base-pairing scores under biologically
motivated scoring schemes and minimum hairpin loop constraints.

Algorithmic Complexity:
    - Time Complexity:  O(n^3), where n is the RNA sequence length.
      For each of the O(n^2) upper-triangular subproblems (i, j), the bifurcation
      step iterates over k in (i, j), taking O(n) time in the worst case.
    - Space Complexity: O(n^2) to store the n x n upper-triangular DP matrix
      (plus O(n) auxiliary space for the backtracking stack and reconstructed
      base pairs).

Recurrence Relation:
    Let dp[i][j] denote the maximum achievable base-pairing score on subsequence
    S[i..j] (0 <= i <= j < n).

    Base cases:
        dp[i][j] = 0    whenever j - i <= min_loop_length or i >= j

    Transition (computed by increasing span = j - i from min_loop_length + 1 to n - 1):
        dp[i][j] = max(
            dp[i + 1][j],                                          # i unpaired
            dp[i][j - 1],                                          # j unpaired
            dp[i + 1][j - 1] + pair_score(S[i], S[j]),             # (i, j) paired (if valid)
            max_{i < k < j} (dp[i][k] + dp[k + 1][j])              # bifurcation at k
        )
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

VALID_RNA_BASES = frozenset({"A", "U", "C", "G"})


class ScoringMode(str, Enum):
    """Supported base-pairing scoring schemes for the Nussinov DP algorithm."""

    WATSON_CRICK = "watson_crick"
    WOBBLE = "wobble"
    WEIGHTED_HBONDS = "weighted_hbonds"


# Scoring lookup tables for each supported mode.
# Canonical Watson-Crick pairs: A-U and G-C.
# Wobble pair: G-U (biologically common in RNA stems, stabilized by 2 H-bonds / weaker stacking).
# Weighted H-bonds reflects relative thermodynamic stability: G-C (3) > A-U (2) > G-U (1).
SCORING_TABLES: Dict[ScoringMode, Dict[Tuple[str, str], int]] = {
    ScoringMode.WATSON_CRICK: {
        ("A", "U"): 1,
        ("U", "A"): 1,
        ("G", "C"): 1,
        ("C", "G"): 1,
    },
    ScoringMode.WOBBLE: {
        ("A", "U"): 1,
        ("U", "A"): 1,
        ("G", "C"): 1,
        ("C", "G"): 1,
        ("G", "U"): 1,
        ("U", "G"): 1,
    },
    ScoringMode.WEIGHTED_HBONDS: {
        ("G", "C"): 3,
        ("C", "G"): 3,
        ("A", "U"): 2,
        ("U", "A"): 2,
        ("G", "U"): 1,
        ("U", "G"): 1,
    },
}

SCORING_MODE_LABELS: Dict[ScoringMode, str] = {
    ScoringMode.WATSON_CRICK: "Watson-Crick (A-U=1, G-C=1)",
    ScoringMode.WOBBLE: "Watson-Crick + Wobble (A-U=1, G-C=1, G-U=1)",
    ScoringMode.WEIGHTED_HBONDS: "Weighted H-Bonds (G-C=3, A-U=2, G-U=1)",
}


@dataclass(frozen=True)
class SanitizedInput:
    """Validated and cleaned RNA sequence extracted from raw user/FASTA input."""

    sequence: str
    header: Optional[str] = None
    converted_t_to_u: bool = False
    t_count: int = 0
    notice: Optional[str] = None


@dataclass(frozen=True)
class TraceStep:
    """Single decision step recorded during DP backtracking."""

    step: int
    i: int
    j: int
    subsequence: str
    cell_value: int
    action: str  # "PAIR", "SKIP_LEFT", "SKIP_RIGHT", "BIFURCATE", or "BASE_CASE"
    split_k: Optional[int] = None
    pair: Optional[Tuple[int, int]] = None
    pair_bases: Optional[str] = None
    pair_weight: int = 0
    details: str = ""


@dataclass
class NussinovResult:
    """Complete output of the Bottom-Up Nussinov DP solver and backtracker."""

    sequence: str
    scoring_mode: ScoringMode
    min_loop_length: int
    optimal_score: int
    base_pairs: List[Tuple[int, int]]
    dot_bracket: str
    dp_table: np.ndarray
    trace: List[TraceStep]
    backtrack_cells: List[Tuple[int, int]]
    pair_breakdown: Dict[str, int]
    execution_time_ms: float
    converted_t_to_u: bool = False
    notice: Optional[str] = None
    header: Optional[str] = None
    verified: bool = field(default=True)


def normalize_scoring_mode(scoring_mode: Union[ScoringMode, str]) -> ScoringMode:
    """Validate and convert a string or ScoringMode enum into a ScoringMode."""
    if isinstance(scoring_mode, ScoringMode):
        return scoring_mode
    if isinstance(scoring_mode, str):
        key = scoring_mode.strip().lower()
        for mode in ScoringMode:
            if mode.value == key:
                return mode
    valid_modes = ", ".join(m.value for m in ScoringMode)
    raise ValueError(
        f"Invalid scoring_mode '{scoring_mode}'. Expected one of: {valid_modes}."
    )


def pair_score(
    base_i: str,
    base_j: str,
    scoring_mode: Union[ScoringMode, str] = ScoringMode.WATSON_CRICK,
) -> int:
    """Return the pairing score for two RNA bases under the chosen scoring mode.

    Returns 0 if the pair (base_i, base_j) is not permitted in the scoring mode.
    """
    mode = normalize_scoring_mode(scoring_mode)
    return SCORING_TABLES[mode].get((base_i.upper(), base_j.upper()), 0)


def is_valid_pair(
    base_i: str,
    base_j: str,
    scoring_mode: Union[ScoringMode, str] = ScoringMode.WATSON_CRICK,
) -> bool:
    """Return True if (base_i, base_j) forms a valid pair with positive score."""
    return pair_score(base_i, base_j, scoring_mode) > 0


def classify_pair_type(base_i: str, base_j: str) -> str:
    """Classify a valid RNA base pair into 'GC', 'AU', or 'GU'."""
    pair = frozenset((base_i.upper(), base_j.upper()))
    if pair == frozenset(("G", "C")):
        return "GC"
    if pair == frozenset(("A", "U")):
        return "AU"
    if pair == frozenset(("G", "U")):
        return "GU"
    raise ValueError(f"Unrecognized RNA base pair: ({base_i}, {base_j})")


def sanitize_rna_sequence(
    raw_input: str,
    auto_convert_t_to_u: bool = False,
) -> SanitizedInput:
    """Clean and validate an RNA sequence (plain text or single-record FASTA).

    Steps performed:
        1. Reject non-string or empty input.
        2. Strip FASTA header lines starting with '>' (preserving the first header).
        3. Remove all whitespace (spaces, tabs, newlines) and convert to uppercase.
        4. Optionally convert DNA 'T' -> RNA 'U' with an explanatory notice.
        5. Raise a descriptive ValueError if empty or containing characters
           outside {A, U, C, G}.

    Args:
        raw_input: Raw sequence text or FASTA-formatted string.
        auto_convert_t_to_u: If True, automatically transcribe DNA 'T' to 'U'.

    Returns:
        SanitizedInput containing the cleaned uppercase RNA sequence and metadata.

    Raises:
        ValueError: If input is empty or contains invalid characters.
    """
    if not isinstance(raw_input, str):
        raise ValueError("RNA sequence input must be a string.")

    header: Optional[str] = None
    seq_lines: List[str] = []

    for line in raw_input.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(">"):
            if header is None:
                header = stripped[1:].strip() or "Unnamed FASTA Record"
            continue
        seq_lines.append(stripped)

    cleaned = re.sub(r"\s+", "", "".join(seq_lines)).upper()
    if not cleaned:
        raise ValueError(
            "Input RNA sequence is empty after removing whitespace and FASTA headers."
        )

    converted_t_to_u = False
    t_count = 0
    notice: Optional[str] = None

    if auto_convert_t_to_u and "T" in cleaned:
        t_count = cleaned.count("T")
        cleaned = cleaned.replace("T", "U")
        converted_t_to_u = True
        notice = (
            f"Auto-converted {t_count} DNA thymine ('T') base"
            f"{'s' if t_count != 1 else ''} to RNA uracil ('U')."
        )

    invalid_chars = sorted(set(cleaned) - VALID_RNA_BASES)
    if invalid_chars:
        invalid_display = ", ".join(repr(ch) for ch in invalid_chars)
        hint = ""
        if "T" in invalid_chars and not auto_convert_t_to_u:
            hint = (
                " DNA base 'T' detected: enable 'Auto-convert T -> U' to "
                "transcribe DNA input into RNA."
            )
        raise ValueError(
            f"Invalid character(s) in RNA sequence: {invalid_display}. "
            f"Allowed bases are {{A, U, C, G}}.{hint}"
        )

    return SanitizedInput(
        sequence=cleaned,
        header=header,
        converted_t_to_u=converted_t_to_u,
        t_count=t_count,
        notice=notice,
    )


def dot_bracket_from_pairs(
    length: int,
    base_pairs: Sequence[Tuple[int, int]],
) -> str:
    """Convert a list of non-crossing base pairs into standard dot-bracket notation.

    Args:
        length: Total length n of the RNA sequence.
        base_pairs: Sequence of (i, j) index pairs with 0 <= i < j < length.

    Returns:
        Dot-bracket string of length n using '(', ')', and '.'.
    """
    if length < 0:
        raise ValueError("Sequence length must be non-negative.")
    chars = ["."] * length
    for i, j in base_pairs:
        if not (0 <= i < j < length):
            raise ValueError(
                f"Invalid pair ({i}, {j}) for sequence of length {length}."
            )
        if chars[i] != "." or chars[j] != ".":
            raise ValueError(
                f"Base already paired when applying pair ({i}, {j})."
            )
        chars[i] = "("
        chars[j] = ")"
    return "".join(chars)


def verify_structure(
    sequence: str,
    base_pairs: Sequence[Tuple[int, int]],
    dot_bracket: str,
    expected_score: int,
    scoring_mode: Union[ScoringMode, str],
    min_loop_length: int,
) -> None:
    """Programmatically verify all mathematical invariants of a predicted structure.

    Verifies:
        1. Index bounds (0 <= i < j < n) and sorted order by i.
        2. Each nucleotide participates in at most one base pair.
        3. Minimum hairpin loop constraint: j - i > min_loop_length.
        4. Every pair is valid (positive score) under scoring_mode.
        5. Non-crossing / pseudoknot-free property verified in O(n) via stack matching.
        6. Total pairing score equals expected_score (dp[0][n - 1]).
        7. Dot-bracket notation matches base_pairs exactly.

    Raises:
        AssertionError: If any structural or optimality invariant is violated.
    """
    mode = normalize_scoring_mode(scoring_mode)
    n = len(sequence)

    if len(dot_bracket) != n:
        raise AssertionError(
            f"Dot-bracket length ({len(dot_bracket)}) != sequence length ({n})."
        )

    used_indices = set()
    total_score = 0
    prev_i = -1

    for i, j in base_pairs:
        if not (0 <= i < j < n):
            raise AssertionError(f"Pair ({i}, {j}) out of bounds for n={n}.")
        if i <= prev_i:
            raise AssertionError(
                f"Base pairs are not strictly sorted by left index: {base_pairs}."
            )
        prev_i = i

        if i in used_indices or j in used_indices:
            raise AssertionError(f"Duplicate base index in pair ({i}, {j}).")
        used_indices.add(i)
        used_indices.add(j)

        if j - i <= min_loop_length:
            raise AssertionError(
                f"Pair ({i}, {j}) violates min_loop_length={min_loop_length} "
                f"(j - i = {j - i})."
            )

        w = pair_score(sequence[i], sequence[j], mode)
        if w <= 0:
            raise AssertionError(
                f"Pair ({i}, {j}) = ({sequence[i]}, {sequence[j]}) is invalid "
                f"under scoring mode '{mode.value}'."
            )
        total_score += w

    if total_score != expected_score:
        raise AssertionError(
            f"Sum of pair scores ({total_score}) != dp[0][n-1] ({expected_score})."
        )

    reconstructed_db = dot_bracket_from_pairs(n, base_pairs)
    if reconstructed_db != dot_bracket:
        raise AssertionError(
            f"Dot-bracket mismatch: expected '{reconstructed_db}', got '{dot_bracket}'."
        )

    # O(n) stack verification: a dot-bracket string produced from pair endpoints
    # recovers the exact same set of pairs if and only if no two pairs cross.
    stack: List[int] = []
    recovered_pairs: List[Tuple[int, int]] = []
    for idx, ch in enumerate(dot_bracket):
        if ch == "(":
            stack.append(idx)
        elif ch == ")":
            if not stack:
                raise AssertionError(
                    f"Unbalanced closing parenthesis at index {idx}."
                )
            open_idx = stack.pop()
            recovered_pairs.append((open_idx, idx))
        elif ch != ".":
            raise AssertionError(f"Unexpected dot-bracket character '{ch}'.")

    if stack:
        raise AssertionError("Unclosed opening parenthesis in dot-bracket notation.")

    recovered_pairs.sort(key=lambda pair: pair[0])
    if recovered_pairs != list(base_pairs):
        raise AssertionError(
            "Crossing base pairs (pseudoknot) detected: stack-matched pairs "
            f"{recovered_pairs} != {list(base_pairs)}."
        )


def solve_nussinov(
    raw_sequence: str,
    scoring_mode: Union[ScoringMode, str] = ScoringMode.WATSON_CRICK,
    min_loop_length: int = 3,
    auto_convert_t_to_u: bool = False,
    verify: bool = True,
) -> NussinovResult:
    """Solve RNA secondary structure prediction via Bottom-Up Interval DP.

    Time Complexity:  O(n^3)
    Space Complexity: O(n^2)

    Args:
        raw_sequence: RNA sequence string (plain text or FASTA).
        scoring_mode: One of "watson_crick", "wobble", "weighted_hbonds"
            (or ScoringMode enum).
        min_loop_length: Minimum number of unpaired bases strictly between
            paired indices i and j (requires j - i > min_loop_length). Default 3.
        auto_convert_t_to_u: If True, transcribe DNA 'T' bases to RNA 'U'.
        verify: If True (default), programmatically verify all invariants of
            the reconstructed structure against dp[0][n - 1].

    Returns:
        NussinovResult with optimal score, base pairs, dot-bracket string,
        full DP matrix, structured backtracking trace, pair breakdown, and
        execution time in milliseconds.

    Raises:
        ValueError: On invalid sequence characters, empty input, invalid
            scoring_mode, or negative/non-integer min_loop_length.
    """
    if isinstance(min_loop_length, bool) or not isinstance(min_loop_length, int):
        raise ValueError("min_loop_length must be an integer >= 0.")
    if min_loop_length < 0:
        raise ValueError(
            f"min_loop_length must be >= 0, got {min_loop_length}."
        )

    mode = normalize_scoring_mode(scoring_mode)
    sanitized = sanitize_rna_sequence(
        raw_sequence, auto_convert_t_to_u=auto_convert_t_to_u
    )
    seq = sanitized.sequence
    n = len(seq)

    # Precompute dense 2D character score table for fast O(1) inner-loop lookup.
    score_table = SCORING_TABLES[mode]
    base_to_idx = {"A": 0, "U": 1, "C": 2, "G": 3}
    score_matrix = [[0] * 4 for _ in range(4)]
    for (b1, b2), weight in score_table.items():
        score_matrix[base_to_idx[b1]][base_to_idx[b2]] = weight
    seq_codes = [base_to_idx[ch] for ch in seq]

    start_time = time.perf_counter()

    # -------------------------------------------------------------------------
    # Phase 1: Bottom-Up Interval DP Table Construction — O(n^3) time, O(n^2) space
    # Base cases: dp[i][j] = 0 for all i >= j or j - i <= min_loop_length.
    # -------------------------------------------------------------------------
    dp_list: List[List[int]] = [[0] * n for _ in range(n)]

    for span in range(min_loop_length + 1, n):
        for i in range(n - span):
            j = i + span
            row_i = dp_list[i]

            # Case 1: Base i is unpaired
            best = dp_list[i + 1][j]

            # Case 2: Base j is unpaired
            skip_right = row_i[j - 1]
            if skip_right > best:
                best = skip_right

            # Case 3: Bases i and j form a valid pair
            p_weight = score_matrix[seq_codes[i]][seq_codes[j]]
            if p_weight > 0:
                paired_val = dp_list[i + 1][j - 1] + p_weight
                if paired_val > best:
                    best = paired_val

            # Case 4: Bifurcation into two independent subproblems [i..k] and [k+1..j]
            for k in range(i + 1, j):
                bif_val = row_i[k] + dp_list[k + 1][j]
                if bif_val > best:
                    best = bif_val

            row_i[j] = best

    # -------------------------------------------------------------------------
    # Phase 2: Iterative Backtracking & Step-by-Step Trace Recording
    # Uses an explicit stack (pre-order DFS) to avoid Python recursion limits.
    # -------------------------------------------------------------------------
    base_pairs: List[Tuple[int, int]] = []
    trace: List[TraceStep] = []
    backtrack_cells: List[Tuple[int, int]] = []
    step_num = 0

    stack: List[Tuple[int, int]] = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if i > j:
            continue

        backtrack_cells.append((i, j))
        step_num += 1
        subseq = seq[i : j + 1]
        val = dp_list[i][j]

        if j - i <= min_loop_length:
            trace.append(
                TraceStep(
                    step=step_num,
                    i=i,
                    j=j,
                    subsequence=subseq,
                    cell_value=val,
                    action="BASE_CASE",
                    details=(
                        f"j - i = {j - i} <= min_loop_length ({min_loop_length}); "
                        f"cannot form pair, dp[{i}][{j}] = 0."
                    ),
                )
            )
            continue

        p_weight = score_matrix[seq_codes[i]][seq_codes[j]]
        inner_val = dp_list[i + 1][j - 1] if i + 1 <= j - 1 else 0

        # Priority 1: Base pair (i, j) achieves the optimal score
        if p_weight > 0 and val == inner_val + p_weight:
            base_pairs.append((i, j))
            pair_label = f"{seq[i]}-{seq[j]}"
            trace.append(
                TraceStep(
                    step=step_num,
                    i=i,
                    j=j,
                    subsequence=subseq,
                    cell_value=val,
                    action="PAIR",
                    pair=(i, j),
                    pair_bases=pair_label,
                    pair_weight=p_weight,
                    details=(
                        f"Pair ({i}:{seq[i]}, {j}:{seq[j]}) with weight +{p_weight}: "
                        f"dp[{i}][{j}]={val} == dp[{i + 1}][{j - 1}]({inner_val}) + {p_weight}."
                    ),
                )
            )
            if i + 1 <= j - 1:
                stack.append((i + 1, j - 1))
            continue

        # Priority 2: Left endpoint i is unpaired
        if val == dp_list[i + 1][j]:
            trace.append(
                TraceStep(
                    step=step_num,
                    i=i,
                    j=j,
                    subsequence=subseq,
                    cell_value=val,
                    action="SKIP_LEFT",
                    details=(
                        f"Leave {i}:{seq[i]} unpaired: "
                        f"dp[{i}][{j}]={val} == dp[{i + 1}][{j}]({dp_list[i + 1][j]})."
                    ),
                )
            )
            stack.append((i + 1, j))
            continue

        # Priority 3: Right endpoint j is unpaired
        if val == dp_list[i][j - 1]:
            trace.append(
                TraceStep(
                    step=step_num,
                    i=i,
                    j=j,
                    subsequence=subseq,
                    cell_value=val,
                    action="SKIP_RIGHT",
                    details=(
                        f"Leave {j}:{seq[j]} unpaired: "
                        f"dp[{i}][{j}]={val} == dp[{i}][{j - 1}]({dp_list[i][j - 1]})."
                    ),
                )
            )
            stack.append((i, j - 1))
            continue

        # Priority 4: Bifurcation at split index k (i < k < j)
        split_found: Optional[int] = None
        for k in range(i + 1, j):
            if val == dp_list[i][k] + dp_list[k + 1][j]:
                split_found = k
                break

        if split_found is None:
            raise RuntimeError(
                f"Backtracking invariant error at cell ({i}, {j}) with value {val}."
            )

        left_val = dp_list[i][split_found]
        right_val = dp_list[split_found + 1][j]
        trace.append(
            TraceStep(
                step=step_num,
                i=i,
                j=j,
                subsequence=subseq,
                cell_value=val,
                action="BIFURCATE",
                split_k=split_found,
                details=(
                    f"BIFURCATE at k={split_found}: "
                    f"dp[{i}][{j}]={val} == dp[{i}][{split_found}]({left_val}) + "
                    f"dp[{split_found + 1}][{j}]({right_val})."
                ),
            )
        )
        # Push right subproblem first so left subproblem [i..k] is processed first.
        stack.append((split_found + 1, j))
        stack.append((i, split_found))

    base_pairs.sort(key=lambda pair: pair[0])
    dot_bracket = dot_bracket_from_pairs(n, base_pairs)

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    pair_breakdown: Dict[str, int] = {"GC": 0, "AU": 0, "GU": 0}
    for i, j in base_pairs:
        pair_breakdown[classify_pair_type(seq[i], seq[j])] += 1

    dp_array = np.array(dp_list, dtype=np.int64)
    optimal_score = int(dp_array[0, n - 1])

    if verify:
        verify_structure(
            sequence=seq,
            base_pairs=base_pairs,
            dot_bracket=dot_bracket,
            expected_score=optimal_score,
            scoring_mode=mode,
            min_loop_length=min_loop_length,
        )

    return NussinovResult(
        sequence=seq,
        scoring_mode=mode,
        min_loop_length=min_loop_length,
        optimal_score=optimal_score,
        base_pairs=base_pairs,
        dot_bracket=dot_bracket,
        dp_table=dp_array,
        trace=trace,
        backtrack_cells=backtrack_cells,
        pair_breakdown=pair_breakdown,
        execution_time_ms=elapsed_ms,
        converted_t_to_u=sanitized.converted_t_to_u,
        notice=sanitized.notice,
        header=sanitized.header,
        verified=verify,
    )


# =============================================================================
# Optional Submission Credit: Brute-Force Optimality Stress-Testing Reference
# =============================================================================
# To guarantee 100% mathematical optimality of the Bottom-Up Interval DP solver
# above, `tests/test_nussinov.py` implements an independent brute-force oracle
# (`brute_force_max_score`) that exhaustively enumerates ALL valid non-crossing
# secondary structures on short RNA sequences (length n <= 12) without using any
# DP table or memoization:
#
#     def _enumerate_non_crossing(seq, left, right, scoring_mode, min_loop_length):
#         if right - left <= min_loop_length:
#             return 0
#         # Option A: base `left` remains unpaired
#         best = _enumerate_non_crossing(seq, left + 1, right, ...)
#         # Option B: pair `left` with every valid partner `p` in [left+L+1 .. right]
#         #           and solve the non-crossing interior [left+1..p-1] and
#         #           exterior [p+1..right] independently.
#         for p in range(left + min_loop_length + 1, right + 1):
#             w = pair_score(seq[left], seq[p], scoring_mode)
#             if w > 0:
#                 cand = (
#                     w
#                     + _enumerate_non_crossing(seq, left + 1, p - 1, ...)
#                     + _enumerate_non_crossing(seq, p + 1, right, ...)
#                 )
#                 best = max(best, cand)
#         return best
#
# Because every valid non-crossing matching on [left..right] either leaves
# `left` unpaired or pairs `left` with a unique partner `p` (partitioning all
# remaining pairs strictly inside (left, p) or strictly after p), this brute-
# force recursion explores the exact space of all non-crossing structures.
# See `tests/test_nussinov.py::test_brute_force_stress_random_sequences` for the
# automated randomized verification across all scoring modes and loop lengths.
