"""Curated RNA datasets, edge cases, and FASTA/plain-text parsers.

Provides ready-to-run biological and pedagogical RNA test cases for the
Nussinov Interval DP solver, along with structured edge cases for automated
validation and interactive exploration in the Streamlit GUI.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from src.nussinov_dp import ScoringMode


@dataclass(frozen=True)
class RNATestCase:
    """Metadata and sequence definition for a curated RNA test case."""

    id: str
    name: str
    category: str  # "core" or "edge_case"
    sequence: str
    description: str
    default_scoring_mode: ScoringMode = ScoringMode.WATSON_CRICK
    default_min_loop_length: int = 3
    auto_convert_t_to_u: bool = False
    expect_error: bool = False
    expected_error_substring: Optional[str] = None
    notes: str = ""


# -----------------------------------------------------------------------------
# Curated Core Biological & Pedagogical Test Cases
# -----------------------------------------------------------------------------
CORE_TEST_CASES: List[RNATestCase] = [
    RNATestCase(
        id="teaching_9nt",
        name="1. Small Presentation Example (9 nt)",
        category="core",
        sequence="GGGAAAUCC",
        description=(
            "Compact 9-nt teaching sequence ideal for cell-by-cell DP table "
            "walkthroughs. Demonstrates how G-U wobble pairing unlocks the "
            "innermost pair (2, 6): score 2 in Watson-Crick vs. 3 in Wobble "
            "vs. 7 in Weighted H-Bonds."
        ),
        default_scoring_mode=ScoringMode.WOBBLE,
        default_min_loop_length=3,
        notes="Expected dot-bracket: ((.....)) [WC], (((...))) [Wobble / H-Bonds].",
    ),
    RNATestCase(
        id="classic_hairpin_24nt",
        name="2. Classic Hairpin Stem-Loop (24 nt)",
        category="core",
        sequence="GGGCUAAGCAAAAAAGCUUAGCCC",
        description=(
            "Clean 24-nt canonical stem-loop featuring a 9-bp Watson-Crick stem "
            "(6 G-C pairs + 3 A-U pairs) enclosing a 6-nt poly-A apical loop."
        ),
        default_scoring_mode=ScoringMode.WATSON_CRICK,
        default_min_loop_length=3,
        notes="Forms a canonical 9-bp hairpin: (((((((((......))))))))).",
    ),
    RNATestCase(
        id="bifurcation_multiloop_28nt",
        name="3. Bifurcation / Two-Hairpin Example (28 nt)",
        category="core",
        sequence="GGGGAAAAACCCCAACCCCAAAAAGGGG",
        description=(
            "Engineered 28-nt multi-domain RNA consisting of two complementary "
            "hairpins separated by an AA linker. Any global nesting is blocked "
            "by non-crossing constraints, strictly requiring a k-split bifurcation."
        ),
        default_scoring_mode=ScoringMode.WATSON_CRICK,
        default_min_loop_length=3,
        notes="Optimal structure requires bifurcation: ((((.....))))..((((.....)))).",
    ),
    RNATestCase(
        id="pre_mirna_hairpin_60nt",
        name="4. Biological Pre-miRNA Hairpin (60 nt)",
        category="core",
        sequence=(
            "UGAGGUAGUAGGUUGUAUAGUUUUAGGGUCACACCCACCACUGGGAGAUAACUAUACAAU"
        ),
        description=(
            "60-nt pre-microRNA-like stem-loop sequence modeled after human "
            "let-7 family precursors, containing both Watson-Crick and G-U "
            "wobble pairings across a long imperfect hairpin."
        ),
        default_scoring_mode=ScoringMode.WEIGHTED_HBONDS,
        default_min_loop_length=3,
        notes="Illustrates realistic biological folding with internal bulges and G-U wobbles.",
    ),
    RNATestCase(
        id="yeast_trna_phe_76nt",
        name="5. Yeast tRNA-Phe Cloverleaf Sequence (76 nt)",
        category="core",
        sequence=(
            "GCGGAUUUAGCUCAGUUGGGAGAGCGCCAGACUGAAGAUCUGGAGGUCCUGUGUUCGAUC"
            "CACAGAAUUCGCACCA"
        ),
        description=(
            "Classic 76-nt Saccharomyces cerevisiae phenylalanine tRNA (tRNA^Phe) "
            "unmodified ribonucleotide sequence. Exhibits multiple stems and "
            "bifurcations characteristic of tRNA secondary structure."
        ),
        default_scoring_mode=ScoringMode.WEIGHTED_HBONDS,
        default_min_loop_length=3,
        notes="Real biological benchmark sequence (76 nt).",
    ),
]


# -----------------------------------------------------------------------------
# Curated Edge Cases & Input Validation Scenarios
# -----------------------------------------------------------------------------
EDGE_TEST_CASES: List[RNATestCase] = [
    RNATestCase(
        id="edge_empty",
        name="Edge Case: Empty Input",
        category="edge_case",
        sequence="",
        description="Empty string must be rejected cleanly with a ValueError.",
        expect_error=True,
        expected_error_substring="empty",
    ),
    RNATestCase(
        id="edge_invalid_chars",
        name="Edge Case: Invalid Characters (AUGX12)",
        category="edge_case",
        sequence="AUGX12",
        description=(
            "Sequence containing non-RNA characters ('X', '1', '2') must raise "
            "a clear ValueError listing the invalid characters."
        ),
        expect_error=True,
        expected_error_substring="Invalid character",
    ),
    RNATestCase(
        id="edge_too_short",
        name="Edge Case: Too-Short Sequence (AUG)",
        category="edge_case",
        sequence="AUG",
        description=(
            "3-nt sequence with min_loop_length=3 has no index pair satisfying "
            "j - i > 3; must return score 0 and dot-bracket '...'."
        ),
        default_min_loop_length=3,
        expect_error=False,
        notes="Expected score = 0, dot-bracket = '...'.",
    ),
    RNATestCase(
        id="edge_unpairable",
        name="Edge Case: Unpairable Homopolymer (AAAAAAAA)",
        category="edge_case",
        sequence="AAAAAAAA",
        description=(
            "8-nt poly-A sequence has no complementary bases; must return score "
            "0 and all dots '........'."
        ),
        expect_error=False,
        notes="Expected score = 0, dot-bracket = '........'.",
    ),
    RNATestCase(
        id="edge_dna_strict_reject",
        name="Edge Case: DNA Input 'ATGCGTAC' (Strict RNA Mode)",
        category="edge_case",
        sequence="ATGCGTAC",
        description=(
            "DNA sequence containing 'T' with auto_convert_t_to_u=False must "
            "raise a ValueError with a helpful transcription hint."
        ),
        auto_convert_t_to_u=False,
        expect_error=True,
        expected_error_substring="Auto-convert T -> U",
    ),
    RNATestCase(
        id="edge_dna_auto_convert",
        name="Edge Case: DNA Input 'ATGCGTAC' (Auto-Convert T -> U)",
        category="edge_case",
        sequence="ATGCGTAC",
        description=(
            "DNA sequence containing 'T' with auto_convert_t_to_u=True must "
            "transcribe T -> U ('AUGCGUAC'), emit a conversion notice, and fold cleanly."
        ),
        default_scoring_mode=ScoringMode.WATSON_CRICK,
        default_min_loop_length=3,
        auto_convert_t_to_u=True,
        expect_error=False,
        notes="Transcribed to AUGCGUAC (8 nt).",
    ),
]


ALL_TEST_CASES: List[RNATestCase] = CORE_TEST_CASES + EDGE_TEST_CASES

TEST_CASE_BY_ID: Dict[str, RNATestCase] = {tc.id: tc for tc in ALL_TEST_CASES}
TEST_CASE_BY_NAME: Dict[str, RNATestCase] = {tc.name: tc for tc in ALL_TEST_CASES}


def get_test_case(identifier: str) -> RNATestCase:
    """Look up a curated test case by id or display name."""
    if identifier in TEST_CASE_BY_ID:
        return TEST_CASE_BY_ID[identifier]
    if identifier in TEST_CASE_BY_NAME:
        return TEST_CASE_BY_NAME[identifier]
    raise KeyError(f"Unknown test case identifier: '{identifier}'.")


def parse_fasta_or_text(content: str) -> List[Tuple[str, str]]:
    """Parse FASTA or plain-text RNA/DNA content into (header, raw_sequence) records.

    Supports:
        - Standard single- or multi-record FASTA files (headers starting with '>').
        - Plain-text files containing one raw sequence (possibly spanning multiple lines).

    Args:
        content: Raw text loaded from a .fasta, .fa, .txt file or text input.

    Returns:
        List of (header, raw_sequence) tuples. Plain-text input yields a single
        record with header "Plain Text Sequence".

    Raises:
        ValueError: If the content contains no sequence data.
    """
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Uploaded or provided sequence text is empty.")

    lines = [line.strip() for line in content.splitlines() if line.strip()]
    has_fasta_header = any(line.startswith(">") for line in lines)

    if not has_fasta_header:
        combined = "".join(lines)
        return [("Plain Text Sequence", combined)]

    records: List[Tuple[str, str]] = []
    current_header: Optional[str] = None
    current_chunks: List[str] = []

    for line in lines:
        if line.startswith(">"):
            if current_header is not None:
                records.append((current_header, "".join(current_chunks)))
            current_header = line[1:].strip() or f"Record {len(records) + 1}"
            current_chunks = []
        else:
            if current_header is None:
                # Sequence lines appearing before the first header
                current_header = "Unnamed Record"
            current_chunks.append(line)

    if current_header is not None:
        records.append((current_header, "".join(current_chunks)))

    # Filter out records that had only headers and no sequence body
    non_empty = [(hdr, seq) for hdr, seq in records if seq.strip()]
    if not non_empty:
        raise ValueError("FASTA input contains headers but no sequence data.")

    return non_empty


def load_sequences_from_file(filepath: Union[str, Path]) -> List[Tuple[str, str]]:
    """Read a .fasta/.fa/.txt file from disk and parse its sequence records."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Sequence file not found: {path}")
    text = path.read_text(encoding="utf-8")
    return parse_fasta_or_text(text)
