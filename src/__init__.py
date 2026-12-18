"""SBES 252 - Project 2: RNA Secondary Structure Prediction Using Dynamic Programming.

Package exposing the core Nussinov / Weighted Nussinov Interval DP solver,
curated biological and edge-case datasets, publication-ready visualizations,
and automated experimental benchmarking tools.
"""

from src.nussinov_dp import (
    NussinovResult,
    SanitizedInput,
    ScoringMode,
    TraceStep,
    dot_bracket_from_pairs,
    is_valid_pair,
    pair_score,
    sanitize_rna_sequence,
    solve_nussinov,
    verify_structure,
)

__all__ = [
    "NussinovResult",
    "SanitizedInput",
    "ScoringMode",
    "TraceStep",
    "dot_bracket_from_pairs",
    "is_valid_pair",
    "pair_score",
    "sanitize_rna_sequence",
    "solve_nussinov",
    "verify_structure",
]
