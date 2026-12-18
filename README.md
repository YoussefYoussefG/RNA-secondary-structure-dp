# SBES 252 — Project 2: RNA Secondary Structure Prediction Using Dynamic Programming

**Cairo University — Faculty of Engineering, Systems and Biomedical Engineering Department (SBES)**  
**Course:** SBES 252 — Dynamic Programming in Biomedical Applications (Project 2 | Team 4)

A complete Python + Streamlit implementation and IEEE conference technical report for **Nussinov** and **Weighted Nussinov** Bottom-Up Interval Dynamic Programming for pseudoknot-free RNA secondary structure prediction.

## Team 4
- **Omar Nasser** (Code: `1210267`)
- **Youssef Waseem** (Code: `1210345`)
- **Youssef Gamal** (Code: `2200005`)
- **Seif Al Shaer** (Code: `1200324`)

## Overview

Given an RNA sequence $S$ of length $n$ over $\{A, U, C, G\}$, the solver computes the optimal non-crossing set of base pairs maximizing total pairing score subject to a minimum hairpin loop constraint ($j - i > L_{\min}$):

$$\text{dp}[i][j] = \max\Big(\text{dp}[i+1][j],\; \text{dp}[i][j-1],\; \text{dp}[i+1][j-1] + w(S_i, S_j),\; \max_{i < k < j} \big(\text{dp}[i][k] + \text{dp}[k+1][j]\big)\Big)$$

- **Time Complexity:** $O(n^3)$ (verified empirically: $R^2 = 0.9932$ across $n = 10 \dots 100$)
- **Space Complexity:** $O(n^2)$
- **Scoring Modes:**
  1. `watson_crick`: $(A, U)=1,\; (G, C)=1$
  2. `wobble`: $(A, U)=1,\; (G, C)=1,\; (G, U)=1$
  3. `weighted_hbonds`: $(G, C)=3,\; (A, U)=2,\; (G, U)=1$
- **Verification:** Every predicted structure is programmatically verified to be non-crossing (no pseudoknots), satisfy `min_loop_length`, and sum strictly to `dp[0][n - 1]`. Randomized brute-force stress testing confirms **100% optimality across 432 trials** ($n \le 12$).

## Project Structure

```text
.
├── app.py                        # Interactive 4-tab Streamlit GUI
├── requirements.txt              # Minimal Python dependencies
├── README.md                     # Project documentation
├── src/
│   ├── __init__.py               # Package exports
│   ├── nussinov_dp.py            # Bottom-Up Interval DP engine, backtracking trace & verifier
│   ├── datasets.py               # Curated biological/pedagogical test cases, edge cases & FASTA parser
│   ├── visualizations.py         # DP matrix heatmap, 2D RNA arc diagram & O(n^3) scaling plots
│   └── experiments.py            # Automated experimental runner & CSV/PNG artifact exporter
├── tests/
│   └── test_nussinov.py          # Unit tests, edge-case tests & 432-trial brute-force stress tests
├── outputs/                      # Exported CSV tables and figures from src/experiments.py
└── report/
    ├── report.tex                # IEEEtran two-column conference report
    ├── references.bib            # Verified IEEE BibTeX bibliography
    ├── assets/                   # Cairo University & Faculty of Engineering logos
    ├── figures/                  # 300-DPI publication figures generated from codebase
    └── overleaf_report.zip       # Self-contained Overleaf upload archive
```

## Installation

Create a virtual environment and install the minimal dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the Interactive GUI

```bash
streamlit run app.py
```

The application includes four interactive tabs:
1. **Solver & Structure Visualizer** — Manual input, curated biological presets, `.fasta`/`.txt` upload, dot-bracket notation, 2D RNA Arc Diagram, and DP Matrix Heatmap with backtracking highlights.
2. **DP Table & Backtracking Steps** — Styled numeric upper-triangular DP table (with window slicing for $n > 40$) and step-by-step backtracking trace log.
3. **Test Cases & Edge-Case Validator** — One-click verification of all 11 core test cases and input validation edge cases.
4. **Parameter Comparison & Complexity Benchmark** — Sensitivity analysis across all 3 scoring modes and `min_loop_length` values plus a live $O(n^3)$ runtime scaling benchmark.

## Running Automated Tests & Experiments

Run the complete test suite (32 tests including 432 brute-force optimality stress trials):

```bash
pytest -v
```

Run the automated experimental suite and export summary CSV tables and PNG figures to `outputs/`:

```bash
python src/experiments.py
```

## Compiling the IEEE Report

Upload `report/overleaf_report.zip` directly to Overleaf, or compile locally with TeX Live:

```bash
cd report
pdflatex report.tex && bibtex report && pdflatex report.tex && pdflatex report.tex
```
