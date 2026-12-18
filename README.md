<div align="center">

<img src="report/assets/university_logo.png" alt="Cairo University" height="68" />
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
<img src="report/assets/faculty_logo.png" alt="Faculty of Engineering, Cairo University" height="68" />

# 🧬 RNA Secondary Structure Prediction Using Dynamic Programming

**Bottom-Up Nussinov & Weighted Nussinov Interval DP Engine · Interactive Streamlit Workbench · IEEE Technical Report**

*Cairo University · Faculty of Engineering · Systems & Biomedical Engineering Department (SBES 252 — Project 2 | Team 4)*

<p>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/Streamlit-Interactive%20GUI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit GUI" />
  <img src="https://img.shields.io/badge/Pytest-32%2F32%20Passed-10B981?style=for-the-badge&logo=pytest&logoColor=white" alt="Pytest 32/32" />
  <img src="https://img.shields.io/badge/Brute--Force%20Oracle-432%2F432%20Exact-0EA5E9?style=for-the-badge" alt="432/432 Exact" />
  <img src="https://img.shields.io/badge/O(n%C2%B3)%20Fit-R%C2%B2%20%3D%200.9932-F59E0B?style=for-the-badge" alt="O(n^3) Fit" />
  <img src="https://img.shields.io/badge/IEEE%20Report-LaTeX%20%2B%20BibTeX-008080?style=for-the-badge&logo=latex&logoColor=white" alt="IEEE LaTeX Report" />
</p>

<p>
  <a href="#-live-algorithm-visualization">Animations</a> •
  <a href="#-key-features">Features</a> •
  <a href="#-mathematical-formulation">Algorithm</a> •
  <a href="#-experimental-results--visual-gallery">Results & Gallery</a> •
  <a href="#-interactive-streamlit-workbench">Streamlit GUI</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-ieee-technical-report">IEEE Report</a> •
  <a href="#-team-4">Team</a>
</p>

<br />

<img src="assets/readme/rna_folding_hero.gif" alt="Live Bottom-Up Nussinov DP Table Fill and 2D RNA Folding Animation" width="100%" />

<sub><em>Live visualization generated directly from <code>src/nussinov_dp.py</code>: diagonal bottom-up interval DP fill followed by backtracking and real-time 2D RNA arc folding on <code>GGGAAAUCC</code> (Weighted H-Bonds, L<sub>min</sub> = 3, Optimal Score = 7).</em></sub>

</div>

---

## ✨ Key Features

| Capability | Description |
| :--- | :--- |
| **Exact Interval DP Engine** | Bottom-up diagonal $O(n^3)$ time / $O(n^2)$ space solver with iterative stack backtracking (no recursion-depth limits) and structured step-by-step `TraceStep` logging. |
| **3 Biophysical Scoring Modes** | Supports canonical `watson_crick`, wobble-enabled `wobble` (G–U), and thermodynamic-inspired `weighted_hbonds` (G–C = 3, A–U = 2, G–U = 1). |
| **Programmatic Invariant Verifier** | Every solution passes an $O(n)$ stack verifier confirming non-crossing (pseudoknot-free) pairs, minimum hairpin loop constraint $j - i > L_{\min}$, and exact score match with `dp[0][n-1]`. |
| **Brute-Force Optimality Proof** | Stress-tested against an independent zero-memoization exhaustive oracle across **432 random RNA sequences** ($n \le 12$, all 3 modes, $L_{\min} \in \{0..3\}$) with **100% agreement**. |
| **4-Tab Streamlit Workbench** | Interactive GUI with curated biological presets, `.fasta`/`.txt` upload, DNA `T → U` auto-transcription, live DP heatmaps, 2D arc diagrams, and live $O(n^3)$ benchmarking. |
| **Publication-Ready IEEE Report** | Complete two-column `IEEEtran` LaTeX paper (`report/report.tex`), 11 verified BibTeX references, 300-DPI figures, and a one-click Overleaf archive (`report/overleaf_report.zip`). |

---

## 🧮 Mathematical Formulation

Given an RNA sequence $S = s_0 s_1 \dots s_{n-1}$ over $\{A, U, C, G\}$ and minimum hairpin loop length $L_{\min} \ge 0$, let $\text{dp}[i][j]$ be the maximum achievable base-pairing score on subinterval $S[i..j]$ subject to the **non-crossing (pseudoknot-free)** constraint:

- **Base Cases:** $\text{dp}[i][j] = 0$ whenever $j - i \le L_{\min}$ or $i \ge j$.
- **Bottom-Up Recurrence** (filled by increasing interval span $s = j - i$ from $L_{\min} + 1$ to $n - 1$):

$$\text{dp}[i][j] = \max\Big(\underbrace{\text{dp}[i+1][j]}_{i\text{ unpaired}},\;\underbrace{\text{dp}[i][j-1]}_{j\text{ unpaired}},\;\underbrace{\text{dp}[i+1][j-1] + w(s_i, s_j)}_{(i,j)\text{ paired if valid}},\;\underbrace{\max_{i < k < j}\big(\text{dp}[i][k] + \text{dp}[k+1][j]\big)}_{\text{bifurcation at }k}\Big)$$

| Scoring Mode | `G–C` / `C–G` | `A–U` / `U–A` | `G–U` / `U–G` | Biological Rationale |
| :--- | :---: | :---: | :---: | :--- |
| **`watson_crick`** | `1` | `1` | `0` | Classic Nussinov base-pair maximization (canonical pairs only) |
| **`wobble`** | `1` | `1` | `1` | Includes non-canonical G–U wobble pairs common in RNA helices |
| **`weighted_hbonds`** | `3` | `2` | `1` | Weights pairs by relative hydrogen-bond stability (`G–C > A–U > G–U`) |

---

## 🎞️ Live Algorithm Visualization

### Multi-Domain Bifurcation Folding ($k$-Split)

Why is the $O(n^3)$ bifurcation term $\max_{i<k<j}(\text{dp}[i][k] + \text{dp}[k+1][j])$ mathematically necessary? On multi-domain RNAs such as `GGGGAAAAACCCCAACCCCAAAAAGGGG` (28 nt), global outer nesting is blocked by non-crossing constraints. The solver detects the exact bifurcation split at $k = 13$ and folds both independent hairpins optimally:

<div align="center">
  <img src="assets/readme/bifurcation_fold.gif" alt="Bifurcation Multi-Domain RNA Folding Animation" width="100%" />
</div>

---

## 📊 Experimental Results & Visual Gallery

### Verified Curated Benchmarks ($L_{\min} = 3$)

| Curated Sequence | Length ($n$) | Scoring Mode | Optimal Score | Pairs (`GC/AU/GU`) | Runtime | Predicted Dot-Bracket |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **Teaching Example** (`GGGAAAUCC`) | `9 nt` | `watson_crick` | **2** | 2 (`2/0/0`) | `0.06 ms` | `((.....))` |
| **Teaching Example** (`GGGAAAUCC`) | `9 nt` | `wobble` | **3** | 3 (`2/0/1`) | `0.04 ms` | `(((...)))` |
| **Teaching Example** (`GGGAAAUCC`) | `9 nt` | `weighted_hbonds` | **7** | 3 (`2/0/1`) | `0.04 ms` | `(((...)))` |
| **Classic Hairpin Stem-Loop** | `24 nt` | `watson_crick` | **9** | 9 (`6/3/0`) | `0.75 ms` | `(((((((((......)))))))))` |
| **Two-Hairpin Bifurcation** | `28 nt` | `watson_crick` | **8** | 8 (`8/0/0`) | `1.10 ms` | `((((.....))))..((((.....))))` |
| **Pre-miRNA Hairpin** (*let-7*-like) | `60 nt` | `weighted_hbonds` | **49** | 20 (`9/11/0`) | `6.71 ms` | `(((..((((.(((.(((.(...)))...` |
| **Yeast $\text{tRNA}^{\text{Phe}}$** | `76 nt` | `weighted_hbonds` | **67** | 26 (`16/9/1`) | `6.81 ms` | `..((.(...(((((((((((....)...` |

### 300-DPI Publication Figures

<div align="center">

#### 1. Canonical 24-nt Hairpin 2D Arc Diagram
<img src="report/figures/fig2_arc_diagram.png" alt="24-nt Classic Hairpin 2D RNA Arc Diagram" width="92%" />

<br />

#### 2. Parameter Sensitivity on 76-nt Yeast tRNA<sup>Phe</sup> (Scoring Modes × Loop Lengths)
<img src="report/figures/fig3_param_comparison.png" alt="Parameter Sensitivity Bar Chart on Yeast tRNA-Phe" width="95%" />

<br />

#### 3. Empirical Runtime Scaling vs. Theoretical $O(n^3)$ ($R^2 = 0.9932$)
<img src="report/figures/fig4_runtime_scaling.png" alt="Empirical Runtime Scaling vs Theoretical O(n^3)" width="95%" />

</div>

---

## 🖥️ Interactive Streamlit Workbench

Launch `app.py` for an interactive 4-tab exploration environment:

| Tab | What You Can Explore |
| :--- | :--- |
| **1. Solver & Structure Visualizer** | Type custom RNA/FASTA input, pick any curated biological preset, or upload `.fasta`/`.txt` files; toggle `scoring_mode`, `min_loop_length` (0–6), and DNA `T → U` auto-conversion; inspect live metrics, dot-bracket fold, 2D Arc Diagram, and DP Matrix Heatmap. |
| **2. DP Table & Backtracking Steps** | Inspect the color-coded numeric upper-triangular DP matrix (**Red** = `PAIR`, **Orange** = `BIFURCATE`, **Blue** = `SKIP`), with automatic window-slicing for $n > 40$, plus the complete step-by-step backtracking decision log. |
| **3. Test Cases & Edge-Case Validator** | One-click automated execution of all 11 built-in core + edge-case scenarios (empty input, invalid chars `AUGX12`, too-short `AUG`, poly-A `AAAAAAAA`, strict DNA rejection, and DNA `T → U` transcription). |
| **4. Parameter Comparison & Benchmark** | Side-by-side grouped bar charts across all 3 scoring modes and $L_{\min}$ values, plus a live $O(n^3)$ runtime benchmark generator. |

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/YoussefYoussefG/RNA-secondary-structure-dp.git
cd RNA-secondary-structure-dp

# 2. Create a virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Launch the interactive Streamlit GUI
streamlit run app.py
```

### Run Automated Tests & Experiments

```bash
# Full test suite: unit tests, edge cases & 432 brute-force optimality trials
pytest -v

# Run automated experiments and export CSV tables + PNG figures to outputs/
python src/experiments.py
```

<details>
<summary><b>📁 Click to expand Project Folder Architecture</b></summary>

```text
RNA-secondary-structure-dp/
├── app.py                              # Interactive 4-tab Streamlit GUI
├── requirements.txt                    # Minimal Python dependencies
├── README.md                           # Project showcase & documentation
├── assets/
│   └── readme/
│       ├── rna_folding_hero.gif        # Animated diagonal DP fill + RNA folding
│       └── bifurcation_fold.gif        # Animated 28-nt multi-domain bifurcation
├── src/
│   ├── __init__.py                     # Package exports
│   ├── nussinov_dp.py                  # Bottom-Up Interval DP engine, trace & O(n) verifier
│   ├── datasets.py                     # Curated biological/edge test cases & FASTA parser
│   ├── visualizations.py               # DP heatmap, 2D arc diagram & O(n^3) plots
│   └── experiments.py                  # Automated benchmark & CSV/PNG exporter
├── tests/
│   └── test_nussinov.py                # 32 pytest suites including 432-trial brute-force oracle
├── outputs/                            # Exported experiment CSV summaries & figures
└── report/
    ├── report.tex                      # IEEEtran two-column conference report
    ├── references.bib                  # 11 verified IEEE BibTeX citations
    ├── overleaf_report.zip             # Ready-to-upload Overleaf archive
    ├── assets/                         # Cairo University & Faculty of Engineering logos
    └── figures/                        # 300-DPI publication figures (fig1–fig4)
```

</details>

---

## 📄 IEEE Technical Report

A complete two-column IEEE conference paper (`report/report.tex` + `report/references.bib`) covering biomedical motivation, related work, formal definitions, DP formulation, strong-induction correctness proofs, $O(n^3)$ summation derivation, experimental evaluation, and limitations is included in [`report/`](report/).

<details>
<summary><b>🛠️ How to Compile the IEEE Report (Overleaf or Local TeX Live)</b></summary>

- **Overleaf (1-Click):** Upload [`report/overleaf_report.zip`](report/overleaf_report.zip) via *New Project → Upload Project* and click **Recompile**.
- **Local TeX Live:**
  ```bash
  cd report
  pdflatex report.tex && bibtex report && pdflatex report.tex && pdflatex report.tex
  ```

</details>

---

## 👥 Team 4

**Cairo University — Faculty of Engineering — Systems and Biomedical Engineering Department (SBES)**  
*Course: SBES 252 — Dynamic Programming in Biomedical Applications (Project 2)*

| Team Member | Student Code |
| :--- | :---: |
| **Omar Nasser** | `1210267` |
| **Youssef Waseem** | `1210345` |
| **Youssef Gamal** | `2200005` |
| **Seif Al Shaer** | `1200324` |
