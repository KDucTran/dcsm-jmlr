# Drawdown-Constrained Sequential Mixing for Large Language Models

**Kim Duc Tran** (Dong A University; Univ. Lille, ENSAIT, ULR 2461 -- GEMTEX)  
**Kim Phuc Tran** (Univ. Lille, ENSAIT, ULR 2461 -- GEMTEX; Dong A University) · Corresponding author: `kim-phuc.tran@ensait.fr`

Official replication package and LaTeX source repository for the manuscript **Drawdown-Constrained Sequential Mixing for Large Language Models**, prepared for submission to the *Journal of Machine Learning Research* (JMLR).

- Compiled manuscript: [`DCSM_JMLR.pdf`](DCSM_JMLR.pdf) (35 pages, 11pt `jmlr2e` format)
- LaTeX & BibTeX sources: [`manuscript/DCSM_JMLR.tex`](manuscript/DCSM_JMLR.tex) and [`manuscript/DCSM_JMLR.bib`](manuscript/DCSM_JMLR.bib)
- End-to-end offline verifier: [`reproduce.py`](reproduce.py)

## Overview

Drawdown-Constrained Sequential Mixing (DCSM) combines a positive reference distribution $P_t$ with one or more positive alternative distributions $Q_t$ over a shared token vocabulary under logarithmic loss. At each token position, a two-scalar causal update reserves a ratcheting likelihood floor for $P_t$ and allocates the remaining likelihood surplus to $Q_t$, guaranteeing pathwise bounds on both cumulative excess loss from time zero (prefix budget $B$ bits) and peak-to-trough excess loss across every protected sub-interval (drawdown budget $D$ bits or position-dependent starting-point schedule $D_i$).

This repository contains all finite-horizon verification scripts, archived conditional log-probability arrays, SQuAD passage-shift replay records, fitted specialist and Human-Centered Learning Mechanics (HCLM) gating parameters, C++17 streaming controller implementations, CPU timing traces, and plotting scripts needed to reproduce every numerical table and empirical figure offline without GPU hardware or network downloads.

## Repository Layout

```text
dcsm-jmlr/
├── DCSM_JMLR.pdf                  # Compiled 35-page JMLR submission manuscript
├── README.md                      # Replication guide and manuscript-to-code index
├── reproduce.py                   # Single-command offline verification suite
├── requirements.txt               # Pinned Python dependencies (NumPy, pandas, Matplotlib)
├── CITATION.cff                   # Citation metadata
├── LICENSE                        # MIT License (code) and CC-BY 4.0 (manuscript/figures)
├── SHA256SUMS                     # File integrity manifest checked by `reproduce.py --verify`
├── push_to_github.sh              # Helper script to publish local commits to a GitHub remote
├── manuscript/
│   ├── DCSM_JMLR.tex              # Main LaTeX manuscript (6 sections, TikZ Figure 1)
│   ├── DCSM_JMLR.bib              # Verified BibTeX database (45 references)
│   ├── DCSM_JMLR.bbl              # Compiled bibliography for standalone TeX builds
│   ├── jmlr2e.sty                 # Official JMLR style package
│   └── figures/                   # Empirical vector PDF figures (Figures 2--6)
└── code/
    ├── README.md                  # Detailed protocol notes and optional raw-corpus rebuilds
    ├── main/                      # Core online predictors, theorem verifiers, 131k trigram & 1.7B runs
    ├── extension/                 # 32-assignment SQuAD paired passage shifts & logit-bias suffix replays
    ├── schedules/                 # Position-dependent schedule solver O(n log n), tests & timing plots
    └── historical/                # 135M bounded vs. full attention, C++17 controller, conditional floors & HCLM gates
```

## Quickstart: Offline Reproduction

The full verification suite runs offline on Linux or macOS using Python 3.11+ (tested with CPython 3.12 on Linux), `bash`, and a C++17 compiler (`g++`). Set aside roughly 100 MB of temporary disk space for the isolated working directory.

```bash
python3 reproduce.py --verify
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --output replication
```

`python reproduce.py --output replication` copies `code/` into `replication/code/`, executes all unit tests, randomized adversarial tree checks, C++17/Python controller parity tests, and empirical replays, verifies all **47 generated CSV tables** cell-by-cell against the archived reference outputs (within `rel_tol=1e-10`, `abs_tol=1e-9`), and rebuilds all **5 empirical vector PDF figures** under `replication/figures/` while leaving the repository files untouched. To run a second time, pass a new `--output` directory.

For a fast Python-only check (~5 seconds, no `bash` or `g++` required) covering the SQuAD 1.7B passage-shift replay, grid schedules, and variable starting-point budget experiments:

```bash
python3 reproduce.py --quick --output quick_run
```

## Manuscript-to-Code Mapping

| Manuscript Component | Scripts & Modules | Verified Outputs |
| --- | --- | --- |
| Section 3 (Theorems 1, 4, 5, 6; Corollary 2; Proposition 3; Figure 1) | [`code/main/online.py`](code/main/online.py), [`code/main/verify.py`](code/main/verify.py), [`code/main/test_online.py`](code/main/test_online.py), [`manuscript/DCSM_JMLR.tex`](manuscript/DCSM_JMLR.tex) (TikZ Fig. 1) | Finite-horizon envelope identities, binary adversarial trees, null-posterior parity, and $K$-expert checks |
| Section 3 (Theorem 8 & Algorithm 1: variable schedules $D_i$) | [`code/schedules/dcsm.py`](code/schedules/dcsm.py), [`code/schedules/test_dcsm.py`](code/schedules/test_dcsm.py) | 2,000 extremal paths, perturbed trajectories, and interior budget permutation invariance |
| Section 4 (Tables 1--2 & Figure 2: 1.7B SQuAD 32 cyclic assignments & greedy decoding) | [`code/extension/replay.py`](code/extension/replay.py), [`code/extension/dcsm_grid.py`](code/extension/dcsm_grid.py), [`code/extension/test_grid.py`](code/extension/test_grid.py), [`code/main/paired_qa.py`](code/main/paired_qa.py) | [`table1.csv`](code/extension/results/table1.csv), [`table2.csv`](code/extension/results/table2.csv), [`llm_tracking.csv`](code/extension/results/llm_tracking.csv), [`generation.csv`](code/main/results/generation.csv), [`qa.pdf`](manuscript/figures/qa.pdf) |
| Section 4 (Figure 3: interior budget sweep & 1-token boundary delay) | [`code/schedules/experiment.py`](code/schedules/experiment.py), [`code/schedules/plot.py`](code/schedules/plot.py) | [`limits.csv`](code/schedules/limits.csv), [`placement.csv`](code/schedules/placement.csv), [`budgets.pdf`](manuscript/figures/budgets.pdf) |
| Section 4 (Tables 3--5 & Figures 4--5: 131,072-token 4-domain streams & matched code/English branches) | [`code/main/evaluate.py`](code/main/evaluate.py), [`code/main/branch.py`](code/main/branch.py), [`code/main/plots.py`](code/main/plots.py) | [`primary.csv`](code/main/results/primary.csv), [`blocks.csv`](code/main/results/blocks.csv), [`branches.csv`](code/main/results/branches.csv), [`sensitivity.csv`](code/main/results/sensitivity.csv), [`reversal.pdf`](manuscript/figures/reversal.pdf), [`tracker.pdf`](manuscript/figures/tracker.pdf) |
| Section 4 (Table 6: frozen 1.7B block-reset unigram logit-tilt replay) | [`code/main/neural.py`](code/main/neural.py), [`code/extension/replay.py`](code/extension/replay.py) | [`table6.csv`](code/extension/results/table6.csv), [`bias_suffixes.csv`](code/extension/results/bias_suffixes.csv), [`neural.csv`](code/main/results/neural.csv) |
| Section 4 (Tables 7--14 & Figure 6: 135M bounded vs. full attention, conditional floors $\rho_t$, HCLM gate composition, Gutenberg reflow & CPU latency) | [`code/historical/replication/run.sh`](code/historical/replication/run.sh), [`code/historical/replication/run_extension.sh`](code/historical/replication/run_extension.sh), [`control.cpp`](code/historical/replication/control.cpp), [`conditional.py`](code/historical/replication/conditional.py) | [`code/historical/replication/results/*.csv`](code/historical/replication/results/), [`reflow.pdf`](manuscript/figures/reflow.pdf) |

## Minimal Online Usage

Combine raw logit vectors from a reference model and an alternative prompt or specialist over an identical vocabulary (from `code/schedules/`):

```python
import numpy as np
from dcsm import DCSM

controller = DCSM(prefix_bits=1.0)
ref_logits = np.array([0.6, -0.5, 1.7])
alt_logits = np.array([1.3, 0.1, -0.3])

# Commit to mixed log-probabilities before observing the realized token
h_logprob, p_logprob, q_logprob = controller.predict(ref_logits, alt_logits)
y = 0  # realized token index
end_of_answer_id = 2

# Enforce 6-bit budget from completed answer boundaries and 8-bit budget inside answers
gain_bits = controller.observe(
    p_logprob[y],
    q_logprob[y],
    next_bits=6.0 if y == end_of_answer_id else 8.0,
)
print(f"Mixed probabilities: {np.exp(h_logprob)}, cumulative gain: {gain_bits:.4f} bits")
```

For constant $(B,D)$ mixing coupled with fixed-share expert tracking on log-probability vectors, see [`code/README.md`](code/README.md) (`from main.online import FixedShare, Protected`).

## Building the Manuscript

Compile `manuscript/DCSM_JMLR.tex` with a standard TeX Live distribution (`pdflatex` + `bibtex`):

```bash
cd manuscript
pdflatex -interaction=nonstopmode -halt-on-error DCSM_JMLR.tex
bibtex DCSM_JMLR
pdflatex -interaction=nonstopmode -halt-on-error DCSM_JMLR.tex
pdflatex -interaction=nonstopmode -halt-on-error DCSM_JMLR.tex
```

## Optional Raw-Corpus and Pretrained Checkpoint Reconstruction

Pretrained weights (`SmolLM2-1.7B-Instruct-GGUF` and `SmolLM2-135M-Instruct`) and public raw text corpora (SQuAD v1.1, CPython, Project Gutenberg novels, GSM8K, WikiText-2, Tiny Shakespeare) are external and not required for `reproduce.py`. Full step-by-step instructions to re-download public corpora, refit HCLM gates (`bash run.sh --fit && bash run_extension.sh --fit`), or re-score pretrained checkpoints from scratch are documented in [`code/README.md`](code/README.md) and [`code/historical/README.md`](code/historical/README.md).

## Citation

```bibtex
@article{tran2026dcsm,
  author  = {Kim Duc Tran and Kim Phuc Tran},
  title   = {Drawdown-Constrained Sequential Mixing for Large Language Models},
  journal = {Journal of Machine Learning Research},
  year    = {2026},
  note    = {Submitted manuscript},
  url     = {https://github.com/kimphuctran/dcsm-jmlr}
}
```

## License

All software, scripts, and C++17/Python controller implementations in this repository are released under the [MIT License](LICENSE). The manuscript text and figures (`DCSM_JMLR.pdf` and `manuscript/`) are distributed under [Creative Commons Attribution 4.0 International (CC-BY 4.0)](https://creativecommons.org/licenses/by/4.0/), consistent with the JMLR publication license.
