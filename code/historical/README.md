# Bounded and full attention experiments

These experiments compare a 135M model under two attention schemes, with a separate 1.7B transfer pilot. Both 135M systems score the same 24,576 evaluation targets and use 24,576 development targets. The conditional-density study reuses the evaluation windows. The constraint tests reuse the training and control examples. The reflow, switch and model-transfer studies use additional excerpts.

## Offline replay

Start in `code/historical`. Linux, Bash, CPython 3.12 and `g++` with C++17 support suffice. Verify the archive before running the scripts, which rewrite result summaries and figures. Use a fresh copy for each configuration.

```bash
sha256sum --quiet -c SHA256SUMS
cd replication
python -m pip install -r requirements.txt
bash run.sh
bash run_extension.sh
```

All subsequent commands assume the `replication` directory. The first run uses saved gates. It scores the models, checks the scalar and C++ controllers, and verifies operation counts. The second run evaluates the conditional bounds, reads the constraint tests and timing trace, and compares the paired excerpts. Both scripts set a single BLAS thread. Figures appear in `../figures/`. The manuscript uses `reflow.pdf`. The other plots illustrate the envelope and individual trajectories.

To repeat all 48 development-only gate fits, the 64 constraint-test fits and the 48 adverse-group continuations without neural inference, run the following in a working copy.

```bash
bash run.sh --fit
bash run_extension.sh --fit
```

## Evidence and definitions

| Analysis | Scripts or evidence relative to `replication/` |
| --- | --- |
| Source windows and observed newline effects | `data/windows.json`, `results/decomposition.csv` |
| Specialists, online controller and variants | `controller.py`, `control.cpp`, `guard.py`, `cells.py`, `score.py` |
| Gate fitting | `original.py`, `results/training.csv`, `results/gates.npz`, `results/fit_log.txt` |
| Pooled and tail perplexity | `results/pooled.csv`, `results/scores.csv` |
| Passage sensitivity | `contrasts.py`, `results/leave_one_out.csv` |
| Budget and expert sensitivity | `results/certificates.csv`, `results/sensitivity.csv`, `results/experts.csv`, `results/blocks.csv` |
| Conditional bounds | `conditional.py`, `data/minima_*.npz`, `results/conditional.csv` |
| Posterior reduction and envelope | `verify_extension.py`, `finite.py`, `test_extension.py`, `results/posterior_audit.csv` |
| Caps and information requests | `stress.py`, `results/stress_bounded.csv`, `results/stress_full.csv`, `results/stress_summary.csv` |
| Adverse-group tests | `risks.py`, `results/risk_challenge.csv`, `results/risk_summary.csv` |
| Reflowed and original text | `passages.py`, `new_data.py`, `transfer_figure.py`, `results/transfer.csv`, `results/format.csv` |
| Switching and transfer to the larger checkpoint | `larger.py`, `summarise.py`, `results/switch.csv` |
| Logical work, memory and validation | `engine/counts.py`, `audit_cost.py`, `results/operations.csv`, `results/allocations.csv`, `results/cost.csv`, `results/validation.csv` |
| Throughput | `latency.py`, `audit_streams.py`, `results/timing.csv`, `results/throughput.csv` |

Each score archive in `data/` corresponds to a phase, a source and an attention system. The 12 primary archives store six fields. Natural logs are used internally.

| Field | Meaning |
| --- | --- |
| `raw` | Target log probability under the calibrated backbone before adaptive readout |
| `lp` | Target log probability under the reference with retrieval |
| `delta` | 8,192 by 18 log ratios of specialists to the reference, with a null first column |
| `routed` | Log ratio of token DCSM to its own reference at each step |
| `nl` | Whether the target contains a newline, used for analysis and control groups |
| `sha` | SHA-256 digest of 8,193 source IDs including the previous input, stored as little-endian 64-bit integers |

Each primary evaluation window has 8,192 targets. Perplexity is the exponential of negative mean log probability over all three windows. To read the two-level table use `pandas.read_csv("results/pooled.csv", header=[0,1], index_col=[0,1])`. The single-header file `scores.csv` contains individual observations.

The source codes `wiki`, `play` and `novel` identify WikiText-2, Tiny Shakespeare and Pride and Prejudice. The model labels `bounded` and `full` identify the two 135M systems. The `large` label identifies the 1.7B pilot. Seed zero marks deterministic procedures.

| Score label | Predictor |
| --- | --- |
| `raw`, `base`, `proposal` | Pre-readout backbone, retrieval reference and specialist mixture, respectively |
| `static`, `prior` | Equal share per token and equal sequence priors, respectively |
| `HCLM` | Gate trained with the original HCLM update |
| `Balanced` | Same proposal with the information constraint and finite-step information check removed |
| `ERM` | Gate trained using task loss |
| `protected` | Token DCSM for the reference and the specialist mixture |
| `composed` | Token DCSM for the reference and the fitted HCLM gate |

In the dual comparison, `base` and `protected` identify the full reference used by the outer controller. The conditional bounds labelled `robust`, `posterior`, `half_min` and `exact_min` are zero, the null posterior mass, half the 33-cell minimum and the exact 33-cell minimum, respectively. The `fixed_prior` diagnostic can breach the budget. Run `python conditional.py` for a binary counterexample. The replay treats a realised ratio within 2e-14 of a positive conditional bound as a tie. `PosteriorController` in `cells.py` removes the null prior from the internal mixture. `Controller` in `controller.py` retains it. The native controller uses 32 candidate IDs and allows up to 8,192 inputs.

The 24 archives under `experiments/` store target probabilities, log ratios, controlled increments, conditional minima, posterior mass and passage metadata. A reset on the second segment retains the reference history. In `switch.csv` the gain compares second segments. The prefix statistics for an extracted suffix with carried state have no fresh one-bit limit.

## Optional checkpoint and source reconstruction

Use a separate environment for neural inference. The frozen arrays in `engine/weights` supply calibration, corrections, token shapes, readout parameters and the transition model. Obtain the following external inputs before reconstruction.

- Save `config.json`, `tokenizer.json` and `model.safetensors` from [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) in `small/`.
- For the transfer pilot, save the corresponding three files from [SmolLM2-1.7B-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/tree/31b70e2e869a7173562077fd711b654946d38674) in `large/`. This full-attention pilot uses the original checkpoint, whereas the main LLM experiments use GGUF.
- Run `sources.py` below for the four books and the CPython excerpt. It verifies source hashes. Add [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet) as `corpora/test.parquet` and [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) as `corpora/tinyshakespeare.txt` before `rebuild.py`.

```bash
python -m pip install -r requirements-neural.txt
python sources.py corpora
python smoke.py --model small
python controller.py --model-dir small --prompt "The role of memory in language is" --steps 12
python rebuild.py --model small --corpora corpora
python new_data.py --model small --corpora corpora --out fresh
python larger.py --model large --corpora corpora --out fresh
```

The manifest uses one-based transition numbers. Transition i predicts token i under zero-based token indexing. Preserve the headers and line breaks. The source loader checks the digest of each token window. A public edition can change over time. The saved scores allow replay even when an edition has changed.

The rebuild compares fresh neural outputs with the archived score arrays and writes `rebuilt/`. Limit the run by appending, for example, `--phase evaluation --source wiki --arm bounded`. The archived readout check is recorded in `results/readout_check.txt`. The fresh excerpt scores in `fresh/` can replace the matching files under `experiments/` in a working copy. Rerun `bash run_extension.sh` to analyse them.

## Optional CPU timing

The supplied timing trace contains 64 paired, teacher-forced steps, which the default scripts summarise without timing the local machine. To record a fresh trace, use Linux x86-64, a CPU with AVX512F, AVX512BW and F16C, and an empty cache directory.

```bash
python latency.py --model small --corpora corpora --n 64 --cache local-cache --output local_timing.csv
```

The run includes projection, decoder layers, cache updates, readout, retrieval, mixing and observation. It excludes prefill, tokenisation and compilation. To analyse the new trace, copy it to `results/timing.csv` in a working copy and run `bash run_extension.sh`. The audit compares each timed position with the corresponding batched development score.
