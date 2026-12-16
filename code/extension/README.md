# DCSM replays from stored conditional probabilities

Run the following commands from this directory. The scripts use Python 3.11 or later. The dependency pins match the tested environment.

```bash
python -m pip install -r requirements.txt
python test_grid.py
python replay.py --main ../main --output replay_results
```

The `--main` directory must contain `data/qa/q00.json` through `q31.json`, matching files under `data/alternate/`, and the two files `data/neural.npz` and `data/trigram.npz`. Only the target digest is read from the trigram file. The replay runs offline, without a model checkpoint or GPU. An existing output directory can be reused. Files with the names below will be replaced.

## Analyses

The teacher-forced evaluation uses the measured log probabilities of 180 targets, including answer end markers, for 32 SQuAD questions. The decoding analysis aggregates exact-match and F1 scores from archived greedy traces. The separate `main/qa_check.py` script can rescore the generations against the source annotations. The assignment replays change which passage score is used for each question and keep the question order fixed. They share the original targets and produce no new greedy generations.

The bias experiment uses 32,768 measured scores from 64 successive, non-overlapping model contexts of 512 targets. The controller retains its state across context resets unless a suffix experiment specifies a new start.

| Output | Contents |
| --- | --- |
| `table1.csv` | Initial assignment. Two half-stream gains, token drawdown, exact matches by half and aggregate F1 in per cent. |
| `table2.csv` | Medians and numbers of budget breaches over the 32 cyclic assignments. |
| `llm_tracking.csv` | All seven methods at each start, including the switching proposal. |
| `qa_grid.csv` | Direct proposal under fully aligned, fully shifted and 32 partial alignments. |
| `qa.pdf` | Token drawdown and paired benefit of switching for the 32 starts. |
| `table6.csv` | Output-bias comparison at four strengths. |
| `llm_grid.csv` | Monitoring schedules for bias strengths 0.125, 0.25, 0.5 and 1.0, indexed by columns 1 to 4. |
| `bias_suffixes.csv` | Sensitivity to resetting the controller at each of the 64 block starts, with bias strength 0.25. |

The archive uses `Guard` for the greedy token-level DCSM decoder. In the replay files, `L(A)` means the equal-prior Bayesian mixture of the reference P and proposal A. `DCSM(A)` registers a peak after each token and `G(A)` registers a peak only at a completed answer. Both update the relative likelihood after **every** observed token. Proposal Q uses a passage. Proposal T mixes P and Q, with switch probability 1/31 between consecutive answers. Its initial weights are equal.

## Units and checks

Input scores are natural logarithms. Gains and losses in the CSVs are in bits. Each trajectory begins with gain zero. The initial prefix budget is one bit and the drawdown budget is six bits. Counts treat a difference of at most 1e-8 bits above the threshold as rounding error.

- `gain` is the final cumulative gain over P. `prefix` is the largest loss from time zero.
- `token_dd` allows any two ordered token positions.
- `answer_dd` restricts both positions to time zero or completed answers. `checkpoint_dd` uses the corresponding restrictions for a fixed spacing.
- `origin_dd` allows a decline from time zero or a completed answer to **any** later token. This includes a partially completed answer.

`dcsm_grid.py` compares each grid trajectory at the protected endpoints with a second run on block likelihood ratios. The tracker is independently checked by a probability-space forward pass over completed answers. `check_results.py` compares the replayed estimates with the manuscript at the reported precision. These reference values play no role in the calculation. `test_grid.py` checks the two-token counterexample, posterior updates, numerical recovery, input validation and 44,613 prefixes across 1,000 random grids against a 130-digit decimal implementation.

The seven CSVs and vector plot in `results/` are the reference run. Plot file hashes may vary with the installed rendering libraries.
