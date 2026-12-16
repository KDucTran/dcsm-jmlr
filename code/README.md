# DCSM experiments

The primary replay uses archived conditional log probabilities. It runs offline after installation and needs no GPU. Start in the `code` directory of a working copy. Commands below assume Bash on Linux and CPython 3.12. Keep assertions enabled because several checks use them. The attention study also requires `g++` with C++17 support.

## Replay the recorded experiments

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r main/requirements.txt
bash main/run.sh
```

The run verifies the likelihood identities and the streaming interface, scores the four domain orders and their continuous concatenation, and evaluates the archived LLM outputs. It rewrites `main/results/` and generates `figures/reversal.pdf` and `figures/tracker.pdf`. The 131,072 targets come from trigram predictors. The quantised 1.7B model scores 32,768 targets in 64 blocks of 512, with a separate 32-question passage experiment.

Run the bounded and full attention comparisons in the same environment.

```bash
python -m pip install -r historical/replication/requirements.txt
bash historical/replication/run.sh
bash historical/replication/run_extension.sh
```

These commands read fitted gate parameters and the original CPU timing trace. They regenerate summaries under `historical/replication/results/` and plots under `historical/figures/`, including `reflow.pdf`. For full gate fitting, new model passes and timing, see [the attention study](historical/README.md).

## Locate the evidence

| Analysis | Inputs, scripts and outputs relative to `main/` |
| --- | --- |
| Bounds, recovery, posterior and drawdown identities | `verify.py`, `evaluate.py` |
| Streaming predictor and tests | `online.py`, `test_online.py` |
| Four starts, continuous run and sensitivity | `data/trigram.npz`, `results/primary.csv`, `results/blocks.csv`, `results/sensitivity.csv` |
| Matched code prefixes | `data/branch.npz`, `results/branches.csv` |
| Frozen output correction | `data/neural.npz`, `results/neural.csv`, `results/neural_starts.csv` |
| Annotated answer scores and changes of order | `data/qa/`, `results/qa_gold.csv`, `results/qa_items.csv`, `results/qa_rotations.csv` |
| Paired passage assignments | `data/alternate/`, `results/qa_pairs.csv`, `results/qa_assignments.csv` |
| Greedy answers, accuracy and likelihood paths | `data/qa/`, `results/generation.csv`, `results/generation_paths.csv` |

Logs in score arrays are in nats. Gains and drawdowns are in bits. Position zero denotes the state before any prediction. A blank breach position indicates no excess above numerical tolerance. A printed value of 6.00 bits can be rounded. The labels `guard` and `Guard` refer to token DCSM.

The five columns in `trigram.npz` correspond to code, English, mathematics, French and the pool. The array `lp` retains history across the four runs. The array `fresh` resets the first two context positions in each run. Branch arrays place the pool before code. The two continuations of a given prefix appear in code and English order. The neural archive uses `scales` to index the columns, with zero denoting the reference.

In the QA records, `P` receives a question and `Q` also receives a passage. The original assignment aligns the first 16 questions and shifts the second 16. The alternate assignment reverses these roles. Indices in the JSON are zero-based. The arrays for annotated answers are separate from the generated responses. The latter include token IDs, strings, metrics and realised likelihood ratios for each decoder. The paired assignments, suffixes and rotations reuse observations.

## Use the token predictor

From the `code` directory, supply normalised log probabilities on one vocabulary. All rows must use the same observed prefix. The prediction is committed before the outcome is observed.

```python
import numpy as np
from main.online import FixedShare, Protected

tracker = FixedShare(2, 1 / 4096)
controller = Protected(B=1, D=6)
p = np.log([0.60, 0.40])
experts = np.log([[0.90, 0.10], [0.20, 0.80]])
q = tracker.predict(experts)
h = controller.predict(p, q)
print(np.exp(h))

y = 1  # revealed after prediction
controller.observe(p[y], q[y])
tracker.observe(experts[:, y])
print(controller.gain_bits)
```

Keep both states across the protected stream. The controller needs just the two realised-token log probabilities per update. When a decoder supplies its own output, the gain measures likelihood on that generated path. Evaluating correctness requires independent target information.

## Rebuild the inputs

The internal long-stream specification is in `main/plan.md`. The archive supplies scores, digests and predictions. Raw corpora and pretrained model checkpoints are external. The download script verifies every source against `main/sources.json`. A changed public edition can fail this check, even after a change to the header alone. Preserve the archived scores for comparisons.

For the count models use a fresh output directory.

```bash
python -m pip install tokenizers==0.21.4
python main/download.py corpus
python main/fit.py corpus fresh
python main/branch.py corpus fresh
python main/compare.py corpus fresh
```

For new LLM scores install the additional dependencies. The recorded CPU runs used `llama-cpp-python` 0.3.16 with `GGML_NATIVE` enabled. A compiler and CMake may be required. Store [the GGUF checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF/tree/2d4a76a30b4af41ecd395c35725ac11688d4cfe4) `smollm2-1.7b-instruct-q4_k_m.gguf` as `model.gguf`. The scripts verify SHA-256 `decd2598bc2c8ed08c19adc3c8fdd461ee19ed5708679d1c54ef54a5a30d4f33`.

```bash
python -m pip install -r main/requirements-neural.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python main/neural.py --model model.gguf --folder corpus --out fresh
python main/qa.py --model model.gguf --folder corpus --out fresh/qa
python main/counterfactual.py --model model.gguf --folder corpus --out fresh/alternate
python main/compare.py corpus fresh --neural
```

The scripts reuse existing blocks and questions on restart. Use a separate output directory for each configuration. The comparison checks source digests and count arrays, recomputes task metrics, and reports neural deviations. Processor kernels and quantisation can alter logits and greedy ties.

To analyse the rebuilt archives, copy the analysis tree and place the new inputs in that copy. The last command also redraws the two plots under `figures/`.

```bash
cp -R main replay
cp fresh/{trigram,branch,neural}.npz replay/data/
cp fresh/qa/q*.json replay/data/qa/
cp fresh/alternate/q*.json replay/data/alternate/
bash replay/run.sh
```

## Optional GPU timing

This protocol requires a CUDA-enabled `llama-cpp-python` build, an NVIDIA device and `nvidia-smi`. Inspect the backend log for the device and number of layers offloaded.

```bash
python main/gpu_timing.py --folder corpus --model model.gguf --out gpu_run 2>gpu_backend.log
```

The optional script times 128 single-token steps after 376 initial tokens and eight warm-up steps on the first 512-target block of each domain. It alternates reference and protected predictions for three repeats, giving 1,536 timings per method including host-side logit conversion. The manuscript reports no GPU measurements.
