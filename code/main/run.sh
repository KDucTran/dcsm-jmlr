#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python verify.py
python test_online.py
python evaluate.py
python branch.py
python paired_qa.py
python plots.py ../figures
