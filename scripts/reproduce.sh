#!/bin/sh
set -eu
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p .cache results models
g++ -O3 -fPIC -shared scripts/metric.cpp -o .cache/metric.so
python scripts/data.py
if [ "${REGENERATE:-0}" = 1 ]; then
    python scripts/labels.py train
    python scripts/labels.py test
fi
python scripts/expand.py
python scripts/retrain.py >results/retrain.txt
python -m unittest discover -s tests
python scripts/unseen.py
python scripts/holdout_summary.py --unseen >results/unseen.txt
python scripts/unseen.py --followup
python scripts/holdout_summary.py --followup >results/followup.txt
python scripts/unseen.py --terminal
python scripts/holdout_summary.py --terminal >results/terminal.txt
python scripts/check_dark.py >results/dark.txt
