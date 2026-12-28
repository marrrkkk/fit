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
python scripts/train.py >results/training.txt
python scripts/baselines.py
python scripts/train_speed.py >results/size.txt
python -m unittest discover -s tests
python scripts/benchmark.py
python scripts/benchmark.py --speed
python scripts/guided.py
python scripts/stability.py
python scripts/summary.py >results/summary.txt
