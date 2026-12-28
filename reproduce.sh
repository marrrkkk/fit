#!/bin/sh
set -eu
# Set REGENERATE=1 to recreate OCR labels instead of using cached ones.
if [ "${REGENERATE:-0}" = 1 ]; then
    python generate.py 0 2400
    python generate.py 2400 3600
fi
python prepare.py 0 2400
python prepare.py 2400 3600
python train.py
python -m unittest test_fit
python evaluate.py
python latency.py
