#!/bin/bash
# Copy the code, configs, data and MiniZinc bundle (not results, not the venv) to manneback, where every
# experiment (v2 harness and v3) is re-run from scratch. Run on the Lucia login node (file transfer only).
set -euo pipefail
SRC=<scratch>/op-rec-cp
DST=manneback:<scratch>/op-rec-cp
ssh manneback "mkdir -p <scratch>/op-rec-cp"
rsync -a --info=stats1 --exclude .venv --exclude 'results*' --exclude logs --exclude smoke_tmp --exclude '__pycache__' \
      --exclude codeandresult.zip "$SRC/oprec-harness" "$DST/"
rsync -a --info=stats1 --exclude 'results*' --exclude logs --exclude '__pycache__' "$SRC/oprec-v3" "$DST/"
rsync -a "$SRC/review.txt" "$SRC/specs (1).md" "$DST/"
ssh manneback "mkdir -p <scratch>/op-rec-cp/oprec-harness/logs <scratch>/op-rec-cp/oprec-v3/logs"
