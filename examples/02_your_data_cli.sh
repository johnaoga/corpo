#!/bin/bash
# The same with the command line (`oprec recommend`); every option of the configuration is available via --set.
set -euo pipefail
cd "$(dirname "$0")"
D=data/synthetic
mkdir -p work
oprec recommend --ratings $D/ratings.csv --items $D/items.csv --operator cf --semantics point -N 10 -M 50 \
      --users u0000 u0001 u0002 --out work/slates_point.csv --info-out work/info_point.csv
oprec recommend --ratings $D/ratings.csv --items $D/items.csv --operator ease --semantics robust --delta 1 \
      --users u0000 u0001 u0002 --set diversity=false cat_upper_frac=0.3 time_limit_s=5 --out work/slates_robust.csv
head -12 work/slates_point.csv
cat work/info_point.csv
