#!/bin/bash
# Tables (CSV + Markdown), figures (PDF + PNG) and the check against the numbers printed in the paper.
#   report/make_all.sh [data dir, default report/data]        -> report/out/
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DATA="${1:-$HERE/data}"
python "$HERE/make_tables.py" --data "$DATA"
python "$HERE/make_figures.py" --data "$DATA"
python "$HERE/check_paper_numbers.py" --data "$DATA"
