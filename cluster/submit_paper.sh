#!/bin/bash
# Reproduce the experiments of the paper on a Slurm cluster (from the repository root):
#   cluster/submit_paper.sh                           # every experiment of the paper (~3,000 CPU-h run + truth eval)
#   cluster/submit_paper.sh --item "Figure 9"         # only what one paper item needs
#   cluster/submit_paper.sh --config B_domain_ml1m    # one config
# Environment: PARTITION (batch), CPUS per task (4), WORKERS per task (8 = logical CPUs of CPUS), TARGET_MIN task
# length (60), SLOW time-limit factor for slow nodes (1.5), EXTRA_SBATCH (e.g. "--account=x"), FETCH=0 to skip the
# download step (scripts/fetch_data.sh).
# Needs cluster/env.sh (see env.sh.example). Datasets: see docs/datasets.md (Yahoo! R3 must be obtained by hand).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f cluster/env.sh ] || { echo "create cluster/env.sh first (cp cluster/env.sh.example cluster/env.sh)"; exit 1; }
mkdir -p logs
SEL="${*:---all}"
printf -v QSEL '%q ' "$@"; [ $# -eq 0 ] && QSEL="--all"
sbatch -p "${PARTITION:-batch}" ${EXTRA_SBATCH:-} --export=ALL,SELECT="$QSEL" cluster/driver.sbatch
echo "driver submitted for: $SEL   (logs/oprec_driver_<id>.out)"
