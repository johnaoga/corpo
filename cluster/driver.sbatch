#!/bin/bash
# Driver: build the data / operator caches, plan the waves (run -> truth + MiniZinc -> finish) and submit them.
# Python runs only inside this job (no compute on the login node). Submit with cluster/submit_paper.sh.
#SBATCH -J oprec_driver
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh
SELECT=${SELECT:---all}                  # e.g. --item "Figure 9"   |  --config B_domain_ml1m   | --all
PART=${PARTITION:-batch}; CPUS=${CPUS:-4}; WORKERS=${WORKERS:-8}; TARGET=${TARGET_MIN:-60}; SLOW=${SLOW:-1.5}
EXTRA_SBATCH=${EXTRA_SBATCH:-}           # e.g. --account=myproject --qos=normal
W=waves/$(date +%Y%m%d_%H%M%S); mkdir -p waves logs
PLAN="--partition $PART --cpus $CPUS --workers $WORKERS --target-min $TARGET --slow $SLOW --min-limit 20 \
      --ds-factor {\"goodreads-comics\":1.5,\"ml-10m\":1.5}"
cfgs() { eval python experiments/paper_runs.py configs "$SELECT" --truth "$1"; }
RUN=$(cfgs run); FULL=$(cfgs full); PESS=$(cfgs pess); MZN=$(cfgs mzn)
echo "run: $RUN"; echo "truth full: $FULL"; echo "truth pessimistic: $PESS"; echo "mzn: $MZN"
echo "=== $(date +%T) prepare caches (download, split, operators)"
[ "${FETCH:-1}" = 1 ] && [ -n "$MZN$RUN" ] && { bash scripts/fetch_data.sh > logs/fetch_data.log 2>&1 || true; }   # FETCH=0: data already there
for c in $RUN $MZN; do oprec prepare --config $c < /dev/null 2>&1 | grep -v " INFO " | tail -2; done
submit() {  # plan.py output file -> job ids
  local ids=""; [ -f "$1.sh" ] || return 0
  while read -r cmd; do ids="$ids:$(eval "$cmd" | tail -1)"; done < <(grep '^sbatch' "$1.sh" | sed "s|^sbatch|sbatch $EXTRA_SBATCH|")
  echo "$ids"
}
RUNIDS=""
if [ -n "$RUN" ]; then
  python cluster/plan.py --configs $RUN --kind run --out $W/run $PLAN
  RUNIDS=$(submit $W/run)
fi
DEP=${RUNIDS:+--sbatch-extra=--dependency=afterany$RUNIDS}
IDS2=""
[ -n "$FULL" ] && python cluster/plan.py --configs $FULL --kind truth --extra "--pessimistic --domains --elicit" --cost-mult 3 \
                    --out $W/truth $PLAN $DEP && IDS2="$IDS2$(submit $W/truth)"
[ -n "$PESS" ] && python cluster/plan.py --configs $PESS --kind truth --extra "--pessimistic" --cost-mult 3 \
                    --out $W/truthp $PLAN $DEP && IDS2="$IDS2$(submit $W/truthp)"
[ -n "$MZN" ] && python cluster/plan.py --configs $MZN --kind mzn --out $W/mzn $PLAN && IDS2="$IDS2$(submit $W/mzn)"
echo "run arrays: $RUNIDS   truth/mzn arrays: $IDS2"
ALL="$RUNIDS$IDS2"
FIN=$(sbatch --parsable -J oprec_finish -p $PART -c 4 --mem=48G -t 04:00:00 $EXTRA_SBATCH \
      ${ALL:+--dependency=afterany$ALL} -o logs/%x_%j.out --export=ALL,SELECT="$SELECT" cluster/finish.sbatch)
echo "finish job: $FIN"
