#!/usr/bin/env bash
# Run the experiments in order, each writing to logs/<name>.log, and stop at the first failure.
#
# Usage: ./run_all.sh [--resume] [name ...]
#   name       run only these experiments, for example: ./run_all.sh train_gru compare_decoding
#   --resume   skip the experiments that already finished (marked in logs/done/)
#
# PYTHON selects the interpreter (default python3).

set -u

EXPERIMENTS=(train_linear train_mlp mlp_hyperparameters mlp_inductive_bias train_cnn
             caption_statistics train_gru compare_encoders compare_decoding
             train_transformer pretrained_encoder)   # each reads the results of the ones before it
PYTHON="${PYTHON:-python3}"
RESUME=0
SELECTED=()

cd "$(dirname "$0")"

for arg in "$@"; do
    if [ "$arg" = "--resume" ]; then
        RESUME=1
    elif [[ " ${EXPERIMENTS[*]} " == *" $arg "* ]]; then
        SELECTED+=("$arg")
    else
        echo "unknown option or experiment: $arg"; exit 2
    fi
done
if [ "${#SELECTED[@]}" -gt 0 ]; then
    EXPERIMENTS=("${SELECTED[@]}")
fi

log() { echo "$(date '+%F %T')  $*"; }

mkdir -p logs/done
if [ "$RESUME" -eq 0 ]; then
    for name in "${EXPERIMENTS[@]}"; do
        rm -f "logs/done/$name"   # a fresh run counts none of these experiments as finished
    done
fi

for name in "${EXPERIMENTS[@]}"; do
    if [ -e "logs/done/$name" ]; then
        log "skip   $name"
        continue
    fi

    log "start  $name"
    start=$(date +%s)
    if ! "$PYTHON" -u -m "experiments.$name" > "logs/$name.log" 2>&1; then   # -u: the log fills line by line
        log "FAILED $name, last lines of logs/$name.log:"
        tail -n 20 "logs/$name.log"
        exit 1
    fi
    touch "logs/done/$name"
    log "done   $name, $(( $(date +%s) - start )) s"
done

log "all experiments finished"
