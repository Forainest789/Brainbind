#!/usr/bin/env bash
# ============================================================================
#  run_eeg_temporal.sh
#
#  EEG temporal-perturbation probe on a trained EEG->Omni checkpoint
#  (reviewers YPkm-W1 / uE68: "little insight into EEG's temporal nature").
#
#  Eval-time only, no retraining. Reports mean R@K under {intact, reverse,
#  roll_half, block_shuffle, within_tr_rev} EEG, plus the drop vs intact.
#
#  Use the RANDOM-split EEG-Omni checkpoint (clearly above chance). On the
#  episode-disjoint split EEG is already at the floor, so the probe is
#  uninformative there.
#
#  Examples:
#    bash scripts/run_eeg_temporal.sh --dry-run
#    CUDA_VISIBLE_DEVICES=0 CKPT=outputs/v1/.../best_val_recall.pt \
#      bash scripts/run_eeg_temporal.sh
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

: "${CUDA_VISIBLE_DEVICES:=0}"
: "${EXP:=v1_infonce_cinebrain_eeg_omni}"
: "${SEED:=42}"
: "${OUTPUT_ROOT:=${PROJECT_ROOT}/outputs/v1}"
: "${OUTPUT_DIR:=${PROJECT_ROOT}/outputs/baselines/eeg_temporal_omni}"

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

# Resolve checkpoint: explicit CKPT wins, else look under the standard run dir.
if [[ -z "${CKPT:-}" ]]; then
    base="${OUTPUT_ROOT}/${EXP}_seed${SEED}/checkpoints"
    if [[ -f "${base}/best_val_recall.pt" ]]; then
        CKPT="${base}/best_val_recall.pt"
    elif [[ -f "${base}/best_model.pt" ]]; then
        CKPT="${base}/best_model.pt"
    elif ${DRY_RUN}; then
        CKPT="${base}/best_val_recall.pt"   # placeholder for preview only
    else
        echo "No checkpoint found under ${base}. Set CKPT=/path/to/ckpt.pt" >&2
        exit 2
    fi
fi

cd "${PROJECT_ROOT}"
export CUDA_VISIBLE_DEVICES

cmd=(
    python tools/eval_eeg_temporal.py
    "experiment=${EXP}"
    "seed=${SEED}"
    "ckpt_path=${CKPT}"
    "data.num_workers=2"
    "data.persistent_workers=false"
    "+recall_ks=[1,5,10,20]"
    "+output_dir=${OUTPUT_DIR}"
)

echo "== EEG temporal-perturbation probe =="
echo "EXP        : ${EXP}"
echo "CKPT       : ${CKPT}"
echo "OUTPUT_DIR : ${OUTPUT_DIR}"
printf 'cmd:'; printf ' %q' "${cmd[@]}"; printf '\n'

if ${DRY_RUN}; then
    exit 0
fi

mkdir -p "${OUTPUT_DIR}"
"${cmd[@]}"

echo "Done -> ${OUTPUT_DIR}/eeg_temporal.json"
echo "Send me results.{reverse,block_shuffle}.drop_recall@K -- large drop = EEG uses temporal order."
