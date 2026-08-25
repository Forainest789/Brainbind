#!/usr/bin/env bash
# ============================================================================
#  run_episode_chance.sh
#
#  Compute the label-aware chance floor + random-brain control on the
#  EPISODE-DISJOINT CineBrain test split (rebuttal C4 / reviewer uE68-W1).
#
#  Why this exists: tools/eval_chance_baseline.py already computes both the
#  analytic label-aware chance floor and the empirical random-brain control,
#  but its default data config is the RANDOM split (floor 0.026%). This wrapper
#  just points it at data=cinebrain_episode so the floor matches the episode-
#  disjoint 6,480-pair test pool used for the rebuttal retrieval table.
#
#  The floor depends only on the test-set label distribution, so it is the same
#  for every modality/anchor -> one Omni run is enough. Add the ImageBind block
#  only if you also want its random-brain control (floor is identical).
#
#  No trained checkpoint is needed for the floor or the random-brain control.
#
#  Output: <OUTPUT_DIR>/chance_baseline.json. The two fields to read are:
#    results.label_aware_theoretical_chance   -> the exact floor (mean_recall@K)
#    results.label_aware_random_brain_embedding -> empirical random-brain control
#
#  Examples:
#    bash scripts/run_episode_chance.sh --dry-run
#    CUDA_VISIBLE_DEVICES=0 bash scripts/run_episode_chance.sh
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

: "${CUDA_VISIBLE_DEVICES:=0}"
: "${CINEBRAIN_DIR:=${PROJECT_ROOT}/datasets/CineBrain}"
: "${OUTPUT_DIR:=${PROJECT_ROOT}/outputs/baselines/cinebrain_episode_omni}"
: "${CHANCE_SEED:=42}"

OMNI_ROOT="${CINEBRAIN_DIR}/processd_data"
OMNI_CACHE="${CINEBRAIN_DIR}/cache"

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

cd "${PROJECT_ROOT}"
export CUDA_VISIBLE_DEVICES

cmd=(
    python tools/eval_chance_baseline.py
    data=cinebrain_episode                 # <-- the only real change vs the random-split floor
    "data.root1=${OMNI_ROOT}"
    "data.cache_dir=${OMNI_CACHE}"
    "data.num_workers=2"
    "data.persistent_workers=false"
    embed_dim=2048
    "seed=${CHANCE_SEED}"
    "+recall_ks=[1,5,10,20]"
    "+ndcg_ks=[10]"
    "+output_dir=${OUTPUT_DIR}"
)

echo "== episode-disjoint chance baseline =="
echo "CINEBRAIN_DIR : ${CINEBRAIN_DIR}"
echo "OUTPUT_DIR    : ${OUTPUT_DIR}"
printf 'cmd:'; printf ' %q' "${cmd[@]}"; printf '\n'

if ${DRY_RUN}; then
    exit 0
fi

mkdir -p "${OUTPUT_DIR}"
"${cmd[@]}"

echo "Done -> ${OUTPUT_DIR}/chance_baseline.json"
echo "Send me results.label_aware_theoretical_chance and results.label_aware_random_brain_embedding."
