#!/usr/bin/env bash
# ============================================================================
#  run_cinebrain_loso.sh
#
#  CineBrain leave-one-subject-out (LOSO) training launcher.
#
#  Purpose:
#    Stress-test whether the CineBrain V1 alignment survives held-out-subject
#    generalization. This is a subject-generalization control, not an
#    episode/stimulus-heldout leakage test.
#
#  Examples:
#    # Inspect the full command matrix without running.
#    bash scripts/run_cinebrain_loso.sh --dry-run
#
#    # Run the most important single LOSO cell first.
#    LOSO_EXPERIMENTS="v1_infonce_cinebrain_fmri_omni" \
#    LOSO_SUBJECTS="sub-0001" \
#    SEEDS="42" \
#    bash scripts/run_cinebrain_loso.sh
#
#    # Resume/skip completed jobs.
#    CUDA_VISIBLE_DEVICES="0,1" bash scripts/run_cinebrain_loso.sh --skip-completed
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

: "${CUDA_VISIBLE_DEVICES:=0,1}"
: "${NUM_PROCESSES:=2}"
: "${MIXED_PRECISION:=bf16}"
: "${CINEBRAIN_DIR:=${PROJECT_ROOT}/datasets/CineBrain}"
: "${OUTPUT_ROOT:=${PROJECT_ROOT}/outputs/v1_loso}"
: "${LOG_ROOT:=${PROJECT_ROOT}/logs/cinebrain_loso}"
: "${SEEDS:=42 123 456 789 999}"
: "${LOSO_SUBJECTS:=sub-0001 sub-0002 sub-0003 sub-0004 sub-0005 sub-0006}"
: "${LOSO_VAL_RATIO:=0.2}"
: "${MAX_EPOCHS:=30}"
: "${BATCH_SIZE:=8}"
: "${NUM_WORKERS:=4}"
: "${TEST_BATCH_SIZE:=8}"
: "${TEST_NUM_WORKERS:=2}"

# Default to the core Omni matrix. Override LOSO_EXPERIMENTS to add ImageBind
# or to run only one high-priority cell.
: "${LOSO_EXPERIMENTS:=\
v1_infonce_cinebrain_eeg_omni \
v1_infonce_cinebrain_fmri_omni \
v1_infonce_cinebrain_both_omni \
v1_infonce_cinebrain_jdual_omni}"

DRY_RUN=false
SKIP_COMPLETED=false
TRAIN_ONLY=false
EVAL_ONLY=false

usage() {
    cat <<EOF
Usage: bash $0 [options]

Options:
  --dry-run            Print commands without executing.
  --skip-completed     Skip jobs with an existing test_results.json.
  --train-only         Train only; do not run tools/test.py after training.
  --eval-only          Evaluate existing checkpoints only.
  --help

Environment:
  CUDA_VISIBLE_DEVICES  Default: "0,1"
  NUM_PROCESSES         Default: 2
  MIXED_PRECISION       Default: bf16
  CINEBRAIN_DIR         Default: \${PROJECT_ROOT}/datasets/CineBrain
  OUTPUT_ROOT           Default: \${PROJECT_ROOT}/outputs/v1_loso
  LOG_ROOT              Default: \${PROJECT_ROOT}/logs/cinebrain_loso
  SEEDS                 Default: "42 123 456 789 999"
  LOSO_SUBJECTS         Default: "sub-0001 ... sub-0006"
  LOSO_EXPERIMENTS      Default: Omni EEG/fMRI/Both/J-Dual
  MAX_EPOCHS            Default: 30
  BATCH_SIZE            Default: 8
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY_RUN=true; shift ;;
        --skip-completed) SKIP_COMPLETED=true; shift ;;
        --train-only) TRAIN_ONLY=true; shift ;;
        --eval-only) EVAL_ONLY=true; shift ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown arg: $1" >&2; usage; exit 2 ;;
    esac
done

if ${TRAIN_ONLY} && ${EVAL_ONLY}; then
    echo "Cannot combine --train-only and --eval-only" >&2
    exit 2
fi

cd "${PROJECT_ROOT}"
mkdir -p "${OUTPUT_ROOT}" "${LOG_ROOT}"

export PROJECT_ROOT CUDA_VISIBLE_DEVICES

timestamp="$(date +%Y%m%d_%H%M%S)"
log_dir="${LOG_ROOT}/${timestamp}"
mkdir -p "${log_dir}"

OMNI_ROOT="${CINEBRAIN_DIR}/processd_data"
OMNI_CACHE="${CINEBRAIN_DIR}/cache_loso_omni"

if [[ -d "${CINEBRAIN_DIR}/processd_data_ib" ]]; then
    IB_ROOT="${CINEBRAIN_DIR}/processd_data_ib"
elif [[ -d "${CINEBRAIN_DIR}/processd_cog" ]]; then
    IB_ROOT="${CINEBRAIN_DIR}/processd_cog"
else
    IB_ROOT="${CINEBRAIN_DIR}/processd_data_ib"
fi
IB_CACHE="${CINEBRAIN_DIR}/cache_loso_imagebind"

echo "======================================================================"
echo "CineBrain LOSO launcher"
echo "PROJECT_ROOT        : ${PROJECT_ROOT}"
echo "CINEBRAIN_DIR       : ${CINEBRAIN_DIR}"
echo "OUTPUT_ROOT         : ${OUTPUT_ROOT}"
echo "LOG_DIR             : ${log_dir}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "NUM_PROCESSES       : ${NUM_PROCESSES}"
echo "MIXED_PRECISION     : ${MIXED_PRECISION}"
echo "SEEDS               : ${SEEDS}"
echo "LOSO_SUBJECTS       : ${LOSO_SUBJECTS}"
echo "LOSO_EXPERIMENTS    : ${LOSO_EXPERIMENTS}"
echo "DRY_RUN             : ${DRY_RUN}"
echo "SKIP_COMPLETED      : ${SKIP_COMPLETED}"
echo "======================================================================"

run_cmd() {
    if ${DRY_RUN}; then
        printf 'DRY RUN:'
        printf ' %q' "$@"
        printf '\n'
    else
        "$@"
    fi
}

feature_overrides() {
    local exp="$1"
    if [[ "${exp}" == *imagebind ]]; then
        printf '%s\n' \
            "embed_dim=1024" \
            "data.root1=${IB_ROOT}" \
            "data.cache_dir=${IB_CACHE}"
    else
        printf '%s\n' \
            "embed_dim=2048" \
            "data.root1=${OMNI_ROOT}" \
            "data.cache_dir=${OMNI_CACHE}"
    fi
}

ckpt_for_eval() {
    local out="$1"
    if [[ -f "${out}/checkpoints/best_val_recall.pt" ]]; then
        printf '%s' "${out}/checkpoints/best_val_recall.pt"
    elif [[ -f "${out}/checkpoints/best_model.pt" ]]; then
        printf '%s' "${out}/checkpoints/best_model.pt"
    else
        printf ''
    fi
}

completed_run() {
    local out="$1"
    [[ -f "${out}/test_results.json" || -f "${out}/retest_labelaware/test_results.json" ]]
}

common_train_overrides=(
    "trainer.max_epochs=${MAX_EPOCHS}"
    "data.batch_size=${BATCH_SIZE}"
    "data.num_workers=${NUM_WORKERS}"
    "data.persistent_workers=false"
    "data.split_mode=loso"
    "+data.loso_val_ratio=${LOSO_VAL_RATIO}"
    "trainer.check_val_every_n_epoch=1"
    "test=false"
)

test_overrides=(
    "data.batch_size=${TEST_BATCH_SIZE}"
    "data.num_workers=${TEST_NUM_WORKERS}"
    "data.persistent_workers=false"
    "+recall_ks=[1,5,10,20]"
)

run_one() {
    local exp="$1" subject="$2" seed="$3"
    local out="${OUTPUT_ROOT}/${exp}_loso_${subject}_seed${seed}"
    local log="${log_dir}/${exp}_loso_${subject}_seed${seed}.log"
    local retest_out="${out}/retest_labelaware"
    local feat_ov=()
    mapfile -t feat_ov < <(feature_overrides "${exp}")

    if ${SKIP_COMPLETED} && completed_run "${out}"; then
        echo "[skip] ${exp} heldout=${subject} seed=${seed}"
        return 0
    fi

    if ! ${EVAL_ONLY}; then
        train_cmd=(
            accelerate launch
            --main_process_port=0
            --num_processes="${NUM_PROCESSES}"
            --mixed_precision="${MIXED_PRECISION}"
            tools/train.py
            "experiment=${exp}"
            "seed=${seed}"
            "paths.output_dir=${out}"
            "+data.test_subject=${subject}"
            "${common_train_overrides[@]}"
            "${feat_ov[@]}"
        )

        echo "[train] ${exp} heldout=${subject} seed=${seed}"
        echo "  out: ${out}"
        echo "  log: ${log}"
        if ${DRY_RUN}; then
            run_cmd "${train_cmd[@]}"
        else
            "${train_cmd[@]}" 2>&1 | tee "${log}"
        fi
    fi

    if ${TRAIN_ONLY}; then
        return 0
    fi

    local ckpt
    ckpt="$(ckpt_for_eval "${out}")"
    if [[ -z "${ckpt}" ]]; then
        if ${DRY_RUN}; then
            ckpt="${out}/checkpoints/best_val_recall.pt"
        else
        echo "[eval skip] no checkpoint found for ${out}" >&2
        return 0
        fi
    fi

    eval_cmd=(
        python tools/test.py
        "experiment=${exp}"
        "seed=${seed}"
        "ckpt_path=${ckpt}"
        "paths.output_dir=${retest_out}"
        "+data.test_subject=${subject}"
        "data.split_mode=loso"
        "+data.loso_val_ratio=${LOSO_VAL_RATIO}"
        "${feat_ov[@]}"
        "${test_overrides[@]}"
    )

    echo "[eval] ${exp} heldout=${subject} seed=${seed}"
    echo "  ckpt: ${ckpt}"
    echo "  out : ${retest_out}"
    if ${DRY_RUN}; then
        run_cmd "${eval_cmd[@]}"
    else
        "${eval_cmd[@]}" 2>&1 | tee -a "${log}"
    fi
}

for exp in ${LOSO_EXPERIMENTS}; do
    for subject in ${LOSO_SUBJECTS}; do
        for seed in ${SEEDS}; do
            run_one "${exp}" "${subject}" "${seed}"
        done
    done
done

echo "======================================================================"
echo "LOSO launcher finished."
echo "Outputs: ${OUTPUT_ROOT}"
echo "Logs   : ${log_dir}"
echo "======================================================================"
