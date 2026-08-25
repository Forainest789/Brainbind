#!/usr/bin/env bash
# Sequential launcher for v1 CineBrain S4AE-vs-Transformer matched-size ablations.
#
# The S4 configs are intended to pair with the existing Transformer v1 configs:
#   eeg_s4matched_*   vs v1_infonce_cinebrain_eeg_*
#   fmri_s4matched_*  vs v1_infonce_cinebrain_fmri_*
#   jdual_s4matched_* vs v1_infonce_cinebrain_jdual_* / both_* as dual-modality references

set -euo pipefail

EXPS=(
  v1_infonce_cinebrain_eeg_s4matched_omni
  v1_infonce_cinebrain_fmri_s4matched_omni
  v1_infonce_cinebrain_jdual_s4matched_omni
  v1_infonce_cinebrain_eeg_s4matched_imagebind
  v1_infonce_cinebrain_fmri_s4matched_imagebind
  v1_infonce_cinebrain_jdual_s4matched_imagebind
)

SEEDS=(${SEEDS:-42 123 456 789 999})
NUM_PROCESSES="${NUM_PROCESSES:-2}"
MIXED_PRECISION="${MIXED_PRECISION:-fp16}"
MAX_EPOCHS="${MAX_EPOCHS:-50}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-}"
TEST_BATCH_SIZE="${TEST_BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"
WANDB_MODE="${WANDB_MODE:-online}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
DRY_RUN="${DRY_RUN:-0}"

export WANDB_MODE CUDA_VISIBLE_DEVICES

mkdir -p logs/v1_s4matched_cinebrain

for exp in "${EXPS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    out="outputs/v1/${exp}_seed${seed}"
    log="logs/v1_s4matched_cinebrain/${exp}_seed${seed}.log"
    batch_override=()
    if [[ -n "${TRAIN_BATCH_SIZE}" ]]; then
      batch_override=(data.batch_size="${TRAIN_BATCH_SIZE}")
    fi

    echo "============================================================"
    echo "TRAIN ${exp} seed=${seed}"
    echo "OUT   ${out}"
    echo "LOG   ${log}"
    echo "============================================================"

    train_cmd=(
      accelerate launch
      --main_process_port=0
      --num_processes="${NUM_PROCESSES}"
      --mixed_precision="${MIXED_PRECISION}"
      tools/train.py
      experiment="${exp}"
      seed="${seed}"
      trainer.max_epochs="${MAX_EPOCHS}"
      data.num_workers="${NUM_WORKERS}"
      data.persistent_workers=false
      trainer.check_val_every_n_epoch=1
      model.contrastive_loss.gather_distributed=false
      paths.output_dir="${out}"
      test=false
      "${batch_override[@]}"
    )

    if [[ "${DRY_RUN}" == "1" ]]; then
      printf 'DRY RUN train: %q ' "${train_cmd[@]}"
      printf '\n'
    else
      "${train_cmd[@]}" 2>&1 | tee "${log}"
    fi

    echo "============================================================"
    echo "TEST ${exp} seed=${seed}"
    echo "============================================================"

    test_cmd=(
      python tools/test.py
      experiment="${exp}"
      seed="${seed}"
      ckpt_path="${out}/checkpoints/best_val_recall.pt"
      paths.output_dir="${out}"
      data.batch_size="${TEST_BATCH_SIZE}"
      data.num_workers=2
      data.persistent_workers=false
      '+recall_ks=[1,5,10,20]'
    )

    if [[ "${DRY_RUN}" == "1" ]]; then
      printf 'DRY RUN test: CUDA_VISIBLE_DEVICES=0 '
      printf '%q ' "${test_cmd[@]}"
      printf '\n'
    else
      CUDA_VISIBLE_DEVICES=0 "${test_cmd[@]}" 2>&1 | tee -a "${log}"
    fi
  done
done
