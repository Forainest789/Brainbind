#!/usr/bin/env bash
set -euo pipefail

# BrainBind EEG/fMRI -> Omni retrieval -> JSON prompt comparison -> Wan T2V video.
#
# Defaults run in metadata-only mode.  Set GENERATE_VIDEOS=1 after Wan
# diffusers weights/dependencies are installed.  The default model is the
# smaller Wan2.1 1.3B T2V checkpoint; override WAN_MODEL_ID for larger models.
#
# Examples:
#   MODALITY=fmri SEED=42 bash scripts/run_brain_omni_to_wan_video.sh
#   MODALITY=eeg  SEED=42 GENERATE_VIDEOS=1 NUM_GENERATE=2 bash scripts/run_brain_omni_to_wan_video.sh

ROOT_DIR="${ROOT_DIR:-$(pwd)}"
MODALITY="${MODALITY:-fmri}"   # fmri | eeg | both | jdual
SEED="${SEED:-42}"
MAX_SAMPLES="${MAX_SAMPLES:-16}"
TOP_K="${TOP_K:-5}"
GENERATE_VIDEOS="${GENERATE_VIDEOS:-0}"
NUM_GENERATE="${NUM_GENERATE:-4}"

DATA_ROOT="${DATA_ROOT:-${CINEBRAIN_DIR:-datasets/CineBrain}/processd_data}"
CACHE_DIR="${CACHE_DIR:-outputs/cache/brain_omni_wan}"
WAN_MODEL_ID="${WAN_MODEL_ID:-Wan-AI/Wan2.1-T2V-1.3B-Diffusers}"
WAN_PIPELINE_CLASS="${WAN_PIPELINE_CLASS:-DiffusionPipeline}"

case "${MODALITY}" in
  fmri)
    EXPERIMENT="v1_infonce_cinebrain_fmri_omni"
    CKPT="${CKPT:-outputs/v1/v1_infonce_cinebrain_fmri_omni_seed${SEED}/checkpoints/best_val_recall.pt}"
    BATCH_SIZE="${BATCH_SIZE:-8}"
    ;;
  eeg)
    EXPERIMENT="v1_infonce_cinebrain_eeg_omni"
    CKPT="${CKPT:-outputs/v1/v1_infonce_cinebrain_eeg_omni_seed${SEED}/checkpoints/best_val_recall.pt}"
    BATCH_SIZE="${BATCH_SIZE:-16}"
    ;;
  both)
    EXPERIMENT="v1_infonce_cinebrain_both_omni"
    CKPT="${CKPT:-outputs/v1/v1_infonce_cinebrain_both_omni_seed${SEED}/checkpoints/best_val_recall.pt}"
    BATCH_SIZE="${BATCH_SIZE:-8}"
    ;;
  jdual)
    EXPERIMENT="v1_infonce_cinebrain_jdual_omni"
    CKPT="${CKPT:-outputs/v1/v1_infonce_cinebrain_jdual_omni_seed${SEED}/checkpoints/best_val_recall.pt}"
    BATCH_SIZE="${BATCH_SIZE:-8}"
    ;;
  *)
    echo "Unknown MODALITY=${MODALITY}; expected fmri|eeg|both|jdual" >&2
    exit 2
    ;;
esac

OUT_DIR="${OUT_DIR:-outputs/qualitative/brain_omni_wan_${MODALITY}_seed${SEED}}"
LOG_DIR="${LOG_DIR:-logs/brain_omni_wan}"
mkdir -p "${OUT_DIR}" "${LOG_DIR}"

GEN_FLAG="false"
if [[ "${GENERATE_VIDEOS}" == "1" || "${GENERATE_VIDEOS}" == "true" ]]; then
  GEN_FLAG="true"
fi

echo "======================================================================"
echo "BrainBind -> Omni -> Wan T2V qualitative pipeline"
echo "  modality       : ${MODALITY}"
echo "  experiment     : ${EXPERIMENT}"
echo "  checkpoint     : ${CKPT}"
echo "  data root      : ${DATA_ROOT}"
echo "  output         : ${OUT_DIR}"
echo "  generate videos: ${GEN_FLAG}"
echo "======================================================================"

python tools/brain_omni_to_wan_video.py \
  "experiment=${EXPERIMENT}" \
  "seed=${SEED}" \
  "ckpt_path=${CKPT}" \
  "+output_dir=${OUT_DIR}" \
  "+segment_json_root=${DATA_ROOT}" \
  "data.root1=${DATA_ROOT}" \
  "data.cache_dir=${CACHE_DIR}" \
  "data.batch_size=${BATCH_SIZE}" \
  "data.num_workers=${NUM_WORKERS:-2}" \
  "data.persistent_workers=false" \
  "+max_samples=${MAX_SAMPLES}" \
  "+top_k=${TOP_K}" \
  "+generate_videos=${GEN_FLAG}" \
  "+num_generate=${NUM_GENERATE}" \
  "+wan_model_id=${WAN_MODEL_ID}" \
  "+wan_pipeline_class=${WAN_PIPELINE_CLASS}" \
  "+num_inference_steps=${NUM_INFERENCE_STEPS:-30}" \
  "+guidance_scale=${GUIDANCE_SCALE:-5.0}" \
  "+height=${HEIGHT:-480}" \
  "+width=${WIDTH:-832}" \
  "+num_frames=${NUM_FRAMES:-81}" \
  "+fps=${FPS:-16}" \
  2>&1 | tee "${LOG_DIR}/${MODALITY}_seed${SEED}_$(date +%Y%m%d_%H%M%S).log"

echo "Done. Metadata:"
echo "  ${OUT_DIR}/brain_omni_to_wan_metadata.json"
echo "Prompts:"
echo "  ${OUT_DIR}/wan_prompts.jsonl"
