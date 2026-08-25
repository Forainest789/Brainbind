#!/usr/bin/env bash
set -euo pipefail

# Generate EEG--Omni embedding geometry diagnostics with the same pipeline used
# for the fMRI--Omni / J-Dual--Omni analysis.
#
# Typical use on the A100 server:
#   bash scripts/run_eeg_omni_embedding_diagnostics.sh
#
# Useful overrides:
#   SEED=42 MAX_SAMPLES=3000 bash scripts/run_eeg_omni_embedding_diagnostics.sh
#   RUN_TSNE=0 bash scripts/run_eeg_omni_embedding_diagnostics.sh
#   CKPT=/path/to/best_val_recall.pt bash scripts/run_eeg_omni_embedding_diagnostics.sh

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
SEED="${SEED:-42}"
EXPERIMENT="${EXPERIMENT:-v1_infonce_cinebrain_eeg_omni}"
RUN_NAME="${RUN_NAME:-eeg_omni}"
DISPLAY_NAME="${DISPLAY_NAME:-EEG--Omni}"

DATA_ROOT="${DATA_ROOT:-${CINEBRAIN_DIR:-datasets/CineBrain}/processd_data}"
CACHE_DIR="${CACHE_DIR:-outputs/cache/embedding_geometry_eeg_omni}"
CKPT="${CKPT:-outputs/v1/v1_infonce_cinebrain_eeg_omni_seed${SEED}/checkpoints/best_val_recall.pt}"
if [[ ! -f "${CKPT}" ]]; then
  ALT_CKPT="outputs/v1/v1_infonce_cinebrain_eeg_omni_seed${SEED}/checkpoints/best_model.pt"
  if [[ -f "${ALT_CKPT}" ]]; then
    CKPT="${ALT_CKPT}"
  fi
fi

UMAP_DIR="${UMAP_DIR:-outputs/figures/embedding_geometry_eeg_omni_seed${SEED}}"
TSNE_DIR="${TSNE_DIR:-outputs/figures/embedding_geometry_eeg_omni_tsne_fast_seed${SEED}}"
DENSITY_DIR="${DENSITY_DIR:-outputs/figures/embedding_density_eeg_omni_seed${SEED}}"
PANEL_DIR="${PANEL_DIR:-outputs/figures/embedding_diagnostics_eeg_omni_seed${SEED}}"

EMBED_DIM="${EMBED_DIM:-2048}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-2}"
MAX_SAMPLES="${MAX_SAMPLES:-3000}"
PCA_DIM="${PCA_DIM:-50}"
PERPLEXITY="${PERPLEXITY:-50}"
TSNE_ITER="${TSNE_ITER:-1000}"
UMAP_NEIGHBORS="${UMAP_NEIGHBORS:-30}"
UMAP_MIN_DIST="${UMAP_MIN_DIST:-0.1}"
RANDOM_STATE="${RANDOM_STATE:-42}"
DENSITY_BATCH_SIZE="${DENSITY_BATCH_SIZE:-512}"
RUN_UMAP="${RUN_UMAP:-1}"
RUN_TSNE="${RUN_TSNE:-1}"
RUN_DENSITY="${RUN_DENSITY:-1}"
RUN_PANEL="${RUN_PANEL:-1}"

cd "${PROJECT_ROOT}"

echo "======================================================================"
echo "EEG--Omni embedding diagnostics"
echo "  experiment : ${EXPERIMENT}"
echo "  checkpoint : ${CKPT}"
echo "  umap dir   : ${UMAP_DIR}"
echo "  tsne dir   : ${TSNE_DIR}"
echo "  density dir: ${DENSITY_DIR}"
echo "  panel dir  : ${PANEL_DIR}"
echo "======================================================================"

if [[ "${RUN_UMAP}" == "1" ]]; then
  echo "[1/4] Collect embeddings and compute UMAP"
  python tools/visualize_embedding_geometry.py \
    --run "${RUN_NAME}:${EXPERIMENT}:${CKPT}" \
    --output-dir "${UMAP_DIR}" \
    --data-root "${DATA_ROOT}" \
    --cache-dir "${CACHE_DIR}" \
    --embed-dim "${EMBED_DIM}" \
    --seed "${SEED}" \
    --batch-size "${BATCH_SIZE}" \
    --num-workers "${NUM_WORKERS}" \
    --max-samples "${MAX_SAMPLES}" \
    --methods umap \
    --pca-dim "${PCA_DIM}" \
    --umap-neighbors "${UMAP_NEIGHBORS}" \
    --umap-min-dist "${UMAP_MIN_DIST}" \
    --random-state "${RANDOM_STATE}"
else
  echo "[1/4] Skip UMAP/embedding collection (RUN_UMAP=0)"
fi

EMBEDDINGS_NPZ="${EMBEDDINGS_NPZ:-${UMAP_DIR}/${RUN_NAME}/embeddings.npz}"

if [[ "${RUN_TSNE}" == "1" ]]; then
  echo "[2/4] Fast t-SNE from cached embeddings.npz"
  python tools/visualize_embedding_geometry.py \
    --embedding-npz "${RUN_NAME}=${EMBEDDINGS_NPZ}" \
    --output-dir "${TSNE_DIR}" \
    --max-samples "${MAX_SAMPLES}" \
    --methods tsne \
    --pca-dim "${PCA_DIM}" \
    --perplexity "${PERPLEXITY}" \
    --tsne-iter "${TSNE_ITER}" \
    --random-state "${RANDOM_STATE}"
else
  echo "[2/4] Skip fast t-SNE (RUN_TSNE=0)"
fi

if [[ "${RUN_DENSITY}" == "1" ]]; then
  echo "[3/4] High-dimensional kNN density diagnostics"
  python tools/analyze_embedding_density.py \
    --embedding-npz "${RUN_NAME}=${EMBEDDINGS_NPZ}" \
    --output-dir "${DENSITY_DIR}" \
    --ks 10,20,50 \
    --batch-size "${DENSITY_BATCH_SIZE}" \
    --max-samples "${MAX_SAMPLES}"
else
  echo "[3/4] Skip density diagnostics (RUN_DENSITY=0)"
fi

if [[ "${RUN_PANEL}" == "1" ]]; then
  echo "[4/4] Compose diagnostic panel"
  python tools/plot_embedding_diagnostic_panel.py \
    --run "${RUN_NAME}|${DISPLAY_NAME}|${UMAP_DIR}/${RUN_NAME}_coords.npz|${TSNE_DIR}/${RUN_NAME}_coords.npz|${DENSITY_DIR}/${RUN_NAME}_density_points.csv" \
    --output-dir "${PANEL_DIR}" \
    --stem "${RUN_NAME}_embedding_diagnostic_panel"
else
  echo "[4/4] Skip panel composition (RUN_PANEL=0)"
fi

echo "======================================================================"
echo "Done."
echo "Panel:"
echo "  ${PANEL_DIR}/${RUN_NAME}_embedding_diagnostic_panel.png"
echo "  ${PANEL_DIR}/${RUN_NAME}_embedding_diagnostic_panel.pdf"
echo "  ${PANEL_DIR}/${RUN_NAME}_embedding_diagnostic_panel.svg"
echo "======================================================================"
