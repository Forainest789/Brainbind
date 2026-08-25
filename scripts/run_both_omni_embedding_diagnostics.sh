#!/usr/bin/env bash
set -euo pipefail

# Fast embedding geometry diagnostics for CineBrain Both--Omni.
#
# This is a thin wrapper around the generic fast workflow currently implemented
# in run_eeg_omni_embedding_diagnostics.sh.  It keeps the same four stages:
#   1) collect embeddings + UMAP,
#   2) fast t-SNE from cached embeddings.npz,
#   3) high-dimensional kNN density/rank diagnostics,
#   4) compose the diagnostic panel.
#
# Typical use:
#   bash scripts/run_both_omni_embedding_diagnostics.sh
#
# Reuse cached embeddings / coords:
#   RUN_UMAP=0 bash scripts/run_both_omni_embedding_diagnostics.sh
#   RUN_UMAP=0 RUN_TSNE=0 RUN_DENSITY=1 RUN_PANEL=1 bash scripts/run_both_omni_embedding_diagnostics.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEED="${SEED:-42}"

export EXPERIMENT="${EXPERIMENT:-v1_infonce_cinebrain_both_omni}"
export RUN_NAME="${RUN_NAME:-both_omni}"
export DISPLAY_NAME="${DISPLAY_NAME:-Both--Omni}"
export CACHE_DIR="${CACHE_DIR:-outputs/cache/embedding_geometry_both_omni}"

if [[ -z "${CKPT:-}" ]]; then
  if [[ -f "outputs/v1/v1_infonce_cinebrain_both_omni_seed${SEED}/checkpoints/best_val_recall.pt" ]]; then
    export CKPT="outputs/v1/v1_infonce_cinebrain_both_omni_seed${SEED}/checkpoints/best_val_recall.pt"
  else
    export CKPT="outputs/v1/v1_infonce_cinebrain_both_omni_seed${SEED}/checkpoints/best_model.pt"
  fi
fi

export UMAP_DIR="${UMAP_DIR:-outputs/figures/embedding_geometry_both_omni_seed${SEED}}"
export TSNE_DIR="${TSNE_DIR:-outputs/figures/embedding_geometry_both_omni_tsne_fast_seed${SEED}}"
export DENSITY_DIR="${DENSITY_DIR:-outputs/figures/embedding_density_both_omni_seed${SEED}}"
export PANEL_DIR="${PANEL_DIR:-outputs/figures/embedding_diagnostics_both_omni_seed${SEED}}"
export EMBEDDINGS_NPZ="${EMBEDDINGS_NPZ:-${UMAP_DIR}/${RUN_NAME}/embeddings.npz}"

bash "${SCRIPT_DIR}/run_eeg_omni_embedding_diagnostics.sh"
