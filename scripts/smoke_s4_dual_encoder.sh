#!/usr/bin/env bash
# Smoke checks for the S4 EEG/fMRI dual encoder.
#
# Default mode validates configuration and a tiny in-memory forward pass only.
# Add --run-train on the A100 server to launch a short two-GPU training smoke.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

: "${CUDA_VISIBLE_DEVICES:=0,1}"
: "${NUM_PROCESSES:=2}"
: "${MIXED_PRECISION:=bf16}"
: "${TRAINER_PRECISION:=bf16-mixed}"
: "${WANDB_MODE:=disabled}"
: "${SMOKE_EXPERIMENT:=brainbind_both_s4ae_omni}"
: "${SMOKE_BATCH_SIZE:=2}"
: "${SMOKE_NUM_WORKERS:=0}"
: "${SMOKE_TRAIN_BATCHES:=2}"
: "${SMOKE_VAL_BATCHES:=2}"
: "${SMOKE_OUTPUT_DIR:=${PROJECT_ROOT}/outputs/smoke_s4_dual_encoder}"

RUN_TRAIN=0

usage() {
  cat <<'EOF'
Usage:
  bash scripts/smoke_s4_dual_encoder.sh [--run-train]

Environment overrides:
  PROJECT_ROOT          BRAINBIND repo root
  CUDA_VISIBLE_DEVICES  default: 0,1
  NUM_PROCESSES         default: 2
  MIXED_PRECISION       default: bf16
  TRAINER_PRECISION     default: bf16-mixed
  SMOKE_EXPERIMENT      default: brainbind_both_s4ae_omni
  SMOKE_BATCH_SIZE      default: 2
  SMOKE_TRAIN_BATCHES   default: 2
  SMOKE_VAL_BATCHES     default: 2
  SMOKE_OUTPUT_DIR      default: outputs/smoke_s4_dual_encoder
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-train)
      RUN_TRAIN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

cd "${PROJECT_ROOT}"
export CUDA_VISIBLE_DEVICES WANDB_MODE

EXPERIMENTS=(
  brainbind_both_s4ae
  brainbind_both_s4ae_omni
  brainbind_both_s4ae_ib
  brainbind_both_s4ae_supcon_omni
  overfit_brainbind_both_s4ae_omni
  brainbind_natview_both_s4ae
  brainbind_natview_both_s4ae_omni
  brainbind_natview_both_s4ae_ib
  brainbind_natview_both_s4ae_supcon_omni
  overfit_natview_both_s4ae_omni
  things_both_s4ae_omni
  things_both_s4ae_ib
  things_both_s4ae_clip
  things_both_s4ae_supcon_omni
)

echo "================ S4 dual encoder smoke ================"
echo "Repo              : ${PROJECT_ROOT}"
echo "GPUs              : ${CUDA_VISIBLE_DEVICES} (${NUM_PROCESSES} processes)"
echo "Smoke experiment  : ${SMOKE_EXPERIMENT}"
echo "Run train smoke   : ${RUN_TRAIN}"
echo "========================================================"

echo "==> Python syntax smoke"
python -m py_compile \
  src/models/backbones/s4_dual_encoder.py \
  src/models/backbones/s4ae.py \
  src/models/backbones/joint_dual.py \
  src/models/__init__.py \
  tools/train.py

echo "==> Hydra compose smoke for both-S4 experiments"
python - "${PROJECT_ROOT}" "${EXPERIMENTS[@]}" <<'PY'
import sys
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

root = Path(sys.argv[1]).resolve()
experiments = sys.argv[2:]

with initialize_config_dir(config_dir=str(root / "configs"), version_base="1.3"):
    for exp in experiments:
        cfg = compose(config_name="config", overrides=[f"experiment={exp}"])
        target = OmegaConf.select(cfg, "model.backbone._target_")
        embed_dim = OmegaConf.select(cfg, "model.backbone.embed_dim")
        if target != "src.models.backbones.s4_dual_encoder.S4DualEncoderBackbone":
            raise SystemExit(f"{exp}: unexpected target {target}")
        if "ib" in exp or "clip" in exp:
            resolved = OmegaConf.to_container(cfg, resolve=True)
            resolved_embed_dim = resolved["model"]["backbone"]["embed_dim"]
            if int(resolved_embed_dim) != 1024:
                raise SystemExit(f"{exp}: expected embed_dim=1024, got {resolved_embed_dim}")
        print(f"  OK {exp}: {target} embed_dim={embed_dim}")
PY

echo "==> Tiny S4DualEncoderBackbone forward smoke"
python - <<'PY'
import torch

from src.models.backbones.s4_dual_encoder import S4DualEncoderBackbone

model = S4DualEncoderBackbone(
    embed_dim=8,
    eeg_C_in=2,
    eeg_L=16,
    fmri_C_in=3,
    fmri_L=12,
    C=4,
    C_latent=2,
    L_norm=8,
    num_blocks=1,
    num_blocks_decoder=0,
)
out = model({
    "eeg": torch.randn(2, 2, 16),
    "fmri": torch.randn(2, 3, 12),
})
assert out["embedding"].shape == (2, 8)
assert out["eeg_embedding"].shape == (2, 8)
assert out["fmri_embedding"].shape == (2, 8)
assert set(out["reconstruction"]) == {"eeg", "fmri"}
print("  OK tiny forward")
PY

if [[ "${RUN_TRAIN}" != "1" ]]; then
  echo "==> Config/model smoke completed. Add --run-train on the server for a short training launch."
  exit 0
fi

echo "==> Two-GPU fast-dev training smoke"
mkdir -p "${SMOKE_OUTPUT_DIR}"
accelerate launch \
  --main_process_port=0 \
  --num_processes="${NUM_PROCESSES}" \
  --mixed_precision="${MIXED_PRECISION}" \
  tools/train.py \
  experiment="${SMOKE_EXPERIMENT}" \
  seed=42 \
  trainer.precision="${TRAINER_PRECISION}" \
  trainer.fast_dev_run=true \
  trainer.max_epochs=1 \
  trainer.limit_train_batches="${SMOKE_TRAIN_BATCHES}" \
  trainer.limit_val_batches="${SMOKE_VAL_BATCHES}" \
  trainer.limit_test_batches=0 \
  data.batch_size="${SMOKE_BATCH_SIZE}" \
  data.num_workers="${SMOKE_NUM_WORKERS}" \
  data.persistent_workers=false \
  model.contrastive_loss.gather_distributed=false \
  paths.output_dir="${SMOKE_OUTPUT_DIR}" \
  logger=null \
  test=false

echo "==> S4 dual encoder training smoke completed."
