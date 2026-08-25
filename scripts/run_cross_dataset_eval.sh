#!/usr/bin/env bash
# ============================================================================
#  run_cross_dataset_eval.sh
#
#  Zero-shot cross-dataset evaluation:
#    take every CineBrain-trained checkpoint under outputs/v1/ and evaluate
#    it on NATVIEW retrieval (with input-shape adaptation).
#
#  Outputs go to:
#    outputs/v1/_cross/<src_run_name>__to__<target>/<adapter>/cross_dataset_results.json
#
#  Examples:
#    # All CineBrain ckpts → NATVIEW (omni), default pad adapter
#    bash scripts/run_cross_dataset_eval.sh
#
#    # Use linear-resample adapter
#    bash scripts/run_cross_dataset_eval.sh --adapter resample
#
#    # Only one source experiment
#    bash scripts/run_cross_dataset_eval.sh \\
#        --pattern v1_infonce_cinebrain_jdual_omni_seed42
#
#    # ImageBind targets
#    bash scripts/run_cross_dataset_eval.sh --target natview_eegfmri_ib
#
#    # Dry-run
#    bash scripts/run_cross_dataset_eval.sh --dry-run
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

ADAPTER="pad"                          # pad | crop | resample
TARGET="natview_eegfmri"               # natview_eegfmri | natview_eegfmri_ib
PATTERN=""                             # glob filter on run names (optional)
DRY_RUN=false
MAX_SAMPLES=0                          # 0 = full target test split
SEED=42

CKPT_ROOT="${CKPT_ROOT:-${PROJECT_ROOT}/outputs/v1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs/v1/_cross}"

G='\033[0;32m'; Y='\033[1;33m'; R='\033[0;31m'; B='\033[1;34m'; N='\033[0m'

usage() {
    cat <<EOF
Usage: bash $0 [options]

Options:
  --adapter <pad|crop|resample>   default: pad
  --target  <natview_eegfmri|natview_eegfmri_ib>
                                  default: natview_eegfmri
  --pattern <glob>                only process run dirs matching this glob
                                  (e.g. "*jdual_omni*")
  --max-samples <int>             cap evaluated samples (default 0 = all)
  --seed <int>                    default 42
  --dry-run                       print commands only
  --help

Env:
  CKPT_ROOT      default: \$PROJECT_ROOT/outputs/v1
  OUTPUT_ROOT    default: \$PROJECT_ROOT/outputs/v1/_cross
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --adapter)      ADAPTER="${2:?}"; shift 2 ;;
        --target)       TARGET="${2:?}"; shift 2 ;;
        --pattern)      PATTERN="${2:?}"; shift 2 ;;
        --max-samples)  MAX_SAMPLES="${2:?}"; shift 2 ;;
        --seed)         SEED="${2:?}"; shift 2 ;;
        --dry-run)      DRY_RUN=true; shift ;;
        --help|-h)      usage; exit 0 ;;
        *) echo "Unknown arg: $1" >&2; usage; exit 2 ;;
    esac
done

case "${ADAPTER}" in pad|crop|resample) ;; *) echo "Bad --adapter: ${ADAPTER}" >&2; exit 2 ;; esac
case "${TARGET}" in natview_eegfmri|natview_eegfmri_ib) ;; *) echo "Bad --target: ${TARGET}" >&2; exit 2 ;; esac

# ── Discover all CineBrain ckpts under CKPT_ROOT ──
mapfile -t CKPTS < <(
    find "${CKPT_ROOT}" -mindepth 2 -maxdepth 4 -type f \
        \( -name "best_model.pt" -o -name "best.ckpt" \) \
        -path "*v1_infonce_cinebrain_*" 2>/dev/null | sort
)

if [[ ${#CKPTS[@]} -eq 0 ]]; then
    echo -e "${R}No CineBrain checkpoints found under ${CKPT_ROOT}${N}"
    echo "  Expected:  ${CKPT_ROOT}/v1_infonce_cinebrain_*_seed*/checkpoints/best_model.pt"
    exit 1
fi

# Map ckpt → source experiment name + seed
declare -A RUN_INFO       # run_dir → "exp_name seed"
TASKS=()
for ckpt in "${CKPTS[@]}"; do
    # ckpt e.g. .../v1_infonce_cinebrain_jdual_omni_seed42/checkpoints/best_model.pt
    run_dir="$(basename "$(dirname "$(dirname "${ckpt}")")")"
    if [[ ! "${run_dir}" =~ ^(v1_infonce_cinebrain_.+)_seed([0-9]+)$ ]]; then
        echo -e "${Y}WARN${N}: cannot parse exp_name/seed from ${run_dir}, skipping"
        continue
    fi
    exp="${BASH_REMATCH[1]}"
    seed_local="${BASH_REMATCH[2]}"

    # Apply --pattern filter on the run dir name
    if [[ -n "${PATTERN}" ]]; then
        # shellcheck disable=SC2053
        if [[ ! ${run_dir} == ${PATTERN} ]]; then
            continue
        fi
    fi

    RUN_INFO[${run_dir}]="${exp} ${seed_local} ${ckpt}"
    TASKS+=("${run_dir}")
done

if [[ ${#TASKS[@]} -eq 0 ]]; then
    echo -e "${R}After --pattern filter, no tasks remain.${N}"
    exit 1
fi

# ── Plan ──
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${OUTPUT_ROOT}/_logs/${TIMESTAMP}"
mkdir -p "${LOG_DIR}"

echo -e "${B}============================================================${N}"
echo "  Cross-dataset evaluation launcher"
echo "  Source ckpts root : ${CKPT_ROOT}"
echo "  Target data       : ${TARGET}"
echo "  Adapter           : ${ADAPTER}"
echo "  Pattern           : ${PATTERN:-(none)}"
echo "  Seed              : ${SEED}"
echo "  Max samples       : ${MAX_SAMPLES}"
echo "  Output root       : ${OUTPUT_ROOT}"
echo "  Mode              : $(${DRY_RUN} && echo dry-run || echo run)"
echo "  Tasks             : ${#TASKS[@]}"
echo -e "${B}------------------------------------------------------------${N}"
for run_dir in "${TASKS[@]}"; do
    printf "  → %s\n" "${run_dir}"
done
echo -e "${B}============================================================${N}"

# ── Execute ──
cd "${PROJECT_ROOT}"

cnt=0
ok=0
fail=0
for run_dir in "${TASKS[@]}"; do
    cnt=$((cnt + 1))
    read -r exp seed_local ckpt <<< "${RUN_INFO[$run_dir]}"
    out_dir="${OUTPUT_ROOT}/${run_dir}__to__${TARGET}/${ADAPTER}"
    log_file="${LOG_DIR}/${run_dir}__to__${TARGET}__${ADAPTER}.log"

    if [[ -f "${out_dir}/cross_dataset_results.json" ]]; then
        echo -e "  ${Y}[skip ${cnt}/${#TASKS[@]}]${N} ${run_dir} (results already exist)"
        ok=$((ok + 1))
        continue
    fi

    echo -e "  ${G}[run  ${cnt}/${#TASKS[@]}]${N} ${run_dir}"
    cmd=(python tools/cross_dataset_eval.py
         "experiment=${exp}"
         "ckpt_path=${ckpt}"
         "+target_data=${TARGET}"
         "+adapter=${ADAPTER}"
         "+output_dir=${out_dir}"
         "+max_samples=${MAX_SAMPLES}"
         "seed=${SEED}")

    echo "    cmd: ${cmd[*]}"
    if ${DRY_RUN}; then continue; fi

    if "${cmd[@]}" 2>&1 | tee "${log_file}" | tail -25; then
        ok=$((ok + 1))
    else
        fail=$((fail + 1))
        echo -e "    ${R}FAILED${N} → see ${log_file}"
    fi
done

echo -e "${B}============================================================${N}"
echo -e "  Done. OK=${ok}/${#TASKS[@]}  FAIL=${fail}/${#TASKS[@]}"
echo -e "${B}============================================================${N}"

# ── Optional aggregation hint ──
if [[ ${ok} -gt 0 && ! ${DRY_RUN} ]]; then
    echo ""
    echo "Aggregate all cross-dataset results into one CSV:"
    echo "  python tools/aggregate_cross_dataset.py \\"
    echo "    --root ${OUTPUT_ROOT} \\"
    echo "    --out  ${OUTPUT_ROOT}/_cross_summary_${TARGET}_${ADAPTER}.csv"
fi
