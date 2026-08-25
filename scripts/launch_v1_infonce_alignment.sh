#!/usr/bin/env bash
# Sequential launcher for the BrainBind v1 InfoNCE alignment matrix.
#
# Matrix (16 cells):
#   datasets   : cinebrain, natview
#   features   : omni, imagebind
#   modalities : eeg, fmri, both, jdual
#
# The "jdual" modality uses the Joint-Dual backbone — EEG and fMRI are
# encoded independently and BOTH are aligned to the same video anchor
# (per-modality InfoNCE + fused-embedding InfoNCE). Test-time supports
# EEG-only, fMRI-only, or fused retrieval.
#
# Examples:
#   bash scripts/launch_v1_infonce_alignment.sh --dry-run
#   bash scripts/launch_v1_infonce_alignment.sh --backend slurm --dataset cinebrain --feature imagebind
#   bash scripts/launch_v1_infonce_alignment.sh --backend local --modality both
#   bash scripts/launch_v1_infonce_alignment.sh --modality jdual --dataset cinebrain

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

BACKEND="auto"
DRY_RUN=false
DATASETS=("cinebrain" "natview")
FEATURES=("omni" "imagebind")
MODALITIES=("eeg" "fmri" "both" "jdual")
# Backbone family — controls whether the InfoNCE cell uses the v1
# DualTransformer (transformer) or the matched-size S4AE (s4) configs.
# "both" / fused cells are realised by JointDual when BACKBONE=s4,
# since S4AE has no native cross-modal fusion (see docs).
BACKBONES=("transformer" "s4")

GPUS_PER_JOB="${GPUS_PER_JOB:-2}"
NUM_PROCESSES="${NUM_PROCESSES:-2}"
MIXED_PRECISION="${MIXED_PRECISION:-fp16}"
CPUS_PER_TASK="${CPUS_PER_TASK:-32}"
SLURM_TIME="${SLURM_TIME:-24:00:00}"
SLURM_ACCOUNT="${SLURM_ACCOUNT:-}"
SLURM_QOS="${SLURM_QOS:-}"
SLURM_PARTITION="${SLURM_PARTITION:-}"
CONDA_ENV="${CONDA_ENV:-}"
WANDB_MODE="${WANDB_MODE:-online}"
LOG_ROOT="${LOG_ROOT:-${PROJECT_ROOT}/logs/v1_infonce_alignment}"

usage() {
    cat <<EOF
Usage: bash $0 [options]

Options:
  --backend <auto|slurm|local>   Default: auto.
  --dataset <cinebrain|natview>  Filter dataset. Can be repeated.
  --feature <omni|imagebind>     Filter feature target. Can be repeated.
  --modality <eeg|fmri|both|jdual>  Filter modality. Can be repeated.
  --backbone <transformer|s4>    Filter backbone family. Can be repeated.
  --dry-run                      Print commands only.
  --help                         Show this help.
EOF
}

reset_if_default() {
    local -n arr_ref="$1"
    local default_count="$2"
    if [[ ${#arr_ref[@]} -eq "${default_count}" ]]; then
        arr_ref=()
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --backend)
            BACKEND="${2:?Missing value for --backend}"
            shift 2
            ;;
        --dataset)
            reset_if_default DATASETS 2
            DATASETS+=("${2:?Missing value for --dataset}")
            shift 2
            ;;
        --feature)
            reset_if_default FEATURES 2
            FEATURES+=("${2:?Missing value for --feature}")
            shift 2
            ;;
        --modality)
            reset_if_default MODALITIES 4
            MODALITIES+=("${2:?Missing value for --modality}")
            shift 2
            ;;
        --backbone)
            reset_if_default BACKBONES 2
            BACKBONES+=("${2:?Missing value for --backbone}")
            shift 2
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage
            exit 2
            ;;
    esac
done

case "${BACKEND}" in
    auto|slurm|local) ;;
    *) echo "Invalid backend: ${BACKEND}" >&2; exit 2 ;;
esac

if [[ "${BACKEND}" == "auto" ]]; then
    if command -v sbatch >/dev/null 2>&1; then
        BACKEND="slurm"
    else
        BACKEND="local"
    fi
fi

for ds in "${DATASETS[@]}"; do
    case "${ds}" in cinebrain|natview) ;; *) echo "Invalid dataset: ${ds}" >&2; exit 2 ;; esac
done
for feat in "${FEATURES[@]}"; do
    case "${feat}" in omni|imagebind) ;; *) echo "Invalid feature: ${feat}" >&2; exit 2 ;; esac
done
for mod in "${MODALITIES[@]}"; do
    case "${mod}" in eeg|fmri|both|jdual) ;; *) echo "Invalid modality: ${mod}" >&2; exit 2 ;; esac
done
for bb in "${BACKBONES[@]}"; do
    case "${bb}" in transformer|s4) ;; *) echo "Invalid backbone: ${bb}" >&2; exit 2 ;; esac
done

# Build experiment list with backbone-aware naming and modality skipping.
# Mapping rules:
#   transformer + {eeg, fmri, both}  →  v1_infonce_<ds>_<mod>_<feat>
#   transformer + jdual              →  v1_infonce_<ds>_jdual_<feat>
#                                        (jdual configs use joint_dual.yaml which
#                                         currently wraps S4 encoders — kept for
#                                         backward compatibility with phase-1 runs)
#   s4          + {eeg, fmri}        →  v1_infonce_<ds>_<mod>_s4matched_<feat>
#   s4          + both               →  v1_infonce_<ds>_jdual_s4matched_<feat>
#                                        (S4AE has no native fusion → jdual is
#                                         the canonical "S4 × both" cell)
#   s4          + jdual              →  v1_infonce_<ds>_jdual_s4matched_<feat>
#                                        (same as above)
EXPERIMENTS=()
declare -A SEEN
for ds in "${DATASETS[@]}"; do
    for feat in "${FEATURES[@]}"; do
        for mod in "${MODALITIES[@]}"; do
            for bb in "${BACKBONES[@]}"; do
                if [[ "${bb}" == "transformer" ]]; then
                    exp="v1_infonce_${ds}_${mod}_${feat}"
                else
                    case "${mod}" in
                        eeg|fmri) exp="v1_infonce_${ds}_${mod}_s4matched_${feat}" ;;
                        both|jdual) exp="v1_infonce_${ds}_jdual_s4matched_${feat}" ;;
                    esac
                fi
                if [[ -z "${SEEN[$exp]:-}" ]]; then
                    EXPERIMENTS+=("${exp}")
                    SEEN[$exp]=1
                fi
            done
        done
    done
done

missing=()
for exp in "${EXPERIMENTS[@]}"; do
    [[ -f "${PROJECT_ROOT}/configs/experiment/${exp}.yaml" ]] || missing+=("${exp}")
done
if [[ ${#missing[@]} -gt 0 ]]; then
    echo "Missing experiment configs:" >&2
    printf '  configs/experiment/%s.yaml\n' "${missing[@]}" >&2
    exit 1
fi

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${LOG_ROOT}/${TIMESTAMP}"

setup_runtime() {
    cd "${PROJECT_ROOT}"
    export PROJECT_ROOT
    export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
    export WANDB_MODE

    if [[ -n "${CONDA_ENV}" ]]; then
        eval "$(conda shell.bash hook)"
        conda activate "${CONDA_ENV}"
    fi
}

train_command() {
    local exp="$1"
    printf 'accelerate launch --num_processes=%q --mixed_precision=%q tools/train.py experiment=%q' \
        "${NUM_PROCESSES}" "${MIXED_PRECISION}" "${exp}"
}

print_plan() {
    echo "======================================================================"
    echo "BrainBind v1 InfoNCE alignment launch"
    echo "Backend       : ${BACKEND}"
    echo "Mode          : $(if ${DRY_RUN}; then echo dry-run; else echo run; fi)"
    echo "Datasets      : ${DATASETS[*]}"
    echo "Features      : ${FEATURES[*]}"
    echo "Modalities    : ${MODALITIES[*]}"
    echo "Backbones     : ${BACKBONES[*]}"
    echo "Project root  : ${PROJECT_ROOT}"
    echo "Log dir       : ${LOG_DIR}"
    echo "Experiments   : ${#EXPERIMENTS[@]}"
    echo "======================================================================"
    for idx in "${!EXPERIMENTS[@]}"; do
        printf "%3d. %s\n" "$((idx + 1))" "${EXPERIMENTS[$idx]}"
    done
    echo "======================================================================"
}

slurm_directives() {
    [[ -n "${SLURM_ACCOUNT}" ]] && echo "#SBATCH --account=${SLURM_ACCOUNT}"
    [[ -n "${SLURM_QOS}" ]] && echo "#SBATCH --qos=${SLURM_QOS}"
    [[ -n "${SLURM_PARTITION}" ]] && echo "#SBATCH --partition=${SLURM_PARTITION}"
}

run_local() {
    mkdir -p "${LOG_DIR}"
    setup_runtime
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

    for exp in "${EXPERIMENTS[@]}"; do
        local log_file="${LOG_DIR}/${exp}.log"
        echo ">> Running ${exp}"
        echo "   Log: ${log_file}"
        if ${DRY_RUN}; then
            echo "   Would run: $(train_command "${exp}")"
            continue
        fi
        {
            echo "Started: $(date)"
            echo "Host   : $(hostname)"
            echo "GPUs   : ${CUDA_VISIBLE_DEVICES}"
            echo "Exp    : ${exp}"
            eval "$(train_command "${exp}")"
            echo "Finished: $(date)"
        } 2>&1 | tee "${log_file}"
    done
}

submit_slurm() {
    mkdir -p "${LOG_DIR}"
    local previous_job=""
    local submitted=()

    for exp in "${EXPERIMENTS[@]}"; do
        local log_file="${LOG_DIR}/${exp}.%j.log"
        local dependency_args=()
        [[ -n "${previous_job}" ]] && dependency_args=(--dependency="afterok:${previous_job}")

        echo ">> Queueing ${exp}"
        [[ -n "${previous_job}" ]] && echo "   Depends on: ${previous_job}"
        echo "   Log: ${log_file}"

        if ${DRY_RUN}; then
            echo "   Would submit: sbatch ${dependency_args[*]:-} --job-name=bb_${exp}"
            echo "   Would run   : $(train_command "${exp}")"
            continue
        fi

        local job_id
        job_id="$(sbatch --parsable "${dependency_args[@]}" <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=bb_${exp}
#SBATCH --time=${SLURM_TIME}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=${GPUS_PER_JOB}
#SBATCH --cpus-per-task=${CPUS_PER_TASK}
#SBATCH --output=${log_file}
#SBATCH --error=${log_file}
$(slurm_directives)

set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT}"
CONDA_ENV="${CONDA_ENV}"
WANDB_MODE="${WANDB_MODE}"
NUM_PROCESSES="${NUM_PROCESSES}"
MIXED_PRECISION="${MIXED_PRECISION}"

cd "\${PROJECT_ROOT}"
export PROJECT_ROOT
export PYTHONPATH="\${PROJECT_ROOT}:\${PYTHONPATH:-}"
export WANDB_MODE

if [[ -n "\${CONDA_ENV}" ]]; then
    eval "\$(conda shell.bash hook)"
    conda activate "\${CONDA_ENV}"
fi

echo "Started : \$(date)"
echo "Job ID  : \${SLURM_JOB_ID}"
echo "Host    : \$(hostname)"
echo "GPUs    : \${CUDA_VISIBLE_DEVICES:-N/A}"
echo "Exp     : ${exp}"

accelerate launch \\
    --num_processes="\${NUM_PROCESSES}" \\
    --mixed_precision="\${MIXED_PRECISION}" \\
    tools/train.py \\
    experiment="${exp}"

echo "Finished: \$(date)"
EOF
)"
        echo "   Job ID: ${job_id}"
        previous_job="${job_id}"
        submitted+=("${job_id}")
    done

    if ! ${DRY_RUN}; then
        {
            echo "Launched at: ${TIMESTAMP}"
            echo "Backend: slurm"
            echo "Jobs: ${submitted[*]}"
            echo "Experiments:"
            printf '  %s\n' "${EXPERIMENTS[@]}"
        } > "${LOG_DIR}/job_info.txt"
    fi
}

print_plan
if [[ "${BACKEND}" == "slurm" ]]; then
    submit_slurm
else
    run_local
fi
