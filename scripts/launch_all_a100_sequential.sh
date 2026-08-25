#!/usr/bin/env bash
# Launch the full BrainBind experiment plan on one node with 2x A100 80GB.
#
# Default behavior:
#   - Slurm cluster: submit one experiment per job and chain jobs with afterok.
#   - Plain server: run experiments locally one by one on CUDA_VISIBLE_DEVICES=0,1.
#
# Examples:
#   bash scripts/launch_all_a100_sequential.sh --dry-run
#   bash scripts/launch_all_a100_sequential.sh --backend slurm --group core
#   bash scripts/launch_all_a100_sequential.sh --backend local --group ablation_hparam
#
# Useful environment overrides:
#   PROJECT_ROOT=/path/to/BRAINBIND
#   CONDA_ENV=brainbind
#   CINEBRAIN_DIR=/data/CineBrain
#   WANDB_MODE=online
#   SLURM_ACCOUNT=my-account
#   SLURM_QOS=my-qos
#   SLURM_PARTITION=a100
#   SLURM_TIME=24:00:00
#   BRAINBIND_MODULES="CUDA/11.8.0 Miniforge3/24.1.2-0"

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

BACKEND="auto"
DRY_RUN=false
SELECTED_GROUPS=("all")

GPUS_PER_JOB="${GPUS_PER_JOB:-2}"
NUM_PROCESSES="${NUM_PROCESSES:-2}"
MIXED_PRECISION="${MIXED_PRECISION:-fp16}"
CPUS_PER_TASK="${CPUS_PER_TASK:-32}"

SLURM_ACCOUNT="${SLURM_ACCOUNT:-}"
SLURM_QOS="${SLURM_QOS:-}"
SLURM_PARTITION="${SLURM_PARTITION:-}"
SLURM_TIME="${SLURM_TIME:-24:00:00}"

CONDA_ENV="${CONDA_ENV:-}"
WANDB_MODE="${WANDB_MODE:-online}"
LOG_ROOT="${LOG_ROOT:-${PROJECT_ROOT}/logs/a100_sequential}"

usage() {
    cat <<EOF
Usage: bash $0 [options]

Options:
  --backend <auto|slurm|local>   Select launcher backend. Default: auto.
  --group <name>                 all, core, ablation_objective, ablation_hparam,
                                 robustness, loso_transfer. Can be repeated.
  --dry-run                      Print commands without submitting/running.
  --help                         Show this help.

Environment:
  PROJECT_ROOT, CONDA_ENV, CINEBRAIN_DIR, WANDB_MODE, SLURM_ACCOUNT,
  SLURM_QOS, SLURM_PARTITION, SLURM_TIME, GPUS_PER_JOB, NUM_PROCESSES,
  MIXED_PRECISION, CPUS_PER_TASK, LOG_ROOT, BRAINBIND_MODULES.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --backend)
            BACKEND="${2:?Missing value for --backend}"
            shift 2
            ;;
        --group)
            if [[ "${SELECTED_GROUPS[*]}" == "all" ]]; then
                SELECTED_GROUPS=()
            fi
            SELECTED_GROUPS+=("${2:?Missing value for --group}")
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
    *)
        echo "Invalid backend: ${BACKEND}" >&2
        exit 2
        ;;
esac

if [[ "${BACKEND}" == "auto" ]]; then
    if command -v sbatch >/dev/null 2>&1; then
        BACKEND="slurm"
    else
        BACKEND="local"
    fi
fi

CORE=(
    "baseline_mlp_cinebrain_eeg_omni"
    "baseline_mlp_natview_eeg_omni"
    "brainbind_eeg_trans_supcon_omni"
    "brainbind_natview_fmri_trans_omni"
    "brainbind_natview_eeg_trans_ib_fixed"
    "brainbind_natview_fmri_trans_ib_fixed"
)

ABLATION_OBJECTIVE=(
    "ablation_cinebrain_eeg_trans_recon"
    "ablation_cinebrain_eeg_trans_infonce"
    "ablation_cinebrain_eeg_trans_supcon"
    "ablation_cinebrain_eeg_trans_joint_infonce"
    "brainbind_eeg_trans_supcon_omni"
)

ABLATION_HPARAM=(
    "ablation_cinebrain_eeg_temp_001"
    "ablation_cinebrain_eeg_temp_01"
    "ablation_cinebrain_eeg_temp_02"
    "ablation_cinebrain_eeg_recon_w0125"
    "ablation_cinebrain_eeg_recon_w05"
    "ablation_cinebrain_eeg_recon_w1"
)

ROBUSTNESS=(
    "seed1_brainbind_eeg_trans_supcon_omni"
    "seed2_brainbind_eeg_trans_supcon_omni"
    "seed3_brainbind_eeg_trans_supcon_omni"
    "seed1_brainbind_natview_fmri_trans_omni"
    "seed2_brainbind_natview_fmri_trans_omni"
    "seed3_brainbind_natview_fmri_trans_omni"
)

LOSO_TRANSFER=(
    "loso_cinebrain_eeg_trans_supcon_omni"
    "loso_natview_fmri_trans_omni"
    "transfer_cinebrain2natview_eeg_trans_omni"
)

append_group() {
    local group="$1"
    case "${group}" in
        all)
            EXPERIMENTS+=("${CORE[@]}" "${ABLATION_OBJECTIVE[@]}" "${ABLATION_HPARAM[@]}" "${ROBUSTNESS[@]}" "${LOSO_TRANSFER[@]}")
            ;;
        core)
            EXPERIMENTS+=("${CORE[@]}")
            ;;
        ablation_objective)
            EXPERIMENTS+=("${ABLATION_OBJECTIVE[@]}")
            ;;
        ablation_hparam)
            EXPERIMENTS+=("${ABLATION_HPARAM[@]}")
            ;;
        robustness)
            EXPERIMENTS+=("${ROBUSTNESS[@]}")
            ;;
        loso_transfer)
            EXPERIMENTS+=("${LOSO_TRANSFER[@]}")
            ;;
        *)
            echo "Unknown group: ${group}" >&2
            exit 2
            ;;
    esac
}

EXPERIMENTS=()
for group in "${SELECTED_GROUPS[@]}"; do
    append_group "${group}"
done

if [[ ${#EXPERIMENTS[@]} -eq 0 ]]; then
    echo "No experiments selected." >&2
    exit 2
fi

declare -A SEEN=()
UNIQUE_EXPERIMENTS=()
for exp in "${EXPERIMENTS[@]}"; do
    if [[ -z "${SEEN[${exp}]+x}" ]]; then
        UNIQUE_EXPERIMENTS+=("${exp}")
        SEEN["${exp}"]=1
    fi
done
EXPERIMENTS=("${UNIQUE_EXPERIMENTS[@]}")

missing=()
for exp in "${EXPERIMENTS[@]}"; do
    if [[ ! -f "${PROJECT_ROOT}/configs/experiment/${exp}.yaml" ]]; then
        missing+=("${exp}")
    fi
done

if [[ ${#missing[@]} -gt 0 ]]; then
    echo "Missing experiment config files:" >&2
    printf '  configs/experiment/%s.yaml\n' "${missing[@]}" >&2
    exit 1
fi

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${LOG_ROOT}/${TIMESTAMP}"

print_plan() {
    echo "======================================================================"
    echo "BrainBind A100 sequential experiment launch"
    echo "Backend       : ${BACKEND}"
    echo "Mode          : $(if ${DRY_RUN}; then echo dry-run; else echo run; fi)"
    echo "Project root  : ${PROJECT_ROOT}"
    echo "Log dir       : ${LOG_DIR}"
    echo "Experiments   : ${#EXPERIMENTS[@]}"
    echo "GPUs/job      : ${GPUS_PER_JOB}"
    echo "Processes/job : ${NUM_PROCESSES}"
    echo "Precision     : ${MIXED_PRECISION}"
    echo "======================================================================"
    for idx in "${!EXPERIMENTS[@]}"; do
        printf "%3d. %s\n" "$((idx + 1))" "${EXPERIMENTS[$idx]}"
    done
    echo "======================================================================"
}

setup_runtime() {
    cd "${PROJECT_ROOT}"
    export PROJECT_ROOT
    export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
    export WANDB_MODE

    if [[ -n "${BRAINBIND_MODULES:-}" ]] && command -v module >/dev/null 2>&1; then
        module purge
        for mod in ${BRAINBIND_MODULES}; do
            module load "${mod}"
        done
    fi

    if [[ -n "${CONDA_ENV}" ]]; then
        if command -v conda >/dev/null 2>&1; then
            eval "$(conda shell.bash hook)"
            conda activate "${CONDA_ENV}"
        else
            echo "CONDA_ENV is set but conda is not available in PATH." >&2
            exit 1
        fi
    fi
}

train_command() {
    local exp="$1"
    printf 'accelerate launch --num_processes=%q --mixed_precision=%q tools/train.py experiment=%q' \
        "${NUM_PROCESSES}" "${MIXED_PRECISION}" "${exp}"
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
            echo "GPU ids: ${CUDA_VISIBLE_DEVICES}"
            echo "Exp    : ${exp}"
            echo
            eval "$(train_command "${exp}")"
            echo
            echo "Finished: $(date)"
        } 2>&1 | tee "${log_file}"
    done
}

slurm_directives() {
    [[ -n "${SLURM_ACCOUNT}" ]] && echo "#SBATCH --account=${SLURM_ACCOUNT}"
    [[ -n "${SLURM_QOS}" ]] && echo "#SBATCH --qos=${SLURM_QOS}"
    [[ -n "${SLURM_PARTITION}" ]] && echo "#SBATCH --partition=${SLURM_PARTITION}"
}

submit_slurm() {
    mkdir -p "${LOG_DIR}"
    local previous_job=""
    local submitted=()

    for exp in "${EXPERIMENTS[@]}"; do
        local log_file="${LOG_DIR}/${exp}.%j.log"
        local dependency_args=()
        if [[ -n "${previous_job}" ]]; then
            dependency_args=(--dependency="afterok:${previous_job}")
        fi

        echo ">> Queueing ${exp}"
        if [[ -n "${previous_job}" ]]; then
            echo "   Depends on: ${previous_job}"
        fi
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
BRAINBIND_MODULES="${BRAINBIND_MODULES:-}"
NUM_PROCESSES="${NUM_PROCESSES}"
MIXED_PRECISION="${MIXED_PRECISION}"

setup_runtime() {
    cd "\${PROJECT_ROOT}"
    export PROJECT_ROOT
    export PYTHONPATH="\${PROJECT_ROOT}:\${PYTHONPATH:-}"
    export WANDB_MODE

    if [[ -n "\${BRAINBIND_MODULES:-}" ]] && command -v module >/dev/null 2>&1; then
        module purge
        for mod in \${BRAINBIND_MODULES}; do
            module load "\${mod}"
        done
    fi

    if [[ -n "\${CONDA_ENV}" ]]; then
        if command -v conda >/dev/null 2>&1; then
            eval "\$(conda shell.bash hook)"
            conda activate "\${CONDA_ENV}"
        else
            echo "CONDA_ENV is set but conda is not available in PATH." >&2
            exit 1
        fi
    fi
}

setup_runtime

echo "Started : \$(date)"
echo "Job ID  : \${SLURM_JOB_ID}"
echo "Host    : \$(hostname)"
echo "GPUs    : \${CUDA_VISIBLE_DEVICES:-N/A}"
echo "Exp     : ${exp}"
echo

accelerate launch \\
    --num_processes="\${NUM_PROCESSES}" \\
    --mixed_precision="\${MIXED_PRECISION}" \\
    tools/train.py \\
    experiment="${exp}"

echo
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
            echo "Log dir: ${LOG_DIR}"
            echo "Jobs: ${submitted[*]}"
            echo "Experiments:"
            printf '  %s\n' "${EXPERIMENTS[@]}"
        } > "${LOG_DIR}/job_info.txt"

        echo "======================================================================"
        echo "Submitted ${#submitted[@]} sequential Slurm jobs."
        echo "First job : ${submitted[0]}"
        echo "Last job  : ${submitted[-1]}"
        echo "Log dir   : ${LOG_DIR}"
        echo "Monitor   : squeue -u \$USER"
        echo "======================================================================"
    fi
}

print_plan

if [[ "${BACKEND}" == "slurm" ]]; then
    submit_slurm
else
    run_local
fi
