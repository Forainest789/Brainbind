#!/usr/bin/env bash
# ============================================================================
#  run_cinebrain_v1.sh
#
#  CineBrain-only launcher for the paper v1 InfoNCE matrix + baselines.
#  Use this when you want to iterate on CineBrain alone (NATVIEW separately).
#
#  Matrix (CineBrain only):
#    main backbones    : transformer (DualTransformer), s4 (S4AE matched-size)
#    modalities        : eeg, fmri, both, jdual
#    features          : omni (2048), imagebind (1024)
#    seeds             : default 42 123 456 789 999 (matches phase-1 layout)
#    baselines         : random chance, linear probe, MLP
#
#  Backbone × modality mapping (auto-resolved):
#    transformer + {eeg,fmri,both,jdual} -> v1_infonce_cinebrain_<mod>_<feat>
#    s4          + {eeg,fmri}            -> v1_infonce_cinebrain_<mod>_s4matched_<feat>
#    s4          + {both,jdual}          -> v1_infonce_cinebrain_jdual_s4matched_<feat>
#    baseline_linear + eeg               -> v1_infonce_cinebrain_linear_eeg_<feat>
#    baseline_mlp    + {eeg,fmri}        -> v1_infonce_cinebrain_mlp_<mod>_<feat>
#
#  Examples:
#    bash scripts/run_cinebrain_v1.sh --dry-run
#    bash scripts/run_cinebrain_v1.sh --backend slurm --skip-completed
#    bash scripts/run_cinebrain_v1.sh --baselines-only
#    bash scripts/run_cinebrain_v1.sh --backbone s4 --seed 42
#    bash scripts/run_cinebrain_v1.sh --include-chance
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

BACKEND="auto"
DRY_RUN=false
BASELINES_ONLY=false
MAIN_ONLY=false
INCLUDE_CHANCE=false
SKIP_COMPLETED=false
COMPLETED_INDEX="${COMPLETED_INDEX:-${PROJECT_ROOT}/v1_infonce_cinebrain_json_results_only.zip}"

MODALITIES=("eeg" "fmri" "both" "jdual")
FEATURES=("omni" "imagebind")
BACKBONES=("transformer" "s4")
SEEDS=("42" "123" "456" "789" "999")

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
LOG_ROOT="${LOG_ROOT:-${PROJECT_ROOT}/logs/cinebrain_v1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs/v1}"

# ── ANSI ──
G='\033[0;32m'; Y='\033[1;33m'; R='\033[0;31m'; B='\033[1;34m'; N='\033[0m'

usage() {
    cat <<EOF
Usage: bash $0 [options]

Options:
  --backend <auto|slurm|local>     default: auto
  --dry-run                        print commands only
  --baselines-only                 skip main matrix (only chance + linear + mlp)
  --main-only                      skip baselines (only S4 / Transformer cells)
  --include-chance                 also compute chance / shuffled-label control
  --skip-completed                 skip cells already present in COMPLETED_INDEX
                                   (default: v1_infonce_cinebrain_json_results_only.zip)
  --backbone <transformer|s4>      filter; repeatable
  --modality <eeg|fmri|both|jdual> filter; repeatable
  --feature  <omni|imagebind>      filter; repeatable
  --seed     <int>                 filter; repeatable
  --help

Env:
  COMPLETED_INDEX  path to a zip whose JSON entries mark "done" cells
  NUM_PROCESSES    GPUs per accelerate launch (default 2)
  WANDB_MODE       online|offline|disabled
EOF
}

reset_if_default() {
    local -n arr_ref="$1"
    local default_count="$2"
    if [[ ${#arr_ref[@]} -eq "${default_count}" ]]; then
        arr_ref=()
    fi
}

# ── parse args ──
while [[ $# -gt 0 ]]; do
    case "$1" in
        --backend)         BACKEND="${2:?}"; shift 2 ;;
        --dry-run)         DRY_RUN=true; shift ;;
        --baselines-only)  BASELINES_ONLY=true; shift ;;
        --main-only)       MAIN_ONLY=true; shift ;;
        --include-chance)  INCLUDE_CHANCE=true; shift ;;
        --skip-completed)  SKIP_COMPLETED=true; shift ;;
        --backbone)
            reset_if_default BACKBONES 2
            BACKBONES+=("${2:?}"); shift 2 ;;
        --modality)
            reset_if_default MODALITIES 4
            MODALITIES+=("${2:?}"); shift 2 ;;
        --feature)
            reset_if_default FEATURES 2
            FEATURES+=("${2:?}"); shift 2 ;;
        --seed)
            reset_if_default SEEDS 5
            SEEDS+=("${2:?}"); shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown arg: $1" >&2; usage; exit 2 ;;
    esac
done

case "${BACKEND}" in
    auto) command -v sbatch >/dev/null 2>&1 && BACKEND="slurm" || BACKEND="local" ;;
    slurm|local) ;;
    *) echo "Invalid backend: ${BACKEND}" >&2; exit 2 ;;
esac

for m in "${MODALITIES[@]}"; do
    case "${m}" in eeg|fmri|both|jdual) ;; *) echo "Invalid modality: ${m}" >&2; exit 2 ;; esac
done
for f in "${FEATURES[@]}"; do
    case "${f}" in omni|imagebind) ;; *) echo "Invalid feature: ${f}" >&2; exit 2 ;; esac
done
for b in "${BACKBONES[@]}"; do
    case "${b}" in transformer|s4) ;; *) echo "Invalid backbone: ${b}" >&2; exit 2 ;; esac
done

# ── Build experiment list ──
declare -A SEEN
EXPERIMENTS=()
SEEDLIST=()    # parallel array of seeds per experiment

add_exp() {
    local exp="$1" seed="$2"
    local key="${exp}__seed${seed}"
    if [[ -z "${SEEN[$key]:-}" ]]; then
        EXPERIMENTS+=("${exp}")
        SEEDLIST+=("${seed}")
        SEEN[$key]=1
    fi
}

# Main matrix
if ! ${BASELINES_ONLY}; then
    for feat in "${FEATURES[@]}"; do
        for mod in "${MODALITIES[@]}"; do
            for bb in "${BACKBONES[@]}"; do
                if [[ "${bb}" == "transformer" ]]; then
                    exp="v1_infonce_cinebrain_${mod}_${feat}"
                else
                    case "${mod}" in
                        eeg|fmri)   exp="v1_infonce_cinebrain_${mod}_s4matched_${feat}" ;;
                        both|jdual) exp="v1_infonce_cinebrain_jdual_s4matched_${feat}" ;;
                    esac
                fi
                for s in "${SEEDS[@]}"; do
                    add_exp "${exp}" "${s}"
                done
            done
        done
    done
fi

# Baselines: chance is handled separately. MLP + Linear are training jobs.
if ! ${MAIN_ONLY}; then
    for feat in "${FEATURES[@]}"; do
        # Linear probe (only EEG; fMRI 18926-dim makes 1 linear layer trivial)
        add_exp "v1_infonce_cinebrain_linear_eeg_${feat}" "42"
        # MLP × {eeg,fmri}
        add_exp "v1_infonce_cinebrain_mlp_eeg_${feat}" "42"
        add_exp "v1_infonce_cinebrain_mlp_fmri_${feat}" "42"
    done
fi

# ── Verify configs exist ──
missing=()
for i in "${!EXPERIMENTS[@]}"; do
    cfg="${PROJECT_ROOT}/configs/experiment/${EXPERIMENTS[$i]}.yaml"
    [[ -f "${cfg}" ]] || missing+=("${EXPERIMENTS[$i]}")
done
if [[ ${#missing[@]} -gt 0 ]]; then
    echo -e "${R}Missing experiment configs:${N}"
    printf '  %s\n' "${missing[@]}"
    exit 1
fi

# ── Filter completed (from zip JSONs) ──
declare -A COMPLETED
completed_count=0
list_completed_jsons() {
    local zip_path="$1"
    if command -v unzip >/dev/null 2>&1; then
        unzip -Z1 "${zip_path}" 2>/dev/null | grep "test_results.json$" || true
    elif command -v python3 >/dev/null 2>&1; then
        python3 - "${zip_path}" <<'PY'
import sys
import zipfile

try:
    with zipfile.ZipFile(sys.argv[1]) as zf:
        for name in zf.namelist():
            if name.endswith("test_results.json"):
                print(name)
except Exception:
    pass
PY
    elif command -v python >/dev/null 2>&1; then
        python - "${zip_path}" <<'PY'
import sys
import zipfile

try:
    with zipfile.ZipFile(sys.argv[1]) as zf:
        for name in zf.namelist():
            if name.endswith("test_results.json"):
                print(name)
except Exception:
    pass
PY
    else
        echo "WARN: neither unzip nor python found; cannot read ${zip_path}" >&2
        return 0
    fi
}

if ${SKIP_COMPLETED} && [[ -f "${COMPLETED_INDEX}" ]]; then
    echo -e "${B}Reading completed cells from ${COMPLETED_INDEX}${N}"
    while IFS= read -r line; do
        # Example: outputs/v1/v1_infonce_cinebrain_both_omni_seed42/test_results.json
        run=$(basename "$(dirname "${line}")")
        if [[ -n "${run}" && -z "${COMPLETED[$run]:-}" ]]; then
            COMPLETED["${run}"]=1
            completed_count=$((completed_count + 1))
        fi
    done < <(list_completed_jsons "${COMPLETED_INDEX}")
    echo "  Found ${completed_count} completed runs in zip."
fi

# ── Print plan ──
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${LOG_ROOT}/${TIMESTAMP}"

echo "============================================================"
echo "  CineBrain v1 InfoNCE launcher"
echo "  Backend         : ${BACKEND}"
echo "  Mode            : $(${DRY_RUN} && echo dry-run || echo run)"
echo "  Backbones       : ${BACKBONES[*]}"
echo "  Modalities      : ${MODALITIES[*]}"
echo "  Features        : ${FEATURES[*]}"
echo "  Seeds           : ${SEEDS[*]}"
echo "  Baselines-only  : ${BASELINES_ONLY}"
echo "  Main-only       : ${MAIN_ONLY}"
echo "  Include chance  : ${INCLUDE_CHANCE}"
echo "  Skip completed  : ${SKIP_COMPLETED}"
echo "  Output root     : ${OUTPUT_ROOT}"
echo "  Log dir         : ${LOG_DIR}"
echo "  Total jobs      : ${#EXPERIMENTS[@]}"
echo "============================================================"

idx=0
queued=()
for i in "${!EXPERIMENTS[@]}"; do
    exp="${EXPERIMENTS[$i]}"
    seed="${SEEDLIST[$i]}"
    run_name="${exp}_seed${seed}"
    if ${SKIP_COMPLETED} && [[ -n "${COMPLETED[$run_name]:-}" ]]; then
        echo -e "  ${Y}[skip]${N}  ${run_name}  (completed)"
        continue
    fi
    idx=$((idx + 1))
    queued+=("${i}")
    printf "  %3d. %s  seed=%s\n" "$idx" "${exp}" "${seed}"
done
echo "  Queued: ${#queued[@]}/${#EXPERIMENTS[@]}"
echo "============================================================"

# ── Setup runtime ──
setup_runtime() {
    cd "${PROJECT_ROOT}"
    export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
    export WANDB_MODE
    if [[ -n "${CONDA_ENV}" ]]; then
        eval "$(conda shell.bash hook)"
        conda activate "${CONDA_ENV}"
    fi
}

train_command() {
    local exp="$1" seed="$2"
    local out="${OUTPUT_ROOT}/${exp}_seed${seed}"

    # train.py reads precision from cfg.trainer.precision (Lightning style),
    # so the accelerate --mixed_precision flag is NOT enough — also inject a
    # Hydra override when TRAINER_PRECISION is set (e.g. "bf16-mixed" on A100).
    local extra_hydra=""
    if [[ -n "${TRAINER_PRECISION:-}" ]]; then
        extra_hydra=" trainer.precision=${TRAINER_PRECISION}"
    fi

    printf 'accelerate launch --num_processes=%q --mixed_precision=%q tools/train.py experiment=%q seed=%q paths.output_dir=%q%s' \
        "${NUM_PROCESSES}" "${MIXED_PRECISION}" "${exp}" "${seed}" "${out}" "${extra_hydra}"
}

chance_command() {
    local feat="$1"
    local exp="v1_infonce_cinebrain_eeg_${feat}"   # use any cell for data config
    local out="${OUTPUT_ROOT}/_chance_baseline_${feat}"
    printf 'python tools/eval_chance_baseline.py experiment=%q +output_dir=%q' "${exp}" "${out}"
}

run_local() {
    mkdir -p "${LOG_DIR}"
    setup_runtime
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

    for i in "${queued[@]}"; do
        exp="${EXPERIMENTS[$i]}"
        seed="${SEEDLIST[$i]}"
        run_name="${exp}_seed${seed}"
        log_file="${LOG_DIR}/${run_name}.log"
        echo -e "${G}>> Running ${run_name}${N}"
        if ${DRY_RUN}; then
            echo "   Would run: $(train_command "${exp}" "${seed}")"
            continue
        fi
        {
            echo "Started: $(date)"
            echo "Host   : $(hostname)"
            echo "Exp    : ${exp} seed=${seed}"
            eval "$(train_command "${exp}" "${seed}")"
            echo "Finished: $(date)"
        } 2>&1 | tee "${log_file}"
    done

    if ${INCLUDE_CHANCE}; then
        for feat in "${FEATURES[@]}"; do
            log_file="${LOG_DIR}/_chance_${feat}.log"
            echo -e "${B}>> Chance baseline (${feat})${N}"
            if ${DRY_RUN}; then
                echo "   Would run: $(chance_command "${feat}")"
                continue
            fi
            eval "$(chance_command "${feat}")" 2>&1 | tee "${log_file}"
        done
    fi
}

slurm_directives() {
    [[ -n "${SLURM_ACCOUNT}" ]] && echo "#SBATCH --account=${SLURM_ACCOUNT}"
    [[ -n "${SLURM_QOS}" ]] && echo "#SBATCH --qos=${SLURM_QOS}"
    [[ -n "${SLURM_PARTITION}" ]] && echo "#SBATCH --partition=${SLURM_PARTITION}"
}

submit_slurm() {
    mkdir -p "${LOG_DIR}"
    local previous_job=""
    for i in "${queued[@]}"; do
        exp="${EXPERIMENTS[$i]}"
        seed="${SEEDLIST[$i]}"
        run_name="${exp}_seed${seed}"
        log_file="${LOG_DIR}/${run_name}.%j.log"
        local dep=()
        [[ -n "${previous_job}" ]] && dep=(--dependency="afterok:${previous_job}")
        echo -e "${G}>> Queueing ${run_name}${N}"
        if ${DRY_RUN}; then
            echo "   Would submit: sbatch ${dep[*]:-} --job-name=cb_${run_name}"
            echo "   Would run   : $(train_command "${exp}" "${seed}")"
            continue
        fi
        local job_id
        job_id=$(sbatch --parsable "${dep[@]}" <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=cb_${run_name}
#SBATCH --time=${SLURM_TIME}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=${GPUS_PER_JOB}
#SBATCH --cpus-per-task=${CPUS_PER_TASK}
#SBATCH --output=${log_file}
#SBATCH --error=${log_file}
$(slurm_directives)

set -euo pipefail
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:\${PYTHONPATH:-}"
export WANDB_MODE="${WANDB_MODE}"
[[ -n "${CONDA_ENV}" ]] && { eval "\$(conda shell.bash hook)"; conda activate "${CONDA_ENV}"; }
echo "Started: \$(date) | Job ID: \${SLURM_JOB_ID} | Host: \$(hostname)"
echo "Exp: ${exp} | Seed: ${seed}"
$(train_command "${exp}" "${seed}")
echo "Finished: \$(date)"
EOF
)
        echo "   Job ID: ${job_id}"
        previous_job="${job_id}"
    done

    if ${INCLUDE_CHANCE}; then
        for feat in "${FEATURES[@]}"; do
            local dep=()
            [[ -n "${previous_job}" ]] && dep=(--dependency="afterok:${previous_job}")
            local log_file="${LOG_DIR}/_chance_${feat}.%j.log"
            echo -e "${B}>> Queueing chance (${feat})${N}"
            if ${DRY_RUN}; then
                echo "   Would run: $(chance_command "${feat}")"
                continue
            fi
            local job_id
            job_id=$(sbatch --parsable "${dep[@]}" <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=cb_chance_${feat}
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --output=${log_file}
#SBATCH --error=${log_file}
$(slurm_directives)

set -euo pipefail
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:\${PYTHONPATH:-}"
$(chance_command "${feat}")
EOF
)
            previous_job="${job_id}"
            echo "   Job ID: ${job_id}"
        done
    fi
}

if [[ "${BACKEND}" == "slurm" ]]; then
    submit_slurm
else
    run_local
fi

echo -e "${G}All done.${N}"
