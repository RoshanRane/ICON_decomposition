# Sourced by every experiments/*/script_*.sh: the only place with environment-specific names and paths.
# Override any variable in your shell or in experiments/_env.local.sh (untracked, sourced last).
_ICON_EXP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ICON_ROOT="$(dirname "${_ICON_EXP_ROOT}")"

# conda environments (a name or a prefix path; see environment/)
export ICON_ENV="${ICON_ENV:-icon}"          # all experiments (Python 3.12)
export ICON_R_ENV="${ICON_R_ENV:-icon-r}"    # Exp 3: conditional-independence tests in R
export FHHI_ENV="${FHHI_ENV:-fhhi}"          # Exp 2: attacked-dataset generation + VGG-16 training (Python 3.10)

# external code (not vendored; see README): ToyBrains v1.1.0 and the ISIC training fork at tag icon-v1.0.0
export TOYBRAINS_DIR="${TOYBRAINS_DIR:-${ICON_ROOT}/external/toybrains}"
export FHHI_REPO="${FHHI_REPO:-${ICON_ROOT}/external/medical-ai-safety}"

# Exp 3 only: directory with the upstream UK Biobank tables / h5 inputs (default: experiments/neuroimaging/dataset/UKBB_2020)
# export ICON_UKB_SRC=/path/to/UKBB_2020

# extra options for every sbatch call (for example an account or e-mail notification options)
export ICON_SBATCH_OPTS="${ICON_SBATCH_OPTS:-}"

[ -f "${_ICON_EXP_ROOT}/_env.local.sh" ] && source "${_ICON_EXP_ROOT}/_env.local.sh"

# icon_activate <env name|prefix>: activate a conda env. The LD_LIBRARY_PATH line avoids
# 'GLIBCXX_3.4.29 not found' when torch is imported on compute nodes with an old system libstdc++.
icon_activate() {
    eval "$(conda shell.bash hook)"
    conda activate "$1"
    export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
}
