#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --time=0:10:00
#SBATCH --mem=8GB
#SBATCH --job-name=test_bo
set -euo pipefail

# Run locally by default. A submitted SLURM job starts at the repository root.
repo="${POLYMOX_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}}"
cd "$repo"
if [[ -n "${POLYMOX_SIMG:-}" ]]; then
    : "${POLYMOX_OVERLAY:?Set POLYMOX_OVERLAY for Singularity}"
    exec singularity exec --overlay "$POLYMOX_OVERLAY" "$POLYMOX_SIMG" /bin/bash -ec '
        source /ext3/env.sh
        export PYTHONUSERBASE=/ext3/python_packages
        export PATH="$PYTHONUSERBASE/bin:$PATH"
        export PYTHONPATH="$PYTHONUSERBASE/lib/python3.12/site-packages:${PYTHONPATH:-}"
        exec python3 scripts/utilities/screen_candidates.py "$@"
    ' screening "$@"
fi
exec python3 scripts/utilities/screen_candidates.py "$@"
