#!/bin/bash
#SBATCH --job-name=crb_figures
#SBATCH --output=crb_figures.%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --partition=standard
#SBATCH --account=quinnlab
#SBATCH --time=36:00:00
#SBATCH --mem=16G
#SBATCH --export=NONE

set -euo pipefail

if (( $# != 3 )); then
    printf 'Usage: sbatch run_figures_rivanna.sbatch /absolute/path/to/python /absolute/data/root /absolute/new/output\n' >&2
    exit 1
fi

FIGURE_PYTHON="$1"
FIGURE_DATA_ROOT="$2"
FIGURE_OUTPUT_DIR="$3"
FIGURE_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [[ ! -x "$FIGURE_PYTHON" ]]; then
    printf 'Python is missing or not executable: %s\n' "$FIGURE_PYTHON" >&2
    exit 1
fi

unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1

"$FIGURE_PYTHON" -u "$FIGURE_SCRIPT_DIR/reproduce_figures.py" \
    --data-root "$FIGURE_DATA_ROOT" --output-dir "$FIGURE_OUTPUT_DIR"
