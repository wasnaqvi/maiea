#!/bin/bash
# Photochem kinetics grid, one array task per planet (CPU only). Submitted
# by submit_photochem.sh; by hand:
#   cd ~/scratch && SLUGS=GJ_1214_b,K2_18_b sbatch --export=ALL --array=0-1 \
#       ~/aster/maiea/scripts/platon/photochem_grid.sbatch
# Needs setup_photochem_fir.sh first (image, network, stellar spectra).
# Optional: EXTRA (more photochem_grid.py options), REPO (code tree).
#SBATCH --job-name=photochem_grid
#SBATCH --account=def-ncowan
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=%x_%A_%a.out

set -uo pipefail
: "${SLUGS:?set SLUGS, a comma list of planet slugs}"
REPO="${REPO:-$HOME/aster/maiea}"
CODE="${CODE:-$REPO/scripts/platon}"
slugs=(${SLUGS//,/ })
SLUG="${slugs[$SLURM_ARRAY_TASK_ID]}"
echo "=== $SLUG $(date -Is) on $(hostname)"
# shellcheck disable=SC2086
~/bin/photochem-python "$CODE/photochem_grid.py" "$SLUG" \
    --params "$REPO/scripts/patchwork/planet_params_v17.csv" \
    --workers "$SLURM_CPUS_PER_TASK" ${EXTRA:-}
echo "=== done $(date -Is)"
