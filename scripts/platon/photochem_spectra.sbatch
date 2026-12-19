#!/bin/bash
# PLATON spectra of the Photochem grid, fitted to the data
# (photochem_spectra.py), every planet with a grid, on one H100. Submitted
# by submit_photochem.sh after the grid array; by hand:
#   cd ~/scratch && sbatch ~/aster/maiea/scripts/platon/photochem_spectra.sbatch
# Optional: SLUGS (comma list instead of --all), EXTRA, REPO.
#SBATCH --job-name=photochem_spectra
#SBATCH --account=def-ncowan
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.out

set -uo pipefail
REPO="${REPO:-$HOME/aster/maiea}"
CODE="${CODE:-$REPO/scripts/platon}"
nvidia-smi -L
if ! ~/bin/platon-python -c "import sys, jax; sys.exit(jax.default_backend() != 'gpu')" \
        >/dev/null 2>&1; then
    echo "GPU unusable on $(hostname); resubmit with --exclude=$(hostname -s)" >&2
    exit 3
fi
if [ -n "${SLUGS:-}" ]; then targets="${SLUGS//,/ }"; else targets="--all"; fi
# shellcheck disable=SC2086
~/bin/platon-python "$CODE/photochem_spectra.py" $targets \
    --params "$REPO/scripts/patchwork/planet_params_v17.csv" ${EXTRA:-}
