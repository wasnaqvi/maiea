#!/bin/bash
# Equilibrium vs photochemistry for the Patchwork planets on Fir:
#   bash ~/aster/maiea/scripts/platon/submit_photochem.sh            # dry run
#   bash ~/aster/maiea/scripts/platon/submit_photochem.sh --submit
# Submits photochem_grid.sbatch as an array (one CPU task per planet with
# a PLATON eq run) and photochem_spectra.sbatch (one H100) to start when
# the array has finished. Planets whose grid is complete are skipped
# (FORCE=1 reruns; EXTRA passes options to photochem_grid.py). Submit with
# no venv active, after setup_photochem_fir.sh.
set -euo pipefail
REPO="${REPO:-$HOME/aster/maiea}"
CODE="${CODE:-$REPO/scripts/platon}"
OUT="${OUT:-$HOME/scratch/photochem}"
N_MODELS="${N_MODELS:-48}"
slugs=()
for s in $(ls -d "$HOME"/scratch/platon/*/eq/summary.json 2>/dev/null | awk -F/ '{print $(NF-2)}'); do
    n=$( (ls "$OUT/$s"/Z*.npz 2>/dev/null || true) | wc -l)
    if [ "${FORCE:-0}" != 1 ] && [ "$n" -ge "$N_MODELS" ]; then
        echo "skip $s ($n models)"; continue
    fi
    slugs+=("$s")
done
[ ${#slugs[@]} -gt 0 ] || { echo "nothing to run"; exit 0; }
list=$(IFS=,; echo "${slugs[*]}")
echo "grid: ${#slugs[@]} planets: $list"
extra="${EXTRA:-}"
[ "${FORCE:-0}" = 1 ] && extra="$extra --force"
if [ "${1:-}" != --submit ]; then
    echo "dry run; add --submit"; exit 0
fi
cd "$HOME/scratch"
jid=$(SLUGS="$list" REPO="$REPO" CODE="$CODE" EXTRA="$extra" sbatch --parsable --export=ALL \
      --array=0-$((${#slugs[@]} - 1)) "$CODE/photochem_grid.sbatch")
echo "grid array: $jid"
sid=$(REPO="$REPO" CODE="$CODE" sbatch --parsable --export=ALL --dependency=afterany:"$jid" \
      "$CODE/photochem_spectra.sbatch")
echo "spectra: $sid (after $jid)"
