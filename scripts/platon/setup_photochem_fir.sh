#!/bin/bash
# One-time Photochem setup on Fir, on a LOGIN node (needs the internet):
#   bash ~/aster/maiea/scripts/platon/setup_photochem_fir.sh
# 1. builds the Apptainer image (photochem.def) in the login node's /tmp
#    (extracting onto Lustre crawls) and copies it to /project;
# 2. installs ~/bin/photochem-python;
# 3. writes the reaction network and every planet's MUSCLES stellar
#    spectrum (photochem_grid.py --prepare --all); compute nodes have no
#    internet.
# Rebuilding the image is a deliberate upgrade: never mix grids across
# Photochem versions.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DEST=/project/def-ncowan/wasi/photochem
SIF="$DEST/photochem-0.9.3.sif"
mkdir -p "$DEST"
if [ ! -f "$SIF" ]; then
    module load apptainer/1.4.5
    tmp=$(mktemp -d /tmp/photochem_build.XXXX)
    APPTAINER_TMPDIR="$tmp" APPTAINER_CACHEDIR="$tmp/cache" \
        apptainer build --fakeroot "$tmp/image.sif" "$HERE/photochem.def"
    cp "$tmp/image.sif" "$SIF"
    cp "$HERE/photochem.def" "$DEST/"
    rm -rf "$tmp"
fi
mkdir -p ~/bin
cp "$HERE/photochem-python" ~/bin/ && chmod +x ~/bin/photochem-python
~/bin/photochem-python "$HERE/photochem_grid.py" --prepare --all \
    --params "$HERE/../patchwork/planet_params_v17.csv"
echo "photochem ready: $SIF"
