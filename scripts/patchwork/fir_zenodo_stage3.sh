#!/bin/bash
#SBATCH --account=def-ncowan
#SBATCH --job-name=pw_zenodo_stage3
#SBATCH --time=03:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --output=%x-%j.out
#
# Patchwork I Zenodo release, part 2: things that exist only on Fir.
#   1. Stage 3 spectral time series (*_spectra_fullres.fits) for every survey visit
#   2. Observation log: every uncal file used, with size and SHA256
#   3. Software versions (pip freeze, CRDS context) of the reduction/fit environment
#
# Run:   cd ~/aster/maiea && sbatch scripts/patchwork/fir_zenodo_stage3.sh
# Then on the Mac:
#   rsync -av fir:~/scratch/patchwork_zenodo/ /Users/wasi/Patchwork_v17_products/zenodo_release_v1_fir/
set -euo pipefail

OUT=${OUT:-$HOME/scratch/patchwork_zenodo}
# Search both places the products have lived (scratch, and the purge-safe copy on /project).
ROOTS=("$HOME/scratch/patchwork" "/project/def-ncowan/wasi/patchwork" "/project/def-ncowan/wasi")
mkdir -p "$OUT/stage3" "$OUT/provenance"

# Fir slug, visit, release slug. TOI-270 d's transits sit in the c (o016) and b (o017) exposures.
VISITS="
K2_18_b o001 K2_18_b
K2_18_b o004 K2_18_b
K2_18_b o005 K2_18_b
K2_18_b o007 K2_18_b
TOI_4336_A_b o002 TOI_4336_A_b
TOI_1231_b o002 TOI_1231_b
TOI_1468_c o008 TOI_1468_c
LTT_3780_c o005 LTT_3780_c
TOI_270_c o016 TOI_270_c_d
TOI_270_b o017 TOI_270_b_d
TOI_776_c o003 TOI_776_c
TOI_776_c o004 TOI_776_c
TOI_776_b o005 TOI_776_b
TOI_776_b o006 TOI_776_b
GJ_1214_b o018 GJ_1214_b
GJ_1214_b o019 GJ_1214_b
HD_15337_c o018 HD_15337_c
HD_15337_c o019 HD_15337_c
TOI_836_01 o008 TOI_836_c
GJ_9827_d o010 GJ_9827_d
GJ_9827_d o091 GJ_9827_d
HIP_9618_b o003 HIP_9618_b
TOI_451_d o007 TOI_451_d
GJ_3090_b o013 GJ_3090_b
GJ_3090_b o014 GJ_3090_b
TOI_451_c o015 TOI_451_c
HD_15337_b o017 HD_15337_b
TOI_125_b o101 TOI_125_b
"

find_red() {  # $1 slug, $2 visit -> reductions dir
  for r in "${ROOTS[@]}"; do
    [ -d "$r/$1/reductions/$2" ] && { echo "$r/$1/reductions/$2"; return; }
  done
}

LOG="$OUT/provenance/observation_log.tsv"
printf "release_slug\tfir_slug\tvisit\tdetector\tfile\tbytes\tsha256\n" > "$LOG"
MISSING="$OUT/provenance/MISSING.txt"; : > "$MISSING"

echo "$VISITS" | while read -r slug visit rel; do
  [ -z "$slug" ] && continue
  red=$(find_red "$slug" "$visit")
  if [ -z "$red" ]; then echo "$slug $visit: no reductions dir" | tee -a "$MISSING"; continue; fi
  for det in nrs1 nrs2; do
    s3=$(find "$red" -path "*$det*" -name '*_spectra_fullres.fits' 2>/dev/null | head -1)
    [ -z "$s3" ] && s3=$(find "$red" -iname "*${det}*_spectra_fullres.fits" 2>/dev/null | head -1)
    if [ -z "$s3" ]; then echo "$slug $visit $det: no Stage 3 spectra" | tee -a "$MISSING"; else
      d="$OUT/stage3/$rel/$visit/$det"; mkdir -p "$d"
      cp -p "$s3" "$d/"
      # exoTEDRF centroid/trace tables, if the reduction wrote any
      find "$(dirname "$s3")" -maxdepth 1 \( -iname '*centroid*' -o -iname '*trace*' \) -type f \
        -exec cp -p {} "$d/" \; 2>/dev/null || true
    fi
    # Observation log: the uncal segments behind this visit/detector
    find -L "$red" "$(dirname "$red")/../raw/$visit" "$(dirname "$red")/../uncal/$visit" \
         -iname "jw*${det}*_uncal.fits" 2>/dev/null | sort -u | while read -r u; do
      printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$rel" "$slug" "$visit" "${det^^}" "$(basename "$u")" \
        "$(stat -c %s "$u")" "$(sha256sum "$u" | cut -d' ' -f1)" >> "$LOG"
    done
  done
done

# If the uncal files are not under the reductions tree, fall back to a name-only search.
if [ "$(wc -l < "$LOG")" -le 1 ]; then
  echo "No uncal files next to the reductions; searching all roots (names, sizes, hashes)..."
  for r in "${ROOTS[@]}"; do
    find -L "$r" -name 'jw*_uncal.fits' 2>/dev/null
  done | sort -u | while read -r u; do
    printf "?\t?\t?\t?\t%s\t%s\t%s\n" "$(basename "$u")" "$(stat -c %s "$u")" \
      "$(sha256sum "$u" | cut -d' ' -f1)" >> "$LOG"
  done
fi

# Software versions of the environment used for reduction and fits
{
  echo "# Fir environment at packaging: $(date -Iseconds)"
  echo "# python: $(python --version 2>&1)"
  python -c "import jwst; print('jwst', jwst.__version__)" 2>/dev/null || true
  python -c "import crds; print('crds', crds.__version__)" 2>/dev/null || true
  echo "CRDS_CONTEXT=${CRDS_CONTEXT:-unset}"
  grep -rh "CRDS_CONTEXT *=" ~/aster/maiea/aster_toolkit/data_reduction/exotedrf.py 2>/dev/null | head -1
  echo "maiea commit: $(git -C ~/aster/maiea rev-parse HEAD 2>/dev/null)"
  echo; pip freeze 2>/dev/null
} > "$OUT/provenance/software_versions_fir.txt"

# One zip per planet (FITS are already compact; store, don't recompress)
cd "$OUT/stage3"
for rel in */; do
  rel=${rel%/}
  zip -r -0 -q "$OUT/patchwork_v1_stage3_${rel}.zip" "$rel"
done
cd "$OUT"
sha256sum patchwork_v1_stage3_*.zip > provenance/stage3_checksums.sha256
du -sh "$OUT"/patchwork_v1_stage3_*.zip
echo "Missing items (empty = none):"; cat "$MISSING"
echo "Observation log rows: $(($(wc -l < "$LOG") - 1))"
