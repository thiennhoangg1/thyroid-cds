#!/usr/bin/env bash
# Full MIMIC-IV (credentialed). Requires an approved PhysioNet account that has
# signed the MIMIC-IV data use agreement. Only hosp/ is needed (~8 GB); pass
# --all to also fetch icu/.
#
#   PHYSIONET_USER=yourname scripts/download_mimic.sh
set -euo pipefail
VERSION="${MIMIC_VERSION:-3.1}"
: "${PHYSIONET_USER:?set PHYSIONET_USER to your PhysioNet username}"
BASE="https://physionet.org/files/mimiciv/${VERSION}"
DEST="$(dirname "$0")/../data/raw"
mkdir -p "$DEST" && cd "$DEST"

if [[ "${1:-}" == "--all" ]]; then
  wget -r -N -c -np -nH --cut-dirs=1 -R "index.html*" --user "$PHYSIONET_USER" --ask-password "$BASE/"
else
  for f in patients admissions d_labitems diagnoses_icd d_icd_diagnoses labevents prescriptions omr; do
    wget -N -c -x -nH --cut-dirs=1 --user "$PHYSIONET_USER" --ask-password "$BASE/hosp/$f.csv.gz"
  done
  wget -N -c -x -nH --cut-dirs=1 --user "$PHYSIONET_USER" --ask-password "$BASE/SHA256SUMS.txt"
fi
echo "Downloaded to $DEST/mimiciv/$VERSION"
