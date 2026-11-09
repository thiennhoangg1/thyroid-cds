set -euo pipefail
: "${PHYSIONET_USER:?set PHYSIONET_USER to your PhysioNet username}"
BASE="https://physionet.org/files/mimiciii/1.4"
TABLES=(PATIENTS ADMISSIONS D_LABITEMS DIAGNOSES_ICD LABEVENTS PRESCRIPTIONS)
DEST="$(cd "$(dirname "$0")/.." && pwd)/data/raw"
mkdir -p "$DEST" && cd "$DEST"

urls=("$BASE/SHA256SUMS.txt")
for t in "${TABLES[@]}"; do urls+=("$BASE/$t.csv.gz"); done
wget -N -c -x -nH --cut-dirs=1 --user "$PHYSIONET_USER" --ask-password "${urls[@]}"

cd mimiciii/1.4
pattern=$(IFS='|'; echo "${TABLES[*]}")
grep -E " ($pattern)\.csv\.gz$" SHA256SUMS.txt | awk '{print $1"  "$2}' | shasum -a 256 -c --quiet && echo "Checksums OK"
echo "Downloaded to $DEST/mimiciii/1.4"
echo "Next: python -m thyroid_cds.build --mimic-root data/raw/mimiciii/1.4"
