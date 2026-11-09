set -euo pipefail
cd "$(dirname "$0")/../data/raw"
which="${1:-both}"

if [[ "$which" != "iii" ]]; then
  wget -r -N -c -np -nH --cut-dirs=1 -R "index.html*" https://physionet.org/files/mimic-iv-demo/2.2/
  rm -f robots.txt
  (cd mimic-iv-demo/2.2 && awk '{print $1"  "$2}' SHA256SUMS.txt | shasum -a 256 -c --quiet && echo "MIMIC-IV demo checksums OK")
fi
if [[ "$which" != "iv" ]]; then
  mkdir -p mimic-iii-demo/1.4 && cd mimic-iii-demo/1.4
  for t in PATIENTS ADMISSIONS D_LABITEMS DIAGNOSES_ICD LABEVENTS PRESCRIPTIONS; do
    wget -q -N "https://physionet.org/files/mimiciii-demo/1.4/$t.csv"
  done
  echo "MIMIC-III demo downloaded"
fi
