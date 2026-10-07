#!/usr/bin/env bash
# Open-access MIMIC-IV demo (100 patients, no credentialing needed).
# Same schema as full MIMIC-IV — use it to develop and test the pipeline.
set -euo pipefail
cd "$(dirname "$0")/../data/raw"
wget -r -N -c -np -nH --cut-dirs=1 -R "index.html*" https://physionet.org/files/mimic-iv-demo/2.2/
rm -f robots.txt
cd mimic-iv-demo/2.2 && awk '{print $1"  "$2}' SHA256SUMS.txt | shasum -a 256 -c --quiet && echo "Checksums OK"
