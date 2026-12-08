#!/usr/bin/env bash
# Download and unpack the Zenodo archive (simulation data, trained models, predictions) into the repository root.
#
#   bash tools/download_zenodo.sh [data|checkpoints|predictions ...]
#
# Zenodo record 24961262, DOI 10.5281/zenodo.24961262.
#
# Without a part list all three archives are fetched: RheOFormer_data.zip (data/, ~2.6 GB),
# RheOFormer_checkpoints.zip (checkpoints/) and RheOFormer_predictions.zip (predictions/).
set -euo pipefail
cd "$(dirname "$0")/.."
record=24961262
parts=("${@:-data checkpoints predictions}")
for part in ${parts[@]}; do
  file="RheOFormer_${part}.zip"
  curl -L --fail -o "$file" "https://zenodo.org/records/${record}/files/${file}?download=1"
  unzip -q -o "$file" && rm "$file"
done
# Check the simulation files against data/MANIFEST.csv
if [ -d data/contraction_oldroydb ]; then
  tail -n +2 data/MANIFEST.csv | awk -F, '{print $5"  data/"$1}' | sha256sum --check --quiet && echo "data: all checksums OK"
fi
