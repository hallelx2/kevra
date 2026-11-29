#!/bin/sh
# Upload stage 2's inputs to Kaggle as private datasets, from the VM. Run from the repo root on the VM:
#   sh scripts/kaggle/kevra2/upload_data.sh
# sdm-kevra-s2  the Kevra export with the interest column (scripts/kaggle/export_kevra.py --gmail include),
#               plus decision.py and metrics.py
# sdm-kevra-w1  the stage 1 weights, kevra_stage1.pt
# Both hold the author's mail or a model trained on it: private only, deleted with every kernel version and
# output that read them once stage 2 is done (training-plan.md section 9).
set -e
U=${KAGGLE_USERNAME:-oludelehalleluyah}
K=~/venv/bin/kaggle
D=~/data/kaggle
cp mailrow/decision.py mailrow/metrics.py $D/sdm-kevra-s2/
printf '{"title": "sdm-kevra-s2 private", "id": "%s/sdm-kevra-s2", "licenses": [{"name": "other"}]}' "$U" > $D/sdm-kevra-s2/dataset-metadata.json
mkdir -p $D/sdm-kevra-w1
ln -f ~/kevra_full_out/kevra_stage1.pt $D/sdm-kevra-w1/kevra_stage1.pt
printf '{"title": "sdm-kevra-w1 private", "id": "%s/sdm-kevra-w1", "licenses": [{"name": "other"}]}' "$U" > $D/sdm-kevra-w1/dataset-metadata.json
for name in sdm-kevra-s2 sdm-kevra-w1; do
  if $K datasets status $U/$name >/dev/null 2>&1; then
    $K datasets version -p $D/$name -m "stage 2 inputs" -q
  else
    $K datasets create -p $D/$name -q
  fi
  echo "$name uploaded"
done
