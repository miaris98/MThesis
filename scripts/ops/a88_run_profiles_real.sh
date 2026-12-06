#!/usr/bin/env bash
# A88 with the real checkpoints, on the RTX 5090 box: the five policies back to back, protocol defaults, MLflow on, sha256 on.
# Each run works on a fresh copy of /workspace/real (checked byte-for-byte), because the trainer can write model_epoch files
# next to the detector it loads.
cd /workspace/MThesis || exit 1
export MTHESIS_EXP_ROOT=/workspace/EXP
export MLFLOW_ALLOW_FILE_STORE=true
OUT=/workspace/EXP/profile_real_2026-11-26
PY=/venv/main/bin/python
SRC=/workspace/real
W=/workspace/run_real
mkdir -p "$OUT"

fresh() {
  rm -rf "$W" && cp -r "$SRC" "$W" || return 1
  for f in e15/model_epoch_015.pth e15/frozen_backbone.pth r0ftf/model_epoch_030.pth r1/model_epoch_030.pth r1/detector_best.pt r1w4/model_epoch_030.pth a86/snapshot_003.pth; do
    cmp -s "$SRC/$f" "$W/$f" || { echo "COPY MISMATCH $f"; return 1; }
  done
  return 0
}

run() {
  name=$1; shift
  echo "=== $name $(date -u +%H:%M:%S)"
  fresh || { echo "copy failed for $name"; return 1; }
  $PY scripts/analysis/profile_policies.py --policy "$name" --synthetic --device cuda --batch 8 32 --out "$OUT" "$@" > "$OUT/$name.log" 2>&1
  echo "exit=$? $(date -u +%H:%M:%S)"
  grep -E "Traceback|Error" "$OUT/$name.log" | head -3
}

run e15 --checkpoint $W/e15/model_epoch_015.pth --frozen-backbone $W/e15/frozen_backbone.pth
run r0ftf --checkpoint $W/r0ftf/model_epoch_030.pth --frozen-backbone $W/e15/frozen_backbone.pth
run a86_tfpp_cam --checkpoint $W/a86/snapshot_003.pth
run r1 --checkpoint $W/r1/model_epoch_030.pth --frozen-backbone $W/e15/frozen_backbone.pth --detector $W/r1/detector_best.pt --controller brake
run r1w4 --checkpoint $W/r1w4/model_epoch_030.pth --frozen-backbone $W/e15/frozen_backbone.pth --detector $W/r1/detector_best.pt
echo ALL_DONE $(date -u +%H:%M:%S)
