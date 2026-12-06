#!/usr/bin/env bash
# A88 on the box: the five policies back to back on one GPU, with the protocol defaults (20 warm-up steps, 200 measured x 3 repeats,
# inference 300 iterations, extra inference batches 8 and 32), MLflow on, stand-in weights (see make_random_ckpts.py).
cd /workspace/MThesis || exit 1
export MTHESIS_EXP_ROOT=/workspace/EXP
export MLFLOW_ALLOW_FILE_STORE=true
OUT=/workspace/EXP/profile_2026-11-26
mkdir -p "$OUT"
PY=/venv/main/bin/python
C=/workspace/ckpt
FB=$C/frozen_backbone.pth
run() {
  name=$1; shift
  echo "=== $name $(date -u +%H:%M:%S)"
  $PY scripts/analysis/profile_policies.py --policy "$name" --synthetic --device cuda --batch 8 32 --no-sha256 --out "$OUT" "$@" > "$OUT/$name.log" 2>&1
  echo "exit=$? $(date -u +%H:%M:%S)"
  grep -E "Traceback|Error" "$OUT/$name.log" | head -3
}
run r0ftf    --checkpoint $C/r0ftf/model_epoch_030.pth --frozen-backbone $FB
run e15      --checkpoint $C/e15/model_epoch_015.pth   --frozen-backbone $FB
run a86_tfpp_cam --checkpoint $C/a86/snapshot_003.pth
run r1       --checkpoint $C/r1/model_epoch_030.pth    --frozen-backbone $FB --detector $C/r1/detector_best.pt --object-pca-basis $C/r1/obj_pca_basis.pt --controller brake
run r1w4     --checkpoint $C/r1w4/model_epoch_030.pth  --frozen-backbone $FB --detector $C/r1/detector_best.pt --object-pca-basis $C/r1/obj_pca_basis.pt
echo ALL_DONE $(date -u +%H:%M:%S)
