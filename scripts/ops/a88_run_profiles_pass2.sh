#!/usr/bin/env bash
# A88 on the box, second pass for the three policies that did not finish: a86 (TF++), r1 and r1w4. Each run works on a fresh copy of the
# stand-in folder (the trainer can write model_epoch_*.pth next to the detector it loads), and every file is checked before the run.
cd /workspace/MThesis || exit 1
export MTHESIS_EXP_ROOT=/workspace/EXP
export MLFLOW_ALLOW_FILE_STORE=true
OUT=/workspace/EXP/profile_2026-11-26
PY=/venv/main/bin/python
MASTER=/workspace/ckpt
WORK=/workspace/run_work
mkdir -p "$OUT"
echo "=== rebuild stand-ins $(date -u +%H:%M:%S)"
if $PY /workspace/make_random_ckpts.py > /workspace/make_b.log 2>&1; then echo built; else echo BUILD_FAILED; tail -3 /workspace/make_b.log; exit 1; fi

fresh_copy() {
  rm -rf "$WORK" && mkdir -p "$WORK" && cp -r "$MASTER"/. "$WORK"/
  $PY - "$WORK" <<'PY'
import sys, glob, zipfile
w = sys.argv[1]
files = glob.glob(w + "/**/*.pth", recursive=True) + glob.glob(w + "/**/*.pt", recursive=True)
bad = [f for f in files if zipfile.ZipFile(f).testzip() is not None]
print("checked", len(files), "files; bad:", bad)
sys.exit(1 if bad else 0)
PY
}

echo "=== a86_tfpp_cam $(date -u +%H:%M:%S)"
fresh_copy || { echo "CORRUPT a86 copy"; exit 1; }
$PY scripts/analysis/profile_policies.py --policy a86_tfpp_cam --synthetic --device cuda --batch 8 32 --no-sha256 --out "$OUT" \
  --checkpoint $WORK/a86/snapshot_003.pth > "$OUT/a86_tfpp_cam.log" 2>&1; echo "exit=$? $(date -u +%H:%M:%S)"; grep -E "Traceback|Error" "$OUT/a86_tfpp_cam.log" | head -3

echo "=== r1 $(date -u +%H:%M:%S)"
fresh_copy || { echo "CORRUPT r1 copy"; exit 1; }
$PY scripts/analysis/profile_policies.py --policy r1 --synthetic --device cuda --batch 8 32 --no-sha256 --out "$OUT" \
  --checkpoint $WORK/r1/model_epoch_030.pth --frozen-backbone $WORK/frozen_backbone.pth \
  --detector $WORK/r1/detector_best.pt --object-pca-basis $WORK/r1/obj_pca_basis.pt --controller brake > "$OUT/r1.log" 2>&1; echo "exit=$? $(date -u +%H:%M:%S)"; grep -E "Traceback|Error" "$OUT/r1.log" | head -3

echo "=== r1w4 $(date -u +%H:%M:%S)"
fresh_copy || { echo "CORRUPT r1w4 copy"; exit 1; }
$PY scripts/analysis/profile_policies.py --policy r1w4 --synthetic --device cuda --batch 8 32 --no-sha256 --out "$OUT" \
  --checkpoint $WORK/r1w4/model_epoch_030.pth --frozen-backbone $WORK/frozen_backbone.pth \
  --detector $WORK/r1/detector_best.pt --object-pca-basis $WORK/r1/obj_pca_basis.pt > "$OUT/r1w4.log" 2>&1; echo "exit=$? $(date -u +%H:%M:%S)"; grep -E "Traceback|Error" "$OUT/r1w4.log" | head -3
echo ALL_DONE $(date -u +%H:%M:%S)
