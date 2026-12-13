#!/usr/bin/env bash
set -euo pipefail
TRAIN_PID="${1:?Pass training PID}"
VP_SRC="$(cd -- "$(dirname -- "$0")" && pwd)"
VP_ROOT="${VP_ROOT:-$(dirname -- "$VP_SRC")}"
VP_RUN=$VP_ROOT/results/vibeplace/20261007-transformer-first-1500ms-v1
VP_DATA=$VP_ROOT/data/vibeplace/transformer-first-1500ms-20261007
VP_PARENT=$VP_ROOT/data/vibeplace/transformer-20261007
VP_PRIOR=$VP_ROOT/results/vibeplace/20261007-transformer-first-second-v2
VP_LOG=$VP_ROOT/logs/vibeplace
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
while kill -0 "$TRAIN_PID" 2>/dev/null; do sleep 5; done
test -f "$VP_RUN/COMPLETED.json"
test -f "$VP_RUN/deployment/COMPLETED.json"
python3 -u "$VP_SRC/verify_transformer_first_1500ms.py" \
  --cache "$VP_DATA" --run "$VP_RUN" --parent-cache "$VP_PARENT" \
  --protocol "$VP_SRC/transformer_first_1500ms_protocol_20261007.json" \
  --prior "$VP_PRIOR" --raw-check --data-root "$VP_ROOT/../vibeplace-data" \
  --output "$VP_RUN/independent_verification.json" \
  > "$VP_LOG/20261007-transformer-first-1500ms-verify.log" 2>&1
"$VP_ROOT/build/vibeplace/onnx-runtime/bin/python" -u \
  "$VP_SRC/export_surface_transformer_first_1500ms.py" \
  --checkpoint "$VP_RUN/deployment/model.pt" --cache "$VP_DATA" --output "$VP_RUN/mobile" \
  > "$VP_LOG/20261007-transformer-first-1500ms-export.log" 2>&1
python3 -u "$VP_SRC/summarize_transformer_first_1500ms.py" \
  --run "$VP_RUN" --prior "$VP_PRIOR" \
  --control "$VP_ROOT/results/vibeplace/20261007-transformer-1s-v1/control_3s" \
  --mixed "$VP_ROOT/results/vibeplace/20261007-transformer-1s-v1" \
  > "$VP_LOG/20261007-transformer-first-1500ms-summary.log" 2>&1
echo POSTPROCESS_COMPLETE
