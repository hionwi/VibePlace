#!/usr/bin/env bash
set -euo pipefail
TRAIN_PID="${1:?Pass the first-second training PID}"
VP_SRC="$(cd -- "$(dirname -- "$0")" && pwd)"
VP_ROOT="${VP_ROOT:-$(dirname -- "$VP_SRC")}"
VP_RUN=$VP_ROOT/results/vibeplace/20261007-transformer-first-second-v2
VP_DATA=$VP_ROOT/data/vibeplace/transformer-first-second-20261007-v2
VP_OLD=$VP_ROOT/results/vibeplace/20261007-transformer-1s-v1
VP_SEG=$VP_ROOT/data/vibeplace/transformer-1s-20261007
VP_LOG=$VP_ROOT/logs/vibeplace
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
while kill -0 "$TRAIN_PID" 2>/dev/null; do sleep 5; done
test -f "$VP_RUN/COMPLETED.json"
test -f "$VP_RUN/deployment/COMPLETED.json"
python3 -u "$VP_SRC/verify_transformer_first_second.py" \
  --cache "$VP_DATA" --run "$VP_RUN" \
  --protocol "$VP_SRC/transformer_first_second_protocol_20261007.json" \
  --source-segments "$VP_SEG" \
  --prior "$VP_OLD" --control "$VP_OLD/control_3s" \
  --output "$VP_RUN/independent_verification.json" \
  > "$VP_LOG/20261007-transformer-first-second-verify.log" 2>&1
"$VP_ROOT/build/vibeplace/onnx-runtime/bin/python" -u \
  "$VP_SRC/export_surface_transformer_first_second.py" \
  --checkpoint "$VP_RUN/deployment/model.pt" --cache "$VP_DATA" \
  --output "$VP_RUN/mobile" \
  > "$VP_LOG/20261007-transformer-first-second-export.log" 2>&1
python3 -u "$VP_SRC/summarize_transformer_first_second.py" \
  --run "$VP_RUN" --prior-segments "$VP_OLD" --control "$VP_OLD/control_3s" \
  --prior "$VP_ROOT/results/vibeplace/20261007-transformer-v1" \
  > "$VP_LOG/20261007-transformer-first-second-summary.log" 2>&1
echo POSTPROCESS_COMPLETE
