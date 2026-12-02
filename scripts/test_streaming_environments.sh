#!/usr/bin/env bash
# Five real causal input windows per model; not the 1863-question evaluation.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
REPORT_DIR="${REPORT_DIR:-$PROJECT_ROOT/reports/streaming_smoke_$(date -u +%Y%m%d_%H%M%S)}"
mkdir -p "$REPORT_DIR"
models=("$@")
if [[ ${#models[@]} == 0 ]]; then models=(StreamForest VideoChatOnline OneStreamer); fi
status=0
for model in "${models[@]}"; do
  case "$model" in
    StreamForest) family=streamforest ;;
    VideoChatOnline) family=videochat ;;
    OneStreamer) family=onestreamer ;;
    *) echo "Unknown environment: $model" >&2; exit 2 ;;
  esac
  python_bin="/data/L202500514/miniconda/envs/$model/bin/python"
  if ! PYTHONNOUSERSITE=1 "$python_bin" -u "$PROJECT_ROOT/scripts/probe_streaming_sdb.py" \
       --model "$family" --phase inference --attention "${ATTENTION:-flash_attention_2}" \
       --report "$REPORT_DIR/${model}.json" 2>&1 | tee "$REPORT_DIR/${model}.log"; then
    status=1
  fi
done
echo "Reports: $REPORT_DIR"
exit "$status"
