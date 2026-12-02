#!/usr/bin/env bash
# Paste this foreground command into an ACP single-H100 job. No downloads.
set -Eeuo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# != 0 ]]; then
  echo 'Usage: [PREFLIGHT_ONLY=1] [EVAL_OUTPUT=/path] bash run_streaming_1935_acp.sh' >&2
  echo 'Benchmark identity, model order, both stages and batch=1 are fixed.' >&2
  exit 2
fi
export EVAL_OUTPUT="${EVAL_OUTPUT:-$PROJECT_ROOT/outputs/streaming_eval_1935_window15_prefix_v2}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
unset PYTHONPATH
CONDA_ROOT=/data/L202500514/miniconda
MODELS=(streamforest-8b videochat-online-4b onestreamer-4b)
ENVS=(StreamForest VideoChatOnline OneStreamer)
STAGES=(autonomous oracle)
mkdir -p "$EVAL_OUTPUT/logs"
exec 9>"$EVAL_OUTPUT/.acp.lock"
flock -n 9 || { echo "Another job is using $EVAL_OUTPUT" >&2; exit 2; }
exec > >(tee -a "$EVAL_OUTPUT/logs/acp_$(date -u +%Y%m%dT%H%M%SZ).log") 2>&1
case "${USE_FLASH_ATTN:-on}" in
  on|1) attention=on ;;
  auto) attention=auto ;;
  off|0) attention=off ;;
  *) echo 'USE_FLASH_ATTN must be on, auto or off' >&2; exit 2 ;;
esac
if [[ "${BATCH_SIZE:-1}" != 1 ]]; then
  echo 'These official streaming adapters are validated for batch=1 only.' >&2; exit 2
fi
args=(--output "$EVAL_OUTPUT" --batch-size 1 --attention "$attention"
      --max-new-tokens "${MAX_NEW_TOKENS:-16}" --image-cache-mb "${IMAGE_CACHE_MB:-512}"
      --summary-every "${SUMMARY_EVERY:-50}" --summary-seconds "${SUMMARY_SECONDS:-60}")
run_stage() (
  index="$1"; stage="$2"; shift 2
  env_root="$CONDA_ROOT/envs/${ENVS[$index]}"
  export PATH="$env_root/bin:$PATH" CONDA_PREFIX="$env_root"
  if [[ -x "$env_root/bin/nvcc" ]]; then export CUDA_HOME="$env_root"; else unset CUDA_HOME; fi
  "$env_root/bin/python" -u "$PROJECT_ROOT/scripts/evaluate_streaming_models.py" \
    --model "${MODELS[$index]}" --stage "$stage" "${args[@]}" "$@"
)
echo 'StreamDriveBench-1935-v1: HGI=700 AD=552 ETP=683; oracle=572 positive ETP'
echo "Order: ${MODELS[*]}; batch=1; history=15s; attention=$attention"
echo "Output: $EVAL_OUTPUT"
for index in 0 1 2; do
  [[ -x "$CONDA_ROOT/envs/${ENVS[$index]}/bin/python" ]] || { echo "Missing environment ${ENVS[$index]}" >&2; exit 2; }
  for stage in "${STAGES[@]}"; do
    run_stage "$index" "$stage" --preflight 2>&1 | tee "$EVAL_OUTPUT/logs/${MODELS[$index]}_${stage}_preflight.log"
  done
done
if [[ "${PREFLIGHT_ONLY:-0}" == 1 ]]; then
  echo 'All six CPU preflights passed; no model inference or ACP submission performed.'
  exit 0
fi
"$CONDA_ROOT/envs/OneStreamer/bin/python" - <<'PY'
import torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit('ACP must allocate exactly one visible CUDA GPU')
device = torch.cuda.get_device_properties(0)
print(f'GPU: {device.name}; {device.total_memory / 1024**3:.1f} GiB', flush=True)
if device.total_memory < 70 * 1024**3:
    raise SystemExit('Request one full H100 80GB for this ACP entrypoint (>=70 GiB visible VRAM)')
PY
failed=0
for index in 0 1 2; do
  for stage in "${STAGES[@]}"; do
    echo "START ${MODELS[$index]} $stage using ${ENVS[$index]}"
    if ! run_stage "$index" "$stage" 2>&1 | tee -a "$EVAL_OUTPUT/logs/${MODELS[$index]}_${stage}.log"; then
      echo "FAILED ${MODELS[$index]} $stage; checkpoints retained; continuing queue" >&2
      failed=1
    fi
  done
done
"$CONDA_ROOT/envs/OneStreamer/bin/python" "$PROJECT_ROOT/scripts/summarize_results.py" --output "$EVAL_OUTPUT"
echo "Queue finished; failure_flag=$failed. Check summary.csv and each stage's status.json."
exit "$failed"
