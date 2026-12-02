#!/usr/bin/env bash
set -Eeuo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SDB_PYTHON="${SDB_PYTHON:-/data/L202500514/miniconda/envs/SDB/bin/python}"
MODELS="${MODELS:-qwen3-vl-8b}"
STAGES="${STAGES:-autonomous oracle}"
EVAL_OUTPUT="${EVAL_OUTPUT:-$PROJECT_ROOT/outputs/vlm_eval_1935_window15_v1}"
if [[ "$MODELS" == all ]]; then
  MODELS='qwen3-vl-8b qwen3.5-9b molmo2-8b cosmos-reason2-8b internvideo3-8b penguin-vl-8b internvl3.5-8b minicpm-v-4.5'
fi
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$EVAL_OUTPUT/logs"
args=(--release "${RELEASE_ROOT:-$PROJECT_ROOT/data}" --context "${EVAL_CONTEXT:-$PROJECT_ROOT/evaluation/window15_1935_v1}" --window-sec 30 --output "$EVAL_OUTPUT" --max-new-tokens "${MAX_NEW_TOKENS:-16}")
args+=(--expected-queries "${EXPECTED_QUERIES:-1935}"
       --expected-release-version "${EXPECTED_RELEASE_VERSION:-StreamDriveBench-1935-v1}")
if [[ -n "${EXPECTED_RELEASE_SHA256:-}" ]]; then
  args+=(--expected-release-sha256 "$EXPECTED_RELEASE_SHA256")
fi
if [[ "${PREFLIGHT_ONLY:-0}" == 1 ]]; then args+=(--preflight --check-model); fi
case "${USE_FLASH_ATTN:-auto}" in
  auto) args+=(--attention auto) ;;
  1|on) args+=(--attention on) ;;
  0|off) args+=(--attention off) ;;
  *) echo 'USE_FLASH_ATTN must be auto, 1/on or 0/off' >&2; exit 2 ;;
esac
args+=(--batch-size "${BATCH_SIZE:-2}" --image-cache-mb "${IMAGE_CACHE_MB:-512}"
       --summary-every "${SUMMARY_EVERY:-50}" --summary-seconds "${SUMMARY_SECONDS:-60}")
if [[ -n "${MAX_NEW_QUERIES:-}" ]]; then args+=(--max-new-queries "$MAX_NEW_QUERIES"); fi
failed=0
for model in $MODELS; do
  for stage in $STAGES; do
    if ! "$SDB_PYTHON" "$PROJECT_ROOT/scripts/evaluate_vlms.py" --model "$model" --stage "$stage" "${args[@]}" "$@" 2>&1 | tee -a "$EVAL_OUTPUT/logs/${model}_${stage}.log"; then
      echo "FAILED $model $stage; checkpoints retained" >&2
      failed=1
    fi
  done
done
if [[ "${PREFLIGHT_ONLY:-0}" != 1 ]]; then
  "$SDB_PYTHON" "$PROJECT_ROOT/scripts/summarize_results.py" --output "$EVAL_OUTPUT"
fi
exit "$failed"
