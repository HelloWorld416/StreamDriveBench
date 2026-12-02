#!/usr/bin/env bash
# ACP single-H100 job entrypoint. Paste `bash /.../run_vlms_acp.sh` into
# the ACP job startup command. This is not a vendor-specific submission CLI.
set -Eeuo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export SDB_PYTHON="${SDB_PYTHON:-/data/L202500514/miniconda/envs/SDB/bin/python}"
export MODELS="${MODELS:-all}"
export STAGES="${STAGES:-autonomous oracle}"
export BATCH_SIZE="${BATCH_SIZE:-2}"
export USE_FLASH_ATTN="${USE_FLASH_ATTN:-auto}"
export IMAGE_CACHE_MB="${IMAGE_CACHE_MB:-512}"
export SUMMARY_EVERY="${SUMMARY_EVERY:-50}"
export SUMMARY_SECONDS="${SUMMARY_SECONDS:-60}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-16}"
export EVAL_OUTPUT="${EVAL_OUTPUT:-$PROJECT_ROOT/outputs/vlm_eval_1935_window15_v1}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PATH="$(dirname -- "$SDB_PYTHON"):$PATH"
if [[ ! -x "$SDB_PYTHON" ]]; then
  echo "Python not found: $SDB_PYTHON" >&2; exit 2
fi
mkdir -p "$EVAL_OUTPUT/logs"
exec 9>"$EVAL_OUTPUT/.acp.lock"
if ! flock -n 9; then
  echo "An ACP job already uses $EVAL_OUTPUT" >&2; exit 2
fi
exec > >(tee -a "$EVAL_OUTPUT/logs/acp_$(date -u +%Y%m%dT%H%M%SZ).log") 2>&1
echo "models=$MODELS stages=$STAGES batch=$BATCH_SIZE attention=$USE_FLASH_ATTN"
echo "output=$EVAL_OUTPUT"
# Validate every selected model's local files and all media before loading any
# weights. PREFLIGHT_ONLY=1 is CPU-only and never starts model evaluation.
PREFLIGHT_ONLY=1 bash "$PROJECT_ROOT/scripts/run_vlms.sh" "$@"
if [[ "${PREFLIGHT_ONLY:-0}" == 1 ]]; then
  echo 'Preflight complete; no model loaded or inference run.'
  exit 0
fi
"$SDB_PYTHON" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit('ACP must allocate a CUDA GPU')
if torch.cuda.device_count() != 1:
    raise SystemExit('This entrypoint expects exactly one visible GPU; keep the ACP GPU assignment')
p = torch.cuda.get_device_properties(0)
print(f'GPU: {p.name}, VRAM: {p.total_memory / 1024**3:.1f} GiB', flush=True)
if p.total_memory < 70 * 1024**3:
    raise SystemExit('Use the requested H100 80GB allocation (at least 70 GiB visible VRAM)')
PY
# Models run sequentially, two independent requests per generation. No download
# or background evaluation; rerun the same command to resume this new run.
exec bash "$PROJECT_ROOT/scripts/run_vlms.sh" "$@"
