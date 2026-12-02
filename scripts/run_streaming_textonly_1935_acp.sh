#!/usr/bin/env bash
# StreamForest + OneStreamer, 1824 single-answer text QAs each, Oracle event prompts.
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
[[ $# == 0 ]] || { echo 'Use PREFLIGHT_ONLY=1 for CPU validation; no positional options.' >&2; exit 2; }
OUT="$ROOT/outputs/streaming_textonly_oracle1824_v2"
if [[ "${PREFLIGHT_ONLY:-0}" == 1 ]]; then OUT="$ROOT/reports/textonly_oracle1824_v2/streaming"; fi
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_MODULES_CACHE="$ROOT/experiments/text_only_oracle_1824_v2/runtime_modules"
export TRITON_CACHE_DIR="$ROOT/experiments/text_only_oracle_1824_v2/runtime_triton"
mkdir -p "$HF_MODULES_CACHE" "$OUT/logs"
unset PYTHONPATH
exec 9>"$OUT/.acp.lock"
flock -n 9 || { echo "Job already uses $OUT" >&2; exit 2; }
exec > >(tee -a "$OUT/logs/acp_$(date -u +%Y%m%dT%H%M%SZ).log") 2>&1
models=(streamforest-8b onestreamer-4b)
envs=(StreamForest OneStreamer)
run_model() (
  index="$1"; shift
  env_root="/data/L202500514/miniconda/envs/${envs[$index]}"
  export PATH="$env_root/bin:$PATH" CONDA_PREFIX="$env_root"
  if [[ -x "$env_root/bin/nvcc" ]]; then export CUDA_HOME="$env_root"; else unset CUDA_HOME; fi
  "$env_root/bin/python" "$ROOT/experiments/text_only_oracle_1824_v2/evaluate_streaming.py" \
    --model "${models[$index]}" --output "$OUT" "$@"
)
for index in 0 1; do run_model "$index" --preflight; done
if [[ "${PREFLIGHT_ONLY:-0}" == 1 ]]; then echo 'Both text-only preflights passed; no weights loaded.'; exit 0; fi
/data/L202500514/miniconda/envs/OneStreamer/bin/python - <<'PY'
import torch
assert torch.cuda.is_available(), 'A CUDA GPU is required'
p=torch.cuda.get_device_properties(0)
print('Using cuda:0:', p.name, p.total_memory/1024**3, 'GiB; no minimum VRAM requirement')
PY
failed=0
for index in 0 1; do run_model "$index" || failed=1; done
/data/L202500514/miniconda/envs/OneStreamer/bin/python - "$OUT" <<'PY'
import sys,csv
from pathlib import Path
p=Path(sys.argv[1]);rows=[]
for model in ('streamforest-8b','onestreamer-4b'):
    f=p/model/'text_only/summary.csv'
    if f.exists():
        with f.open() as stream: rows.extend(csv.DictReader(stream))
if rows:
    with (p/'summary.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('Completed models:',len(rows),'/ 2')
PY
exit "$failed"
