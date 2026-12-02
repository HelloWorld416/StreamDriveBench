"""Fail before inference if the controlled-comparison inputs have drifted."""
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

SNAPSHOT = Path(__file__).resolve().parent
ROOT = SNAPSHOT.parents[1]
read = lambda p: json.loads(p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
baseline = read(SNAPSHOT / 'baseline_contract.json')
for relative, expected in read(SNAPSHOT / 'snapshot_sha256.json').items():
    if sha(SNAPSHOT / relative) != expected:
        raise SystemExit('Frozen experiment file changed: ' + relative)
for name, expected in baseline['code_hashes'].items():
    p = Path(name)
    if not p.is_relative_to(ROOT) and sha(p) != expected:
        raise SystemExit('Adapter differs from the 15s baseline: ' + name)
for package, expected in baseline['runtime_versions'].items():
    if version(package) != expected:
        raise SystemExit('Runtime differs from the 15s baseline: ' + package)
model = Path(baseline['model_path'])
assert sha(model / 'config.json') == baseline['model_config_sha256']
for name, expected in baseline['weights'].items():
    s = (model / name).stat()
    assert dict(size=s.st_size, mtime_ns=s.st_mtime_ns) == expected, name
assert sha(ROOT / 'data/release_manifest.json') == baseline['release_sha256']
context = ROOT / 'evaluation/window30_1935_v1'
assert read(context / 'context_manifest.json')['window_sec'] == 30
assert read(context / 'model_inputs.json') == read(ROOT / 'evaluation/window15_1935_v1/model_inputs.json')
for stage in ('autonomous', 'oracle'):
    d = ROOT / 'outputs/vlm_eval_1935_window15_v1/qwen3.5-9b' / stage
    assert read(d / 'status.json')['status'] == 'complete'
print('Baseline verified: same questions, model, adapter, runtime; 30s context selected.', flush=True)
