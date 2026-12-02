#!/usr/bin/env python3
"""Audit official requirement versions and exercise media/CUDA libraries."""
import argparse
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import sys
import tempfile
import traceback
import faulthandler
faulthandler.enable()

ROOT = Path(__file__).resolve().parents[1]
REPOS = {'StreamForest': 'StreamForest', 'VideoChatOnline': 'VideoChat-Online', 'OneStreamer': 'OneStreamer'}
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--model', choices=REPOS, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
report = {'environment': a.model, 'python': platform.python_version(), 'executable': sys.executable}
try:
    from packaging.requirements import Requirement
    repo = ROOT/'third_party'/REPOS[a.model]
    requirements = [repo/'requirements.txt'] if a.model != 'OneStreamer' else [
        repo/'Eval/requirements.txt', repo/'Eval/requirements-opencv.txt']
    rows = []
    for file in requirements:
        for line in file.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            req = Requirement(line)
            if req.marker and not req.marker.evaluate():
                continue
            try:
                version = metadata.version(req.name)
            except metadata.PackageNotFoundError:
                version = None
            rows.append(dict(requirement=line, installed=version,
                             satisfied=version is not None and req.specifier.contains(version)))
    report['official_requirements'] = rows
    report['requirement_mismatches'] = [r for r in rows if not r['satisfied']]
    # On this cluster, initializing CUDA after Decord/OpenCV decoding segfaults.
    # Initialize it first, as the model smoke loader does, then test both libraries.
    print('Requirements checked; initializing CUDA before video decoding', flush=True)
    import torch
    assert torch.cuda.is_available(), 'CUDA unavailable'
    report['gpu'] = torch.cuda.get_device_name(0)
    import cv2
    import decord
    import numpy as np
    from flash_attn import flash_attn_func
    print('Media and torch imports passed', flush=True)
    report['versions'] = {n: metadata.version(n) for n in [
        'torch', 'torchvision', 'transformers', 'flash-attn', 'numpy', 'opencv-python', 'decord']}
    with tempfile.TemporaryDirectory(prefix='sdb_media_probe_') as temp:
        path = str(Path(temp)/'probe.mp4')
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), 1, (64, 64))
        if not writer.isOpened():
            raise RuntimeError('OpenCV video writer failed')
        for value in (20, 100, 200):
            writer.write(np.full((64, 64, 3), value, dtype=np.uint8))
        writer.release()
        print('OpenCV wrote test video; opening with Decord', flush=True)
        reader = decord.VideoReader(path)
        print('Decord opened test video', flush=True)
        assert len(reader) == 3 and reader[2].shape == (64, 64, 3)
        cap = cv2.VideoCapture(path)
        ok, frame = cap.read()
        cap.release()
        assert ok and frame.shape == (64, 64, 3)
        report['opencv_decord_roundtrip'] = 'passed'
    q = torch.randn(1, 16, 4, 64, device='cuda', dtype=torch.bfloat16)
    output = flash_attn_func(q, q, q, causal=True)
    torch.cuda.synchronize()
    assert output.shape == q.shape and bool(output.isfinite().all())
    report['flash_attention_kernel'] = 'passed'
    report['status'] = 'passed' if not report['requirement_mismatches'] else 'requirements_mismatch'
except Exception:
    report.update(status='failed', error=traceback.format_exc())
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k != 'official_requirements'}, indent=2))
raise SystemExit(0 if report['status'] == 'passed' else 1)
