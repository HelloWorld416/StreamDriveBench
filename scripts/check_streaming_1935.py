#!/usr/bin/env python3
"""Small real-model integration check; never writes into full benchmark outputs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
from sdb_release.common import dump_json, load_json
from sdb_release.data import load_release, check_release_identity
from sdb_release.evaluation_context import load_context
from sdb_release import protocol
from streaming_models import SPECS
from evaluate_streaming_models import RELEASE_SHA


def select_cases(queries, labels):
    result = []
    def take(predicate):
        candidates = [q for q in queries if predicate(q) and q not in result]
        used = {q['dataset'] for q in result}
        candidates.sort(key=lambda q: (q['dataset'] in used,
            q['input_policy']['online_monitor_end_second']-q['query_second'], q['query_id']))
        if not candidates:
            raise ValueError('Missing test category')
        result.append(candidates[0])
    full = lambda q: q['query_second']-q['input_policy']['history_start_second'] >= 15
    take(lambda q: q['family']=='AD' and not full(q))
    take(lambda q: q['family']=='AD' and full(q))
    for _ in range(2):
        take(lambda q: q['family']=='HGI' and full(q))
    for outcome in ('positive','not_observed_within_window'):
        take(lambda q: q['family']=='ETP' and labels[q['query_id']]['ground_truth']['outcome']==outcome)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', nargs='+', choices=SPECS, default=list(SPECS))
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    if a.output:
        out = a.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    else:
        out = Path(tempfile.mkdtemp(prefix='streaming_1935_check_', dir=ROOT/'reports'))
    print('Reports:', out, flush=True)
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('Allocate one CUDA GPU')
    free, total = torch.cuda.mem_get_info()
    dump_json(dict(gpu=torch.cuda.get_device_name(0), free_gib=free/1024**3, total_gib=total/1024**3), out/'gpu.json')
    if free < 22*1024**3:
        raise RuntimeError('Need at least 22 GiB free for these small tests; do not interrupt another job')
    queries, labels, data, manifest = load_release(ROOT/'data')
    check_release_identity(ROOT/'data',manifest,queries,1935,'StreamDriveBench-1935-v1',RELEASE_SHA)
    queries, _, _ = load_context(ROOT/'data',ROOT/'evaluation/window15_1935_v1',queries,data,15)
    selected = select_cases(queries,labels)
    dump_json(dict(purpose='execution_check_not_benchmark_accuracy',release_sha256=RELEASE_SHA,
                   cases=[dict(query_id=q['query_id'], family=q['family'], dataset=q['dataset'],
                               frames=len(protocol.frames_at(q['query_second'],15,q['input_policy']['history_start_second'])))
                          for q in selected]), out/'cases.json')
    checks = {}
    for model in a.models:
        env_root = Path('/data/L202500514/miniconda/envs')/SPECS[model][0]
        env = dict(os.environ, PYTHONNOUSERSITE='1', PYTHONUNBUFFERED='1',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='8', MKL_NUM_THREADS='8',
                   PATH=str(env_root/'bin')+os.pathsep+os.environ.get('PATH',''))
        env.pop('PYTHONPATH',None)
        if (env_root/'bin/nvcc').exists():
            env['CUDA_HOME'] = str(env_root)
        for stage in ('autonomous','oracle'):
            log = out/f'{model}_{stage}.log'
            command = [str(env_root/'bin/python'),'-u',str(ROOT/'scripts/evaluate_streaming_models.py'),
                       '--model',model,'--stage',stage,'--attention','on','--output',str(out/'evaluation'),
                       '--query-ids',*[q['query_id'] for q in selected]]
            print(f'{model} {stage}: {log}',flush=True)
            with log.open('w') as stream:
                result = subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            key = model+'/'+stage
            if result.returncode:
                checks[key] = dict(status='failed',exit_code=result.returncode,log=str(log))
                dump_json(checks,out/'verification.json')
                raise RuntimeError(f'Failed {key}; see {log}')
            folder = out/'evaluation'/model/stage
            metrics = load_json(folder/'metrics.json'); runtime = load_json(folder/'runtime.json')
            assert metrics['complete'] and metrics['completed']==(6 if stage=='autonomous' else 1)
            assert runtime['flash_attn_enabled'] and runtime['adapter_metadata']['attention_implementation']=='flash_attention_2'
            invalid = calls = 0
            for q in selected:
                path = folder/'queries'/f"{q['query_id']}.json"
                if not path.exists():
                    continue
                records = load_json(path)
                if isinstance(records,dict): records=[records]
                for record in records:
                    calls += 1
                    invalid += protocol.parse(record['raw_response'],q['model_input']['choices']) is None
                    assert record['visible_seconds']==protocol.frames_at(record['second'],15,q['input_policy']['history_start_second'])
                    assert record['adapter_stats']['history_frames']==len(record['visible_seconds'])
            checks[key] = dict(status='passed',completed=metrics['completed'],model_calls=calls,
                               invalid_outputs=invalid,flash_attention_2=True,
                               note='Execution/causality check; incorrect or unparseable model answers remain scored as failures')
            dump_json(checks,out/'verification.json')
            print(key,checks[key],flush=True)
    print('Integration checks completed:',out/'verification.json',flush=True)


if __name__=='__main__':
    main()
