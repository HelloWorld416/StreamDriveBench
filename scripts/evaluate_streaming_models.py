#!/usr/bin/env python3
"""Evaluate official streaming models on the immutable SDB-1935 15s protocol."""
import argparse
from collections import Counter
import fcntl
from importlib.metadata import version, PackageNotFoundError
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from sdb_release.common import load_json, dump_json, file_hash, digest, freeze
from sdb_release.data import load_release, check_release_identity, preflight
from sdb_release.evaluation_context import load_context, context_audit
from sdb_release.acceleration import flash_policy, validated_adapter_metadata
from sdb_release import protocol, runner
from streaming_models import SPECS, SETTINGS, local_assets, StreamingAdapter
from streaming_answer_parser import parse as parse_leading_option, VERSION as ANSWER_PARSER

RELEASE = ROOT/'data'
CONTEXT = ROOT/'evaluation/window15_1935_v1'
RELEASE_SHA = 'b46cd592a3f70cdef6c0a45b77a4a475d94a3ab9970ce5526ea8d0088cdca43a'


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--model', choices=SPECS, required=True)
    parser.add_argument('--stage', choices=['autonomous', 'oracle'], required=True)
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/streaming_eval_1935_window15_prefix_v2')
    parser.add_argument('--preflight', action='store_true', help='CPU files/identity checks; no inference')
    parser.add_argument('--attention', choices=['auto','on','off'], default='on')
    parser.add_argument('--batch-size', type=int, choices=[1], default=1)
    parser.add_argument('--image-cache-mb', type=int, default=512)
    parser.add_argument('--summary-every', type=int, default=50)
    parser.add_argument('--summary-seconds', type=float, default=60)
    parser.add_argument('--max-new-tokens', type=int, default=16)
    parser.add_argument('--query-ids', nargs='+', help='Explicit subset for integration checks only')
    parser.add_argument('--max-new-queries', type=int, help='Optional limit for integration checks only')
    args = parser.parse_args()
    # Process-local policy: preserve the strict parser used by other baselines.
    protocol.parse = parse_leading_option
    if args.image_cache_mb < 0 or args.summary_every < 1 or args.summary_seconds <= 0 or args.max_new_tokens < 1:
        parser.error('Invalid cache/summary/token limits')
    if args.max_new_queries is not None and args.max_new_queries < 1:
        parser.error('--max-new-queries must be positive')
    expected_env = Path('/data/L202500514/miniconda/envs')/SPECS[args.model][0]
    if Path(sys.prefix).resolve() != expected_env.resolve():
        parser.error(f'Use the official environment: {expected_env}/bin/python')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')
    queries, labels, data, manifest = load_release(RELEASE)
    check_release_identity(RELEASE, manifest, queries, 1935, 'StreamDriveBench-1935-v1', RELEASE_SHA)
    queries, data, context = load_context(RELEASE, CONTEXT, queries, data, 15)
    if args.query_ids:
        wanted = set(args.query_ids)
        if not wanted <= {q['query_id'] for q in queries}:
            parser.error('Unknown query ID')
        queries = [q for q in queries if q['query_id'] in wanted]
    if args.stage == 'oracle':
        queries = [q for q in queries if q['family']=='ETP' and
                   labels[q['query_id']]['ground_truth']['outcome']=='positive']
    if not queries:
        parser.error('No selected queries')
    identity = preflight(queries, labels, data, window=15, require_hgi_evidence=False)
    audit = context_audit(queries, labels, 15)
    assets = local_assets(args.model)
    runtime_versions = {}
    for package in ('torch','torchvision','transformers','accelerate','flash-attn','Pillow','numpy','timm','deepspeed'):
        try:
            runtime_versions[package] = version(package)
        except PackageNotFoundError:
            runtime_versions[package] = None
    summary = dict(model=args.model, stage=args.stage, answer_parser=ANSWER_PARSER, release_version=manifest['version'],
                   release_sha256=RELEASE_SHA, release_queries=1935, queries=len(queries),
                   by_family=dict(Counter(q['family'] for q in queries)),
                   by_dataset=dict(Counter(q['dataset'] for q in queries)),
                   prepared_frames=len(identity), window_sec=15, batch_size=1,
                   max_polls=sum(q['input_policy']['online_monitor_end_second']-q['query_second']+1
                                 if q['family']=='ETP' and args.stage=='autonomous' else 1 for q in queries),
                   selected_subset=bool(args.query_ids), environment=str(expected_env),
                   runtime_versions=runtime_versions,
                   input_window_audit={k:v for k,v in audit.items() if k!='rows'})
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if args.preflight:
        print('PREFLIGHT PASSED: official source, checkpoint shards, release and causal media checked.', flush=True)
        return
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Allocate exactly one visible CUDA GPU; keep the ACP device assignment')
    torch.cuda.init()
    use_flash, reason = flash_policy(args.model, args.attention)
    out = args.output/args.model/args.stage
    out.mkdir(parents=True, exist_ok=True)
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        code = [Path(__file__), ROOT/'scripts/streaming_models.py', ROOT/'scripts/streaming_answer_parser.py',
                *sorted((ROOT/'src/sdb_release').glob('*.py'))]
        contract = dict(release_sha256=RELEASE_SHA, release_version=manifest['version'], release_queries=1935,
            context_sha256=file_hash(CONTEXT/'context_manifest.json'), protocol=context['version'],
            history_policy=context['history_policy'], boundary_policy=audit['boundary_policy'],
            stage=args.stage, model=args.model, answer_parser=ANSWER_PARSER, window_sec=15, batch_size=1,
            max_new_tokens=args.max_new_tokens, attention_requested=args.attention, flash_attn=use_flash,
            image_cache_mb=args.image_cache_mb, summary_every=args.summary_every, summary_seconds=args.summary_seconds,
            adapter_settings=SETTINGS, query_ids=[q['query_id'] for q in queries],
            prompt=protocol.ORACLE_HEADER if args.stage=='oracle' else protocol.HEADER,
            code_hashes={str(p):file_hash(p) for p in code}, assets=assets,
            media_stat_digest=digest(identity), media_identity_policy='size+mtime_ns of all possible input frames',
            environment=str(expected_env), python_version=sys.version, runtime_versions=runtime_versions,
            smoke_test=False)
        freeze(out/'contract.json', contract)
        dump_json(summary, out/'selection.json')
        try:
            adapter = StreamingAdapter(args.model, use_flash, args.max_new_tokens)
            metadata = validated_adapter_metadata(adapter, require_flash=use_flash)
            dump_json(dict(attention_requested=args.attention, flash_attn_enabled=use_flash,
                           attention_reason=reason, batch_size=1, adapter_metadata=metadata,
                           gpu=torch.cuda.get_device_name(0)), out/'runtime.json')
            execution = dict(batch_size=1, image_cache_mb=args.image_cache_mb,
                             summary_every=args.summary_every, summary_seconds=args.summary_seconds,
                             window=15, max_new_queries=args.max_new_queries)
            if args.stage == 'oracle':
                report = runner.oracle_run(queries, labels, data, adapter, out, **execution)
            else:
                report = runner.run(queries, labels, data, adapter, out,
                                    load_json(RELEASE/'event_groups.json'), **execution)
            print(json.dumps({k:report[k] for k in ('complete','expected','completed','metrics','accuracy')
                              if k in report}, ensure_ascii=False, indent=2), flush=True)
        except BaseException as exc:
            dump_json(dict(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                           error_type=type(exc).__name__, message=str(exc)), out/'status.json')
            raise


if __name__ == '__main__':
    main()
