#!/usr/bin/env python3
"""Evaluate the unified release using PIE-style independent causal windows."""
import argparse
import fcntl
import json
import os
import sys
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from sdb_release.common import load_json, dump_json, file_hash, freeze, digest
from sdb_release.data import load_release, preflight, check_release_identity
from sdb_release.evaluation_context import load_context, context_audit
from sdb_release import protocol, runner
from sdb_release.acceleration import (
    configure_batch, flash_policy, prepare_attention_compat, validated_adapter_metadata,
)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--release', type=Path, default=ROOT/'data')
    p.add_argument('--expected-queries', type=int, default=1935)
    p.add_argument('--expected-release-version', default='StreamDriveBench-1935-v1')
    p.add_argument('--expected-release-sha256', help='Pin an exact editorial revision, not just its name')
    p.add_argument('--output', type=Path, default=ROOT/'outputs/vlm_eval_1935_window15_v1')
    p.add_argument('--context',type=Path,default=ROOT/'evaluation/window15_1935_v1')
    p.add_argument('--adapter-project', type=Path, default=ROOT.parent/'StreamDriveBench_v3')
    p.add_argument('--pie-project', type=Path, default=ROOT.parent/'StreamDriveBench_PIE')
    p.add_argument('--model', default='qwen3-vl-8b')
    p.add_argument('--model-path', type=Path)
    p.add_argument('--stage', choices=['autonomous', 'oracle'], default='autonomous')
    p.add_argument('--qa-types', nargs='+', choices=['HGI','AD','ETP'], default=['HGI','AD','ETP'])
    p.add_argument('--datasets', nargs='+', choices=['nuScenes','PIE','KITTI-360','Boreas','OpenDV-YouTube'])
    p.add_argument('--query-ids', nargs='+')
    p.add_argument('--strict-groups-only', action='store_true')
    p.add_argument('--window-sec', type=int, choices=[30], default=30)
    p.add_argument('--max-new-queries', type=int)
    p.add_argument('--max-new-tokens', type=int, default=16)
    p.add_argument('--flash-attn', action='store_true', help='Alias for --attention on')
    p.add_argument('--attention', choices=['auto','on','off'], default='auto')
    p.add_argument('--batch-size', type=int, choices=[1,2], default=2)
    p.add_argument('--image-cache-mb', type=int, default=512)
    p.add_argument('--summary-every', type=int, default=50)
    p.add_argument('--summary-seconds', type=float, default=60)
    p.add_argument('--preflight', '--dry-run', dest='preflight', action='store_true')
    p.add_argument('--check-model', action='store_true', help='Check local model files even during preflight')
    p.add_argument('--smoke-test', action='store_true', help='15 real-media cases, fake responder, no GPU/model')
    args = p.parse_args()
    if args.max_new_tokens < 1 or (args.max_new_queries is not None and args.max_new_queries < 1):
        p.error('Limits must be positive')
    if args.image_cache_mb < 0 or args.summary_every < 1 or args.summary_seconds <= 0:
        p.error('Cache must be nonnegative; summary intervals must be positive')
    if args.flash_attn and args.attention == 'off':
        p.error('--flash-attn conflicts with --attention off')
    attention_mode = 'on' if args.flash_attn else args.attention
    queries, labels, data, manifest = load_release(args.release)
    check_release_identity(args.release, manifest, queries, args.expected_queries,
                           args.expected_release_version, args.expected_release_sha256)
    queries,data,context_manifest=load_context(args.release,args.context,queries,data,args.window_sec)
    groups = load_json(args.release/'event_groups.json')
    if args.query_ids:
        wanted = set(args.query_ids)
        if not wanted <= {q['query_id'] for q in queries}:
            p.error('Unknown query ID')
        queries = [q for q in queries if q['query_id'] in wanted]
    queries = [q for q in queries if q['family'] in args.qa_types and (not args.datasets or q['dataset'] in args.datasets)]
    if args.strict_groups_only:
        strict_ids = {qid for g in groups if g['family_complete'] and g['strict_source_link'] for qid in g['query_ids']}
        queries = [q for q in queries if q['query_id'] in strict_ids]
    if args.stage == 'oracle':
        queries = [q for q in queries if q['family']=='ETP' and labels[q['query_id']]['ground_truth']['outcome']=='positive']
    if args.smoke_test:
        sample = {}
        for q in queries:
            sample.setdefault((q['dataset'], q['family']), q)
        queries = list(sample.values())
    if not queries:
        p.error('No selected queries')
    identity = preflight(queries, labels, data,window=args.window_sec,require_hgi_evidence=False)
    window_audit=context_audit(queries,labels,args.window_sec)
    summary = dict(stage=args.stage, queries=len(queries),
        release=str(args.release.resolve()), release_version=manifest['version'],
        release_queries=args.expected_queries, release_sha256=file_hash(args.release/'release_manifest.json'),
        by_family={f:sum(q['family']==f for q in queries) for f in ('HGI','AD','ETP')},
        by_dataset={ds:sum(q['dataset']==ds for q in queries) for ds in sorted({q['dataset'] for q in queries})},
        prepared_frames=len(identity), max_polls=sum(
            q['input_policy']['online_monitor_end_second']-q['query_second']+1 if q['family']=='ETP' and args.stage=='autonomous' else 1 for q in queries),
        pending_causal_confirmation=sum(not (labels[q['query_id']]['ground_truth'].get('causal_confirmation_checked',False)
            or labels[q['query_id']]['ground_truth'].get('human_causal_confirmation_checked',False)
            or labels[q['query_id']].get('human_approved',False))
            for q in queries if q['family']=='ETP' and labels[q['query_id']]['ground_truth']['outcome']=='positive'),
        without_automatic_causal_confirmation=sum(not labels[q['query_id']]['ground_truth'].get('causal_confirmation_checked',False)
            for q in queries if q['family']=='ETP' and labels[q['query_id']]['ground_truth']['outcome']=='positive'),
        smoke_test=args.smoke_test,window_sec=args.window_sec,
        batch_size=args.batch_size, attention_requested=attention_mode, image_cache_mb=args.image_cache_mb,
        summary_every=args.summary_every, summary_seconds=args.summary_seconds,
        input_window_audit={k:v for k,v in window_audit.items() if k!='rows'})
    spec = None; model = None; weights = set()
    if not args.smoke_test and (not args.preflight or args.check_model):
        sys.path[:0] = [str(args.adapter_project), str(args.adapter_project/'src')]
        from baselines.model_factory import MODEL_SPECS
        if args.model not in MODEL_SPECS:
            p.error('Unknown model: '+args.model)
        model = (args.model_path or MODEL_SPECS[args.model].local_path).resolve()
        if not (model/'config.json').is_file():
            raise FileNotFoundError(model/'config.json')
        index = model/'model.safetensors.index.json'
        weights = set(load_json(index)['weight_map'].values()) if index.exists() else {'model.safetensors'}
        for name in weights:
            if not (model/name).is_file(): raise FileNotFoundError(model/name)
        summary['model'] = str(model)
        if args.model == 'molmo2-8b' and not (args.pie_project/'.runtime/molmo_tf457/transformers').is_dir():
            raise FileNotFoundError('Missing PIE Molmo isolated runtime')
    # Preflight never loads weights or initializes CUDA. Runtime selection is
    # reported separately when the ACP GPU job actually starts.
    use_flash, attention_reason = False, 'not resolved during preflight/synthetic smoke'
    if not args.preflight and not args.smoke_test:
        use_flash, attention_reason = flash_policy(args.model, attention_mode)
    summary['flash_attn_enabled'] = use_flash if not args.preflight else None
    summary['attention_reason'] = attention_reason
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if args.preflight:
        return
    name = 'SMOKE_NOT_MODEL_RESULTS' if args.smoke_test else args.model
    out = args.output/name/args.stage; out.mkdir(parents=True, exist_ok=True)
    lock = (out/'.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    code = [Path(__file__), *sorted((ROOT/'src/sdb_release').glob('*.py'))]
    if not args.smoke_test:
        code += sorted((args.adapter_project/'baselines').glob('*.py'))
    contract = dict(release_sha256=file_hash(args.release/'release_manifest.json'),
        release_version=manifest['version'], release_queries=args.expected_queries,
        protocol=context_manifest['version'], source_protocol=manifest['protocol'],
        context_sha256=file_hash(args.context/'context_manifest.json'),
        history_policy=context_manifest['history_policy'],
        boundary_policy=window_audit['boundary_policy'],
        stage=args.stage, model=name, window_sec=args.window_sec,
        max_new_tokens=args.max_new_tokens, flash_attn=use_flash, attention_requested=attention_mode,
        batch_size=args.batch_size, image_cache_mb=args.image_cache_mb,
        summary_every=args.summary_every, summary_seconds=args.summary_seconds,
        batch_protocol='independent_causal_requests_left_padding_v1',
        query_ids=[q['query_id'] for q in queries],
        prompt=protocol.ORACLE_HEADER if args.stage=='oracle' else protocol.HEADER,
        code_hashes={str(path):file_hash(path) for path in code},
        media_stat_digest=digest(identity), media_identity_policy='size+mtime_ns of all possible input frames',
        runtime_versions={}, smoke_test=args.smoke_test)
    for package in ('torch', 'transformers', 'accelerate', 'qwen-vl-utils', 'Pillow', 'flash-attn'):
        try: contract['runtime_versions'][package] = version(package)
        except PackageNotFoundError: contract['runtime_versions'][package] = None
    if model:
        contract['model_path'] = str(model)
        contract['model_config_sha256'] = file_hash(model/'config.json')
        contract['weights'] = {name:dict(size=(model/name).stat().st_size,mtime_ns=(model/name).stat().st_mtime_ns) for name in sorted(weights)}
    if not args.smoke_test and args.model == 'molmo2-8b':
        sys.path.insert(0, str(args.pie_project/'.runtime/molmo_tf457'))
        import transformers
        if transformers.__version__ != '4.57.1':
            raise RuntimeError('Molmo requires PIE isolated Transformers 4.57.1')
        contract['runtime_versions']['transformers'] = transformers.__version__
        import transformers.utils.import_utils as imports
        imports._kernels_available = False; sys.modules['kernels'] = None
        import baselines.native_hf_vlm_adapter as native
        native.enable_molmo2_generation_compatibility = lambda model:False
        native.enable_molmo2_mask_compatibility = lambda model:False
    freeze(out/'contract.json', contract)
    dump_json(summary, out/'selection.json')
    from sdb_release.adapters import configure, SmokeAdapter
    try:
        if args.smoke_test:
            adapter = SmokeAdapter()
        else:
            os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
            from baselines.model_factory import create_vlm_adapter
            if use_flash:
                prepare_attention_compat(args.model, model)
            adapter = create_vlm_adapter(args.model, model_path=str(model), dtype='bf16',
                flash_attn=use_flash, max_new_tokens=args.max_new_tokens, video_fps=1.)
            configure(adapter, args.model)
            if args.batch_size > 1:
                configure_batch(adapter, args.model)
            adapter_metadata = validated_adapter_metadata(adapter, require_flash=use_flash)
            dump_json(dict(attention_requested=attention_mode, flash_attn_enabled=use_flash,
                attention_reason=attention_reason, batch_size=args.batch_size,
                adapter_metadata=adapter_metadata), out/'runtime.json')
        adapter.streaming_prompt_override = contract['prompt']
        execution = dict(batch_size=args.batch_size, image_cache_mb=args.image_cache_mb,
                         summary_every=args.summary_every, summary_seconds=args.summary_seconds)
        if args.stage == 'oracle':
            report = runner.oracle_run(queries, labels, data, adapter, out, args.max_new_queries,window=args.window_sec, **execution)
        else:
            report = runner.run(queries, labels, data, adapter, out, groups, window=args.window_sec,max_new_queries=args.max_new_queries, **execution)
        if args.smoke_test:
            report['WARNING'] = 'Synthetic responder used only for plumbing checks; NOT VLM benchmark results.'
            dump_json(report, out/'metrics.json')
        print(json.dumps({k:report[k] for k in ('complete','expected','completed','metrics','accuracy','event_group_metrics') if k in report}, ensure_ascii=False, indent=2))
    except BaseException as exc:
        dump_json(dict(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                       error_type=type(exc).__name__, message=str(exc)), out/'status.json')
        raise


if __name__ == '__main__':
    main()
