#!/usr/bin/env python3
"""Offline, single-answer, text-only evaluation of the pinned 1935 QAs."""
import argparse
import csv
import fcntl
import json
import os
import sys
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

from text_only import (ROOT, MODELS, RELEASE_SHA, HEADER, prompt, summarize, load_inputs,
                       setup_model_imports, load_text_processor, prepare_text, answer_batch)
from sdb_support.common import load_json, dump_json, file_hash, freeze, digest
from sdb_support.acceleration import flash_policy, prepare_attention_compat, validated_adapter_metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=MODELS, required=True)
    p.add_argument('--output', type=Path, default=ROOT/'outputs/vlm_textonly_1935_v1')
    p.add_argument('--preflight', action='store_true')
    p.add_argument('--smoke-test', action='store_true')
    a = p.parse_args()
    qs, labels, groups = load_inputs()
    if a.smoke_test:
        samples = {}
        for q in qs:
            samples.setdefault((q['dataset'], q['family']), q)
        qs = list(samples.values())
    prompts = {q['query_id']: prompt(q) for q in qs}
    setup_model_imports(a.model)
    from baselines.model_factory import MODEL_SPECS
    path = MODEL_SPECS[a.model].local_path.resolve()
    assert (path/'config.json').is_file()
    index = path/'model.safetensors.index.json'
    weights = set(load_json(index)['weight_map'].values()) if index.exists() else {'model.safetensors'}
    assert all((path/n).is_file() for n in weights)
    if a.preflight:
        proc = load_text_processor(a.model, path)
        # Exercise both a real two-request batch and singleton, on the longest
        # public prompts to catch truncation/unsupported model templates.
        ordered = sorted(prompts.values(), key=len)
        longest = [ordered[-1], ordered[0]]
        checks = []
        for batch in [longest, longest[:1]]:
            inputs = prepare_text(proc, a.model, batch)
            checks.append(dict(batch=len(batch), keys=list(inputs), tokens=inputs['input_ids'].shape[-1]))
        tokenizer = getattr(proc, 'tokenizer', proc)
        visual_tokens = ['<|image_pad|>', '<|video_pad|>', '<image>', '<IMG_CONTEXT>', '<|vision_start|>', '<|image|>', '<|video|>']
        for token in visual_tokens:
            if token in tokenizer.get_vocab():
                assert not (inputs['input_ids'] == tokenizer.convert_tokens_to_ids(token)).any(), token
        report = dict(model=a.model, queries=1935, protocol='text_only_single_answer_1935_v1',
                      visual_frames=0, oracle=False, processor_checks=checks)
        dump_json(report, a.output/'preflight'/f'{a.model}.json')
        print(json.dumps(report, indent=2))
        return
    name = 'SMOKE_NOT_MODEL_RESULTS' if a.smoke_test else a.model
    out = a.output/name/'text_only'
    out.mkdir(parents=True, exist_ok=True)
    lock = (out/'.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    use_flash, reason = (False, 'synthetic smoke') if a.smoke_test else flash_policy(a.model, 'auto')
    sources = [*Path(__file__).parent.glob('*.py'), *Path(__file__).parent.glob('sdb_support/*.py'),
               *(ROOT.parent/'StreamDriveBench_v3/baselines').glob('*.py')]
    runtimes = {}
    for pkg in ('torch', 'transformers', 'accelerate', 'Pillow', 'flash-attn'):
        try: runtimes[pkg] = version(pkg)
        except PackageNotFoundError: runtimes[pkg] = None
    import transformers
    runtimes['transformers_effective'] = transformers.__version__
    contract = dict(protocol='text_only_single_answer_1935_v1', model=a.model, model_path=str(path),
        release_sha256=RELEASE_SHA, query_ids=list(prompts), prompt_sha256=digest(prompts),
        visual_frames=0, oracle=False, batch_size=2, max_new_tokens=16, decoding='greedy',
        flash_attn=use_flash, runtime_versions=runtimes, smoke_test=a.smoke_test,
        code_hashes={str(f): file_hash(f) for f in sorted(sources)}, model_config_sha256=file_hash(path/'config.json'),
        weights={n:dict(size=(path/n).stat().st_size, mtime_ns=(path/n).stat().st_mtime_ns) for n in sorted(weights)})
    freeze(out/'contract.json', contract)
    records = {f.stem: load_json(f) for f in (out/'queries').glob('*.json')}
    assert set(records) <= set(prompts)
    for qid, record in records.items():
        assert record['prompt_sha256'] == digest(prompts[qid]) and record['visual_frames'] == 0

    def write_summary(state=None):
        report = summarize(qs, labels, groups, records)
        dump_json(report, out/'metrics.json')
        dump_json(dict(status=state or ('complete' if report['complete'] else 'running'),
                       completed=report['completed'], expected=len(qs)), out/'status.json')
        if report['complete']:
            row = dict(model=name, expected=len(qs), completed=len(records), Overall=report['overall'],
                       History=report['tasks']['HGI']['accuracy'], Prediction=report['tasks']['AD']['accuracy'],
                       Event_answer_only=report['tasks']['ETP']['accuracy'], Avg=report['avg'],
                       **{'J_'+k+'_answer_only':v['accuracy'] for k,v in report['joint_answer_accuracy'].items()})
            with (out/'summary.csv').open('w', newline='') as f:
                w=csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerow(row)
        return report

    pending = [q for q in qs if q['query_id'] not in records]
    if not pending:
        write_summary(); print('Already complete; no model loaded.'); return
    write_summary()
    try:
        if not a.smoke_test:
            from baselines.model_factory import create_vlm_adapter
            if use_flash: prepare_attention_compat(a.model, path)
            adapter = create_vlm_adapter(a.model, model_path=str(path), dtype='bf16',
                flash_attn=use_flash, max_new_tokens=16, video_fps=1.)
            meta = validated_adapter_metadata(adapter, require_flash=use_flash)
            dump_json(dict(flash_attn=use_flash, reason=reason, adapter=meta,
                           visual_frames=0, text_backend='language_backbone' if a.model=='minicpm-v-4.5' else 'multimodal_model_text_inputs'), out/'runtime.json')
        for start in range(0, len(pending), 2):
            batch = pending[start:start+2]
            texts = [prompts[q['query_id']] for q in batch]
            if a.smoke_test:
                answers = [next(iter(q['model_input']['choices'])) for q in batch]
                stats = dict(visual_frames=0, synthetic=True)
            else:
                answers, stats = answer_batch(adapter, a.model, texts)
            for q, text, raw in zip(batch, texts, answers):
                qid = q['query_id']
                record = dict(query_id=qid, raw_response=raw, visual_frames=0, prompt_sha256=digest(text),
                              batch_size=len(batch), **{'stats': stats})
                dump_json(record, out/'queries'/f'{qid}.json'); records[qid] = record
            if len(records) % 50 == 0 or start+2 >= len(pending):
                write_summary(); print(f'TEXT_PROGRESS {len(records)} / {len(qs)}', flush=True)
        report = write_summary()
        print(json.dumps({k:v for k,v in report.items() if k!='rows'}, indent=2))
    except BaseException:
        write_summary('failed')
        raise


if __name__ == '__main__': main()
