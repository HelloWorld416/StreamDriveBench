#!/usr/bin/env python3
"""Single-answer text-only ablation of official streaming checkpoints."""
import argparse
import csv
import fcntl
import json
import os
import sys
import time
from pathlib import Path
from importlib.metadata import version

HERE = Path(__file__).resolve().parent
os.environ.setdefault('TRITON_CACHE_DIR', str(HERE/'runtime_triton'))
ROOT = HERE.parents[1]
TEXT = ROOT/'experiments/text_only_1935_v1'
sys.path[:0] = [str(TEXT), str(ROOT/'src'), str(ROOT/'scripts')]
from text_only import load_inputs, prompt, summarize, RELEASE_SHA
from sdb_support.common import load_json, dump_json, file_hash, digest, freeze
from sdb_support.acceleration import flash_policy
from streaming_models import SPECS, MODEL_ROOT, local_assets, normalize_control

MODELS = ('streamforest-8b', 'onestreamer-4b')


def processor_for(name):
    from transformers import AutoTokenizer, AutoProcessor
    path = MODEL_ROOT/SPECS[name][2]
    if name == 'streamforest-8b':
        sys.path.insert(0, str(ROOT/'third_party/StreamForest'))
        return AutoTokenizer.from_pretrained(path, use_fast=False, local_files_only=True)
    return AutoProcessor.from_pretrained(path, local_files_only=True)


def text_inputs(name, processor, text):
    if name == 'streamforest-8b':
        from llava.conversation import conv_templates
        conv = conv_templates['qwen_2'].copy()
        conv.append_message(conv.roles[0], text)
        conv.append_message(conv.roles[1], None)
        # No <image> marker, image token insertion, frames, or memory features.
        inputs = processor(conv.get_prompt(), return_tensors='pt')
    else:
        inputs = processor.apply_chat_template(
            [dict(role='user', content=[dict(type='text', text=text)])],
            tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors='pt')
    assert not set(inputs) - {'input_ids', 'attention_mask', 'token_type_ids', 'mm_token_type_ids'}
    tokenizer = getattr(processor, 'tokenizer', processor)
    for marker in ('<image>', '<|image_pad|>', '<|video_pad|>', '<|vision_start|>'):
        if marker in tokenizer.get_vocab():
            assert not (inputs['input_ids'] == tokenizer.convert_tokens_to_ids(marker)).any(), marker
    assert (inputs['input_ids'] >= 0).all()  # rejects LLaVA IMAGE_TOKEN_INDEX=-200
    return inputs


def load_model(name, use_flash):
    if name == 'streamforest-8b':
        from streaming_models import StreamingAdapter
        adapter = StreamingAdapter(name, use_flash, 16)
        metadata = adapter.run_metadata()
        # The reused loader also reports its video protocol; retain only loader facts.
        metadata = {k: metadata[k] for k in ('attention_implementation', 'requested_backend',
                    'dtype', 'load_seconds', 'model_parameters')}
        return adapter.model, adapter.tokenizer, metadata
    import torch
    from transformers import AutoModelForImageTextToText
    path = MODEL_ROOT/SPECS[name][2]
    model = AutoModelForImageTextToText.from_pretrained(path, local_files_only=True,
        dtype=torch.bfloat16, device_map='cuda:0', attn_implementation='flash_attention_2' if use_flash else 'eager').eval()
    return model, processor_for(name), dict(attention_implementation=model.config._attn_implementation,
                                            dtype=str(next(model.parameters()).dtype))


def generate(name, model, processor, text):
    import torch
    inputs = text_inputs(name, processor, text)
    inputs = {k:v.to(next(model.parameters()).device) for k,v in inputs.items()}
    start = time.perf_counter()
    with torch.inference_mode():
        if name == 'streamforest-8b':
            output = model.generate(inputs['input_ids'], attention_mask=inputs['attention_mask'],
                max_new_tokens=16, do_sample=False, use_cache=True)
        else:
            output = model.generate(**inputs, max_new_tokens=16, do_sample=False, use_cache=True)
    ids = output[0]
    width = inputs['input_ids'].shape[-1]
    # StreamForest's generate(inputs_embeds=...) normally returns completion only.
    if name != 'streamforest-8b' or (len(ids) >= width and torch.equal(ids[:width], inputs['input_ids'][0])):
        ids = ids[width:]
    raw = processor.decode(ids, skip_special_tokens=True).strip()
    answer = normalize_control(raw, text) if name == 'onestreamer-4b' else raw
    return dict(raw_response=answer, native_raw_response=raw, visual_frames=0,
                input_keys=sorted(inputs), input_tokens=width,
                latency_ms=(time.perf_counter()-start)*1000, prompt_sha256=digest(text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODELS, required=True)
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/streaming_textonly_1935_v1')
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--smoke-test', action='store_true')
    a = parser.parse_args()
    expected = Path('/data/L202500514/miniconda/envs')/SPECS[a.model][0]
    assert Path(sys.prefix).resolve() == expected.resolve(), f'Use {expected}/bin/python'
    qs, labels, groups = load_inputs()
    if a.smoke_test:
        examples = {}
        for q in qs: examples.setdefault((q['dataset'], q['family']), q)
        qs = list(examples.values())
    prompts = {q['query_id']: prompt(q) for q in qs}
    assets = local_assets(a.model)
    proc = processor_for(a.model)
    if a.preflight:
        checks = []
        ordered = sorted(prompts.values(), key=len)
        for text in (ordered[0], ordered[-1]):
            inputs = text_inputs(a.model, proc, text)
            checks.append(dict(keys=list(inputs), tokens=inputs['input_ids'].shape[-1]))
        report = dict(model=a.model, questions=1935, oracle=False, visual_frames=0,
                      environment=str(expected), checks=checks)
        dump_json(report, a.output/'preflight'/f'{a.model}.json')
        print(json.dumps(report, indent=2)); return
    name = 'SMOKE_'+a.model if a.smoke_test else a.model
    out = a.output/name/'text_only'; out.mkdir(parents=True, exist_ok=True)
    lock = (out/'.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    use_flash, reason = (False, 'synthetic') if a.smoke_test else flash_policy(a.model, 'auto')
    source = [Path(__file__), ROOT/'scripts/streaming_models.py', TEXT/'text_only.py', *TEXT.glob('sdb_support/*.py')]
    contract = dict(model=a.model, protocol='text_only_single_answer_1935_v1', release_sha256=RELEASE_SHA,
        query_ids=list(prompts), prompt_sha256=digest(prompts), assets=assets,
        batch_size=1, max_new_tokens=16, visual_frames=0, oracle=False,
        control_normalization='strict_prefix_v1' if a.model=='onestreamer-4b' else None,
        code_hashes={str(p):file_hash(p) for p in source}, flash_attn=use_flash,
        environment=str(expected), versions={p:version(p) for p in ('torch','transformers','flash-attn')},
        smoke_test=a.smoke_test)
    freeze(out/'contract.json', contract)
    records = {p.stem:load_json(p) for p in (out/'queries').glob('*.json')}
    assert set(records) <= set(prompts)
    for qid, r in records.items():
        assert r['prompt_sha256']==digest(prompts[qid]) and r['visual_frames']==0

    def save(state=None):
        report = summarize(qs, labels, groups, records)
        dump_json(report, out/'metrics.json')
        dump_json(dict(status=state or ('complete' if report['complete'] else 'running'),
                       completed=len(records), expected=len(qs)), out/'status.json')
        if report['complete']:
            row = dict(model=name, completed=len(records), Overall=report['overall'],
                History=report['tasks']['HGI']['accuracy'], Prediction=report['tasks']['AD']['accuracy'],
                Event_answer_only=report['tasks']['ETP']['accuracy'], Avg=report['avg'],
                **{'J_'+k+'_answer_only':v['accuracy'] for k,v in report['joint_answer_accuracy'].items()})
            with (out/'summary.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(row)); w.writeheader(); w.writerow(row)
        return report

    pending = [q for q in qs if q['query_id'] not in records]
    if not pending: save(); print('Already complete; no weights loaded.'); return
    save()
    try:
        if not a.smoke_test:
            model, proc, metadata = load_model(a.model, use_flash)
            if use_flash: assert metadata['attention_implementation']=='flash_attention_2'
            dump_json(dict(metadata=metadata, attention_reason=reason, visual_frames=0,
                           memory_policy='no_visual_memory_no_cross_question_state'), out/'runtime.json')
        for q in pending:
            qid=q['query_id']; text=prompts[qid]
            record = (dict(raw_response=next(iter(q['model_input']['choices'])), visual_frames=0,
                           prompt_sha256=digest(text), synthetic=True) if a.smoke_test else generate(a.model, model, proc, text))
            dump_json(record, out/'queries'/f'{qid}.json'); records[qid]=record
            if len(records)%50==0: save(); print(f'TEXT_PROGRESS {len(records)} / {len(qs)}',flush=True)
        report=save(); print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))
    except BaseException:
        save('failed'); raise


if __name__=='__main__': main()
