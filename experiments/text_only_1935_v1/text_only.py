"""One answer per public QA; no images, timestamps, polling or oracle cue."""
from collections import Counter
from pathlib import Path
import time

from sdb_support.common import load_json, file_hash
from sdb_support.protocol import parse

ROOT = Path(__file__).resolve().parents[2]
MODELS = ('qwen3-vl-8b', 'qwen3.5-9b', 'molmo2-8b', 'cosmos-reason2-8b',
          'internvideo3-8b', 'penguin-vl-8b', 'internvl3.5-8b', 'minicpm-v-4.5')
RELEASE_SHA = 'b46cd592a3f70cdef6c0a45b77a4a475d94a3ab9970ce5526ea8d0088cdca43a'
HEADER = ('Answer the following driving question using only the supplied text. '
          'No images or video are provided. Choose the most appropriate option. '
          'Return ONLY one uppercase supplied option letter, without explanation.')


def prompt(q):
    m = q['model_input']
    lines = [HEADER]
    # Explicit public-input allowlist: never include labels, event time, metadata,
    # dataset name, IDs, evidence, or a cue that the event has occurred.
    for field, title in [('target_description', 'Target'), ('question', 'Question'),
                         ('prediction_horizon_seconds', 'Prediction horizon (seconds)'),
                         ('prediction_semantics', 'Prediction semantics'),
                         ('prediction_quantity', 'Prediction quantity'),
                         ('predicate', 'Event condition'),
                         ('monitoring_instruction', 'Task instruction')]:
        if m.get(field) not in (None, ''):
            lines.append(f'{title}: {m[field]}')
    lines.extend(f'{k}. {v}' for k, v in m['choices'].items())
    return '\n'.join(lines)


def load_inputs():
    r = ROOT / 'data'
    assert file_hash(r / 'release_manifest.json') == RELEASE_SHA
    manifest = load_json(r / 'release_manifest.json')
    # Only QA files are needed. No media metadata, video, or images are read.
    for name in ('model_inputs.json', 'labels.json', 'event_groups.json'):
        assert file_hash(r / name) == manifest['files'][name], name
    qs, labels, groups = [load_json(r / n) for n in ('model_inputs.json', 'labels.json', 'event_groups.json')]
    assert len(qs) == len({q['query_id'] for q in qs}) == 1935
    assert set(labels) == {q['query_id'] for q in qs}
    return qs, labels, groups


def summarize(qs, labels, groups, records):
    rows = []
    for q in qs:
        qid = q['query_id']
        if qid not in records:
            continue
        answer = parse(records[qid]['raw_response'], q['model_input']['choices'])
        rows.append(dict(query_id=qid, family=q['family'], dataset=q['dataset'], answer=answer,
                         correct=answer == labels[qid]['ground_truth']['answer'], invalid=answer is None))
    rate = lambda rs: sum(r['correct'] for r in rs) / len(rs) if rs else None
    tasks = {}
    for fam in ('HGI', 'AD', 'ETP'):
        rs = [r for r in rows if r['family'] == fam]
        tasks[fam] = dict(expected=sum(q['family'] == fam for q in qs), completed=len(rs),
                          accuracy=rate(rs), invalid=sum(r['invalid'] for r in rs))
    scores = {r['query_id']: r['correct'] for r in rows}
    qmap = {q['query_id']: q for q in qs}
    gs = [g for g in groups if g['family_complete'] and set(g['query_ids']) <= set(qmap)]
    done = [g for g in gs if set(g['query_ids']) <= set(scores)]
    joint = {}
    for name, fams in [('HP', ('HGI', 'AD')), ('HE', ('HGI', 'ETP')),
                       ('PE', ('AD', 'ETP')), ('HPE', ('HGI', 'AD', 'ETP'))]:
        n = sum(all(scores[qid] for qid in g['query_ids'] if qmap[qid]['family'] in fams) for g in done)
        joint[name] = dict(expected=len(gs), completed=len(done), correct=n,
                           accuracy=n/len(done) if done else None)
    pos = [r for r in rows if r['family'] == 'ETP' and labels[r['query_id']]['ground_truth']['outcome'] == 'positive']
    neg = [r for r in rows if r['family'] == 'ETP' and labels[r['query_id']]['ground_truth']['outcome'] != 'positive']
    return dict(protocol='text_only_single_answer_1935_v1', expected=len(qs), completed=len(rows),
                complete=len(rows) == len(qs), overall=rate(rows), tasks=tasks,
                avg=sum(t['accuracy'] for t in tasks.values())/3 if all(t['accuracy'] is not None for t in tasks.values()) else None,
                joint_answer_accuracy=joint, event_positive=dict(completed=len(pos), accuracy=rate(pos)),
                event_negative=dict(completed=len(neg), accuracy=rate(neg)),
                note='ETP is answer-only accuracy, not timely-trigger success. No Oracle evaluation.', rows=rows)


def setup_model_imports(model):
    import sys
    adapter = ROOT.parent / 'StreamDriveBench_v3'
    sys.path[:0] = [str(adapter), str(adapter/'src')]
    if model == 'molmo2-8b':
        sys.path.insert(0, str(ROOT.parent/'StreamDriveBench_PIE/.runtime/molmo_tf457'))
        import transformers
        assert transformers.__version__ == '4.57.1'
        import transformers.utils.import_utils as imports
        imports._kernels_available = False
        sys.modules['kernels'] = None
        import baselines.native_hf_vlm_adapter as native
        native.enable_molmo2_generation_compatibility = lambda model: False
        native.enable_molmo2_mask_compatibility = lambda model: False


def load_text_processor(model, path):
    if model == 'minicpm-v-4.5':
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(str(path), trust_remote_code=True, local_files_only=True)
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(str(path), trust_remote_code=True, local_files_only=True)


def prepare_text(processor, model, prompts):
    if model == 'minicpm-v-4.5':
        tokenizer = processor
        texts = [tokenizer.apply_chat_template([dict(role='user', content=p)], tokenize=False,
                  add_generation_prompt=True, enable_thinking=False) for p in prompts]
        inputs = tokenizer(texts, padding=True, padding_side='left', return_tensors='pt', add_special_tokens=False)
    elif model == 'penguin-vl-8b':
        texts = [processor.apply_chat_template([
            dict(role='system', content='You are a helpful assistant.'),
            dict(role='user', content=[dict(type='text', text=p)])],
            tokenize=False, add_generation_prompt=True, add_think_prompt=False) for p in prompts]
        inputs = processor.tokenizer(texts, padding=True, padding_side='left', return_tensors='pt', add_special_tokens=False)
    else:
        conversations = [[dict(role='user', content=[dict(type='text', text=p)])] for p in prompts]
        inputs = processor.apply_chat_template(conversations, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors='pt', padding=True, padding_side='left', enable_thinking=False)
    # Strictly reject even accidentally introduced visual tensors.
    allowed = {'input_ids', 'attention_mask', 'token_type_ids', 'mm_token_type_ids'}
    if set(inputs) - allowed:
        raise ValueError('Unexpected non-text inputs: ' + str(set(inputs) - allowed))
    assert inputs['input_ids'].shape[0] == len(prompts)
    return inputs


def answer_batch(adapter, model, prompts):
    import torch
    processor = adapter.tokenizer if model == 'minicpm-v-4.5' else adapter.processor
    inputs = prepare_text(processor, model, prompts)
    network = adapter.model.llm if model == 'minicpm-v-4.5' else adapter.model
    device = next(network.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    extra = {}
    if model == 'minicpm-v-4.5':
        # Same chat template, terminators and greedy generation, without calling
        # the vision wrapper (which otherwise invokes its image processor).
        extra['eos_token_id'] = [adapter.tokenizer.convert_tokens_to_ids(t) for t in adapter.model.terminators]
        extra.update(repetition_penalty=1.03, num_beams=1)
    begin = time.perf_counter()
    with torch.inference_mode():
        generated = network.generate(**inputs, do_sample=False, max_new_tokens=16, **extra)
    elapsed = (time.perf_counter()-begin)*1000
    width = inputs['input_ids'].shape[1]
    texts = []
    for output, prefix in zip(generated, inputs['input_ids']):
        if model != 'penguin-vl-8b' or (len(output) >= width and torch.equal(output[:width], prefix)):
            output = output[width:]
        texts.append(processor.decode(output, skip_special_tokens=True).strip())
    assert len(texts) == len(prompts)
    return texts, dict(batch_latency_ms=elapsed, latency_ms=elapsed/len(prompts),
                       input_keys=sorted(inputs), input_tokens=width, visual_frames=0)
