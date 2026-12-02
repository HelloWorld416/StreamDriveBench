"""Pinned causal observation context, separate from immutable QA/answer releases."""
from collections import Counter
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import tempfile

from .common import load_json, dump_json, file_hash
from .data import Dataset, load_release, preflight, validate_query
from .protocol import frames_at

POLICY = 'full_causal_history_from_selected_clip_start_v1'


def effective_queries(queries, episodes):
    result = deepcopy(queries)
    for q in result:
        # Do not shift query/trigger times to manufacture history at clip boundaries.
        q['input_policy']['history_start_second'] = math.ceil(
            episodes[q['episode_id']].get('selection_start_sec', 0))
    return result


def context_audit(queries, labels, window):
    rows = []
    for q in queries:
        t=q['query_second']; start=q['input_policy']['history_start_second']
        seconds=frames_at(t,window,start); gt=labels[q['query_id']]['ground_truth']
        oracle=frames_at(gt['trigger_second'],window,start) if q['family']=='ETP' and gt['outcome']=='positive' else []
        rows.append(dict(query_id=q['query_id'],dataset=q['dataset'],family=q['family'],
            history_start_second=seconds[0],query_second=t,initial_input_frames=len(seconds),
            initial_history_span_sec=seconds[-1]-seconds[0],full_history=seconds[-1]-seconds[0]==window,
            hgi_evidence_outside_window=q['family']=='HGI' and any(f<seconds[0] for f in gt['evidence_frames']),
            oracle_input_frames=len(oracle) if oracle else None))
    summary = dict(queries=len(rows),window_sec=window,full_window_frames=window+1,
        history_policy=POLICY, boundary_policy='truncate_at_selected_clip_start_without_padding_or_time_shift',
        by_family={f:dict(queries=sum(r['family']==f for r in rows),
            full_history=sum(r['family']==f and r['full_history'] for r in rows),
            short_at_clip_start=sum(r['family']==f and not r['full_history'] for r in rows)) for f in ('HGI','AD','ETP')},
        hgi_evidence_outside_window=sum(r['hgi_evidence_outside_window'] for r in rows),
        oracle_positive_queries=sum(r['oracle_input_frames'] is not None for r in rows),
        rows=rows)
    return summary


def build_context(release, output, window=15):
    release=Path(release); output=Path(output)
    if output.exists():
        raise FileExistsError(f'Context snapshot already exists: {output}; use a new directory')
    queries,labels,data,manifest=load_release(release)
    queries=effective_queries(queries,data.episode_by_id)
    needed={eid:set() for eid in {q['episode_id'] for q in queries}}
    for q in queries:
        fs=validate_query(q,labels[q['query_id']],data.episode_by_id[q['episode_id']],
                          window=window,require_hgi_evidence=False)
        needed[q['episode_id']].update(fs)
    # Release metadata is sparse. Fill newly visible historical frames from the
    # existing source metadata; never invent a timestamp or image path.
    missing={eid:seconds-set(data.frames[eid]) for eid,seconds in needed.items()}
    source_hashes={}
    for ds in sorted({data.episode_by_id[eid]['dataset'] for eid in missing if missing[eid]}):
        path=Path(data.media[ds]['source_release'])/'episodes_metadata.json'
        before=file_hash(path)
        source=load_json(path)
        for ep in source['episodes']:
            eid=ep['episode_id']
            if eid not in missing or not missing[eid] or data.episode_by_id[eid]['dataset']!=ds:
                continue
            for frame in ep['frames']:
                if frame['frame_index'] in missing[eid]:
                    data.frames[eid][frame['frame_index']]=frame
        if file_hash(path)!=before:
            raise ValueError('Source frame metadata changed during preparation: '+str(path))
        source_hashes[str(path)]=before
    paths=set()
    for eid,seconds in needed.items():
        if not data.valid(eid,seconds):
            raise ValueError(f'Missing/noncausal history frames: {eid}')
        paths.update(str(data.image_path(eid,t)) for t in seconds)
    def inspect(path):
        p=Path(path); s=p.stat()
        if not p.is_file() or s.st_size<=0:raise ValueError('Missing/empty frame: '+path)
        return path,dict(size=s.st_size,mtime_ns=s.st_mtime_ns)
    with ThreadPoolExecutor(max_workers=16) as pool:
        identity=dict(pool.map(inspect,sorted(paths)))
    old_inventory=load_json(release/'frame_inventory.json')
    for path,info in identity.items():
        if path in old_inventory and old_inventory[path]!=info:
            raise ValueError('Previously pinned media changed: '+path)
    episodes=[]
    for eid,seconds in sorted(needed.items()):
        ep=deepcopy(data.episode_by_id[eid])
        ep['frames']=[data.frames[eid][t] for t in sorted(seconds)]
        episodes.append(ep)
    audit=context_audit(queries,labels,window)
    audit['input_frames']=len(identity)
    audit['additional_frame_metadata']=sum(len(v) for v in missing.values())
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent,prefix='.context-build-') as tmp:
        staged=Path(tmp)/'snapshot';staged.mkdir()
        for name,value in [('model_inputs.json',queries),('episodes_metadata.json',dict(episodes=episodes)),
                           ('media.json',load_json(release/'media.json')),('frame_inventory.json',identity),('audit.json',audit)]:
            dump_json(value,staged/name)
        context=dict(version=f'sdb{len(queries)}_causal_window{window}_v1',release_version=manifest['version'],
            release_sha256=file_hash(release/'release_manifest.json'),window_sec=window,
            history_policy=POLICY,source_metadata_hashes=source_hashes,
            files={p.name:file_hash(p) for p in sorted(staged.iterdir())})
        dump_json(context,staged/'context_manifest.json')
        staged.rename(output)
    return audit


def load_context(release, root, original_queries, original_data, window=15):
    release=Path(release);root=Path(root);manifest=load_json(root/'context_manifest.json')
    if manifest['release_sha256']!=file_hash(release/'release_manifest.json') or manifest['window_sec']!=window or manifest['history_policy']!=POLICY:
        raise ValueError('Evaluation context incompatible with release/window/policy')
    for name,sha in manifest['files'].items():
        if Path(name).name!=name or file_hash(root/name)!=sha:
            raise ValueError('Context snapshot missing/changed: '+name)
    queries=load_json(root/'model_inputs.json')
    if queries!=effective_queries(original_queries,original_data.episode_by_id):
        raise ValueError('Context changed questions, choices, or timestamps')
    data=Dataset(root,load_json(root/'episodes_metadata.json')['episodes'],load_json(root/'media.json'))
    if data.media!=original_data.media:
        raise ValueError('Context changed prepared media roots')
    for eid,ep in data.episode_by_id.items():
        original=original_data.episode_by_id[eid]
        if {k:v for k,v in ep.items() if k!='frames'}!={k:v for k,v in original.items() if k!='frames'}:
            raise ValueError('Context changed episode boundaries: '+eid)
    return queries,data,manifest
