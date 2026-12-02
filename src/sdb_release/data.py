"""Public/private separation and per-source causal prepared-frame lookup."""
from pathlib import Path
import math
import stat
from concurrent.futures import ThreadPoolExecutor
from .common import load_json, file_hash

PUBLIC_FIELDS = {'query_id', 'episode_id', 'dataset', 'family', 'query_second', 'model_input', 'input_policy'}
MODEL_FIELDS = {'question', 'choices', 'target_description', 'predicate', 'monitoring_instruction',
                'prediction_horizon_seconds', 'prediction_semantics', 'prediction_quantity'}


def validate_query(q, label, episode, window=30, require_hgi_evidence=True):
    """Reject incompatible records instead of changing their evidence/timing labels."""
    if set(q) - PUBLIC_FIELDS or set(q['model_input']) - MODEL_FIELDS:
        raise ValueError('Unexpected/private fields in public query')
    family = q['family']; policy = q['input_policy']; gt = label['ground_truth']
    if 'prediction_quantity' in q['model_input'] and (family != 'AD' or q['model_input']['prediction_quantity'] not in ('relative_distance', 'ego_progression')):
        raise ValueError('Invalid prediction quantity')
    if family not in ('HGI', 'AD', 'ETP'):
        raise ValueError('Unknown QA family')
    t = q['query_second']; h = policy.get('history_start_second', 0)
    end = policy['online_monitor_end_second'] if family == 'ETP' else t
    if any(type(x) is not int for x in (t, h, end)):
        raise ValueError('Noninteger time')
    if not 0 <= h <= t <= end < episode['num_frames'] or policy['prefix_end_second'] != t:
        raise ValueError('Invalid query/history/monitor bounds')
    if family != 'ETP' and policy['online_monitor_end_second'] != t:
        raise ValueError('Single-shot QA has noncausal monitor end')
    clip_start = math.ceil(episode.get('selection_start_sec', 0))
    clip_end = episode.get('selection_end_sec', episode['duration_sec'])
    outside_end = (lambda second: second > clip_end) if episode.get('selection_end_inclusive', False) else (lambda second: second >= clip_end)
    if t < clip_start or outside_end(end):
        raise ValueError('Query or monitoring outside selected clip')
    choices = q['model_input']['choices']
    if not isinstance(choices, dict) or not 2 <= len(choices) <= 5:
        raise ValueError('Invalid choices')
    if list(choices) != list('ABCDE')[:len(choices)] or gt['answer'] not in choices:
        raise ValueError('Noncanonical answer letters')
    if len(set(choices.values())) != len(choices) or not q['model_input']['question'].strip():
        raise ValueError('Duplicate choices or empty question')
    evidence = gt.get('evidence_frames', [])
    if not evidence or any(type(f) is not int or f < clip_start or f >= episode['num_frames'] or outside_end(f) for f in evidence):
        raise ValueError('Missing/out-of-bounds evidence')
    start = max(clip_start, h, t-window)
    if family == 'HGI' and any(f > t or (require_hgi_evidence and f < start) for f in evidence):
        raise ValueError('HGI evidence outside causal window')
    if family == 'AD' and not any(f > t for f in evidence):
        raise ValueError('AD lacks future evidence')
    if family == 'ETP':
        if list(choices.values()).count('SILENT') != 1:
            raise ValueError('Missing/duplicate SILENT')
        if gt.get('monitor_end_second', end) != end:
            raise ValueError('Inconsistent monitor end')
        outcome = gt.get('outcome'); trigger = gt.get('trigger_second')
        if outcome == 'positive':
            if type(trigger) is not int or not t < trigger <= end or choices[gt['answer']] == 'SILENT':
                raise ValueError('Invalid positive ETP trigger/answer')
            if gt.get('last_absent', t) >= trigger:
                raise ValueError('Invalid ETP last_absent')
        elif outcome == 'not_observed_within_window':
            if trigger != -1 or choices[gt['answer']] != 'SILENT':
                raise ValueError('Invalid negative ETP trigger/answer')
        else:
            raise ValueError('Unknown ETP outcome')
        if gt.get('response_grace_seconds', 1) < 0:
            raise ValueError('Negative response grace')
    return list(range(start, end+1))


class Dataset:
    def __init__(self, root, episodes, media):
        self.root = Path(root)
        self.episode_by_id = {e['episode_id']: e for e in episodes}
        if len(self.episode_by_id) != len(episodes):
            raise ValueError('Duplicate episode IDs')
        self.frames = {e['episode_id']: {f['frame_index']: f for f in e['frames']} for e in episodes}
        self.media = media['sources']

    def image_path(self, eid, index):
        frame = self.frames[eid][index]
        ds = self.episode_by_id[eid]['dataset']
        return Path(self.media[ds]['prepared_root']) / frame['image_paths']['CAM_FRONT']

    def valid(self, eid, indices):
        for index in indices:
            f = self.frames[eid].get(index)
            if f is None or f.get('observation_valid', True) is False:
                return False
            age = index-f['source_video_time_sec']
            if not -1e-6 <= age <= .500001:
                return False
        return True


def load_release(root):
    root = Path(root); manifest = load_json(root/'release_manifest.json')
    for name, sha in manifest['files'].items():
        if Path(name).name != name or file_hash(root/name) != sha:
            raise ValueError('Release file missing/changed: '+name)
    queries = load_json(root/'model_inputs.json'); labels = load_json(root/'labels.json')
    if len({q['query_id'] for q in queries}) != len(queries) or set(labels) != {q['query_id'] for q in queries}:
        raise ValueError('Query/label IDs mismatch')
    data = Dataset(root, load_json(root/'episodes_metadata.json')['episodes'], load_json(root/'media.json'))
    for q in queries:
        if q['dataset'] != data.episode_by_id[q['episode_id']]['dataset']:
            raise ValueError('Query/episode dataset mismatch')
        validate_query(q, labels[q['query_id']], data.episode_by_id[q['episode_id']])
    return queries, labels, data, manifest


def preflight(queries, labels, data, check_files=True, window=30, require_hgi_evidence=True):
    paths = set(); failures = []
    for q in queries:
        fs = validate_query(q, labels[q['query_id']], data.episode_by_id[q['episode_id']],
                            window=window, require_hgi_evidence=require_hgi_evidence)
        if not data.valid(q['episode_id'], fs):
            failures.append(dict(query_id=q['query_id'], reason='noncausal_or_unavailable_frame'))
            continue
        for second in fs:
            paths.add(str(data.image_path(q['episode_id'], second)))
    identity = {}
    if check_files:
        def inspect(path):
            try:
                s = Path(path).stat()
                if not stat.S_ISREG(s.st_mode) or s.st_size <= 0:
                    raise FileNotFoundError(path)
                return path, dict(size=s.st_size, mtime_ns=s.st_mtime_ns)
            except FileNotFoundError:
                return path, None
        with ThreadPoolExecutor(max_workers=16) as executor:
            for path, info in executor.map(inspect, sorted(paths)):
                if info is None: failures.append(dict(path=path, reason='missing_frame'))
                else: identity[path] = info
        inventory = load_json(data.root/'frame_inventory.json')
        for path, info in identity.items():
            if inventory.get(path) != info:
                failures.append(dict(path=path, reason='frame_changed_since_release_build'))
    if failures:
        raise ValueError(f'Media preflight failed ({len(failures)}): {failures[:5]}')
    return identity


def check_release_identity(root, manifest, queries, expected_queries=1935,
                           expected_version='StreamDriveBench-1935-v1', expected_sha256=None):
    """Pin the full input release before optional query/stage filtering.

    Editorial releases can retain an old version name. Count plus the manifest
    hash distinguishes revisions even when that name has not been updated.
    load_release separately validates every file listed in the manifest.
    """
    if expected_queries < 1:
        raise ValueError('Expected release size must be positive')
    if manifest.get('version') != expected_version or len(queries) != expected_queries:
        raise ValueError(f'Expected {expected_version} with {expected_queries} queries; '
                         f"found {manifest.get('version')} with {len(queries)}")
    if manifest.get('queries') != expected_queries:
        raise ValueError('Manifest query count differs from expected release size')
    if expected_sha256 is not None and file_hash(Path(root)/'release_manifest.json') != expected_sha256:
        raise ValueError('Release manifest SHA-256 differs from the pinned revision')
