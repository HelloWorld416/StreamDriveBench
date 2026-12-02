"""Independent causal windows, per-poll checkpoints, and event-group metrics."""
from pathlib import Path
from collections import Counter, deque
import time
import uuid
from .common import dump_json, load_json
from . import protocol


def front_frame(images, absolute):
    """Keep each source's prepared size/aspect; add only a timestamp header."""
    from PIL import Image, ImageDraw
    with Image.open(images['CAM_FRONT']) as src:
        im = src.convert('RGB')
        width, height = im.size
        canvas = Image.new('RGB', (width, height+36), 'black')
        canvas.paste(im, (0, 36))
    ImageDraw.Draw(canvas).text((8, 8), f'FRONT | source time {absolute} seconds', fill='white')
    canvas.info.update(source_camera_sizes={'CAM_FRONT':[width, height]},
                       mosaic_resize_policy='preserve source prepared dimensions plus 36px header')
    return canvas


def infer(adapter, data, q, second, window=15, oracle=False, cache=None):
    seconds = protocol.frames_at(second, window, q['input_policy'].get('history_start_second', 0))
    adapter.build_surround_mosaic = lambda images, episode_id='', frame_index=0, fps=1: (cache.get(images, seconds[frame_index]) if cache is not None else front_frame(images, seconds[frame_index]))
    adapter.window_input_stats = {}
    adapter.start_episode(q['episode_id'])
    try:
        for local, t in enumerate(seconds):
            adapter.observe_frame({'CAM_FRONT':str(data.image_path(q['episode_id'], t))}, local)
        prompt = protocol.prompt(q, second, window, oracle=oracle)
        begin = time.perf_counter()
        raw, latency, stats = adapter.answer_streaming_video(prompt)
        if stats.get('history_frames') != len(seconds):
            raise ValueError('Adapter dropped input frames')
        return dict(second=second, raw_response=str(raw), latency_ms=float(latency or (time.perf_counter()-begin)*1000),
                    visible_seconds=seconds, adapter_stats=stats,
                    input_stats=getattr(adapter, 'window_input_stats', {}))
    finally:
        adapter.end_episode()


def group_metrics(queries, groups, rows):
    selected = {q['query_id'] for q in queries}; scored = {r['query_id']:r for r in rows}
    result = {}
    for name, strict in [('strict_full_groups', True), ('context_associated_full_groups', False)]:
        gs = [g for g in groups if g['family_complete'] and g['strict_source_link'] == strict
              and set(g['query_ids']) <= selected]
        done = [g for g in gs if all(scored[qid]['complete'] for qid in g['query_ids'])]
        success = sum(all(scored[qid]['success'] for qid in g['query_ids']) for g in done)
        result[name] = dict(expected=len(gs), completed=len(done), joint_success_count=success,
                            joint_success_rate=success/len(done) if done else None)
    return result


def summarize(queries, labels, ticks, groups, window=15):
    report = protocol.summarize(queries, labels, ticks)
    report['by_dataset'] = {}
    for ds in sorted({q['dataset'] for q in queries}):
        subset = [q for q in queries if q['dataset'] == ds]
        r = protocol.summarize(subset, labels, ticks)
        report['by_dataset'][ds] = {k:r[k] for k in ('expected', 'completed', 'complete', 'metrics')}
    report['event_group_metrics'] = group_metrics(queries, groups, report['rows'])
    scored={r['query_id']:r for r in report['rows']}
    report['AD_by_history_availability']={}
    for name,full in [('full_window',True),('short_at_clip_start',False)]:
        subset=[q for q in queries if q['family']=='AD' and
                (q['query_second']-q['input_policy'].get('history_start_second',0)>=window)==full]
        done=[scored[q['query_id']] for q in subset if scored[q['query_id']]['complete']]
        report['AD_by_history_availability'][name]=dict(expected=len(subset),completed=len(done),
            accuracy=sum(r['success'] for r in done)/len(done) if done else None)
    report['metric_denominator'] = 'Completed queries/groups only; consult expected/completed before comparing runs.'
    return report


def _validate_saved(q, ticks, window):
    protocol.timeline(q, ticks)
    for tick in ticks:
        expected = protocol.frames_at(tick['second'], window, q['input_policy'].get('history_start_second', 0))
        if tick['visible_seconds'] != expected:
            raise ValueError('Checkpoint has incompatible visible frames')


def infer_batch(adapter, data, jobs, window=15, oracle=False, cache=None):
    """One current causal window per independent query; never batch future ticks."""
    if len(jobs) == 1:
        q, second = jobs[0]
        result = infer(adapter, data, q, second, window, oracle, cache)
        result['batch_size'] = 1
        result['latency_scope'] = 'single_request'
        return [result]
    if not hasattr(adapter, 'answer_video_batch'):
        raise TypeError('Adapter has no genuine batch inference implementation')
    requests, visible = [], []
    adapter.window_input_stats = {}
    try:
        for q, second in jobs:
            seconds = protocol.frames_at(second, window, q['input_policy'].get('history_start_second', 0))
            frames = []
            requests.append((frames, protocol.prompt(q, second, window, oracle=oracle)))
            visible.append(seconds)
            for t in seconds:
                images = {'CAM_FRONT':str(data.image_path(q['episode_id'], t))}
                frames.append(cache.get(images, t) if cache is not None else front_frame(images, t))
        answers = adapter.answer_video_batch(requests)
        if len(answers) != len(jobs):
            raise ValueError('Adapter returned the wrong number of batch answers')
        batch_id = uuid.uuid4().hex
        results = []
        for (q, second), seconds, (raw, latency, stats) in zip(jobs, visible, answers):
            if stats.get('history_frames') != len(seconds):
                raise ValueError('Adapter dropped input frames')
            results.append(dict(second=second, raw_response=str(raw), visible_seconds=seconds,
                latency_ms=float(latency)/len(jobs), latency_scope='amortized_batch',
                batch_id=batch_id, batch_size=len(jobs), batch_latency_ms=float(latency),
                adapter_stats=stats, input_stats=dict(getattr(adapter, 'window_input_stats', {}))))
        return results
    finally:
        for frames, _ in requests:
            for frame in frames:
                frame.close()


class SummaryWriter:
    """Full summaries are periodic; individual predictions remain durable per poll."""
    def __init__(self, out, build, expected, every=50, seconds=60, cache=None):
        if every < 1 or seconds <= 0:
            raise ValueError('Summary intervals must be positive')
        self.out, self.build, self.expected = Path(out), build, expected
        self.every, self.seconds, self.cache = every, seconds, cache
        self.last_count, self.last_time = 0, time.monotonic()

    def update(self, completed, final=False):
        now = time.monotonic()
        if not final and completed-self.last_count < self.every and now-self.last_time < self.seconds:
            return None
        report = self.build()
        report['execution'] = dict(summary_every=self.every, summary_seconds=self.seconds,
            image_cache=self.cache.stats() if self.cache is not None else None,
            latency_policy='batch requests record amortized latency_ms; batch_latency_ms is shared, not additive')
        dump_json(report, self.out/'metrics.json')
        dump_json(dict(status=('complete' if report['complete'] else 'partial') if final else 'running',
                       completed=report['completed'], expected=self.expected), self.out/'status.json')
        self.last_count, self.last_time = completed, now
        return report


def run(queries, labels, data, adapter, out, groups, window=15, max_new_queries=None,
        batch_size=1, image_cache_mb=512, summary_every=50, summary_seconds=60):
    from .acceleration import FrameCache
    if batch_size not in (1, 2, 4, 8, 12) or image_cache_mb < 0:
        raise ValueError('batch_size must be 1, 2, 4, 8 or 12; image_cache_mb must be nonnegative')
    out = Path(out); lookup = {q['query_id']:q for q in queries}; ticks = {}
    for p in (out/'queries').glob('*.json'):
        if p.stem not in lookup:
            raise ValueError('Unknown checkpoint query: '+p.stem)
        ticks[p.stem] = load_json(p); _validate_saved(lookup[p.stem], ticks[p.stem], window)
    pending = deque(q for q in queries if not protocol.timeline(q, ticks.get(q['query_id'], []))['complete'])
    completed = len(queries)-len(pending)
    cache = FrameCache(int(image_cache_mb*1024**2))
    writer = SummaryWriter(out, lambda:summarize(queries, labels, ticks, groups, window=window),
                           len(queries), summary_every, summary_seconds, cache)
    writer.last_count = completed
    admitted, active = 0, []
    try:
        while active or pending:
            while pending and len(active)<batch_size and (max_new_queries is None or admitted<max_new_queries):
                q = pending.popleft()
                ticks.setdefault(q['query_id'], [])
                active.append(q); admitted += 1
            if not active:
                break
            jobs = [(q, q['query_second']+len(ticks[q['query_id']])) for q in active]
            results = infer_batch(adapter, data, jobs, window, cache=cache)
            survivors = []
            for q, result in zip(active, results):
                qid = q['query_id']; history = ticks[qid]
                history.append(result)
                # Never throttle causal checkpoints: a preemption loses at most
                # the in-flight batch, not dozens of completed questions.
                dump_json(history, out/'queries'/f'{qid}.json')
                if protocol.timeline(q, history)['complete']:
                    completed += 1
                    print('EVAL_PROGRESS', completed, '/', len(queries), qid, flush=True)
                else:
                    survivors.append(q)
            active = survivors
            writer.update(completed)
        return writer.update(completed, final=True)
    except BaseException as exc:
        writer.update(completed, final=True)
        dump_json(dict(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                       completed=completed, expected=len(queries),
                       error_type=type(exc).__name__, message=str(exc)), out/'status.json')
        raise
    finally:
        cache.close()


def oracle_summary(queries, labels, records):
    rows = []
    for q in queries:
        if q['query_id'] not in records:
            continue
        r = records[q['query_id']]; gt = labels[q['query_id']]['ground_truth']
        if r['second'] != gt['trigger_second']:
            raise ValueError('Wrong oracle cutoff')
        letter = protocol.parse(r['raw_response'], q['model_input']['choices'])
        rows.append(dict(query_id=q['query_id'], dataset=q['dataset'], correct=letter==gt['answer'],
                         outcome='invalid' if letter is None else 'silent' if letter==protocol.silent_letter(q)
                         else 'correct' if letter==gt['answer'] else 'wrong_answer'))
    by_dataset={}
    for ds in sorted({q['dataset'] for q in queries}):
        selected=[r for r in rows if r['dataset']==ds]
        by_dataset[ds]=dict(expected=sum(q['dataset']==ds for q in queries),completed=len(selected),
            accuracy=sum(r['correct'] for r in selected)/len(selected) if selected else None,
            outcomes=dict(Counter(r['outcome'] for r in selected)))
    return dict(protocol='oracle_time_diagnostic_only', expected=len(queries), completed=len(rows),
                complete=len(rows)==len(queries), accuracy=sum(r['correct'] for r in rows)/len(rows) if rows else None,
                outcomes=dict(Counter(r['outcome'] for r in rows)), rows=rows,by_dataset=by_dataset)


def oracle_run(queries, labels, data, adapter, out, max_new_queries=None, window=15,
               batch_size=1, image_cache_mb=512, summary_every=50, summary_seconds=60):
    from .acceleration import FrameCache
    if batch_size not in (1, 2, 4, 8, 12) or image_cache_mb < 0:
        raise ValueError('batch_size must be 1, 2, 4, 8 or 12; image_cache_mb must be nonnegative')
    if any(q['family']!='ETP' or labels[q['query_id']]['ground_truth']['outcome']!='positive' for q in queries):
        raise ValueError('Oracle requires positive ETP queries with known trigger times')
    out = Path(out); records = {p.stem:load_json(p) for p in (out/'queries').glob('*.json')}
    if set(records)-{q['query_id'] for q in queries}:
        raise ValueError('Unknown oracle checkpoint')
    pending = []
    for q in queries:
        qid = q['query_id']
        if qid in records:
            t = labels[qid]['ground_truth']['trigger_second']
            expected = protocol.frames_at(t, window, q['input_policy'].get('history_start_second', 0))
            if records[qid]['second'] != t or records[qid]['visible_seconds'] != expected:
                raise ValueError('Oracle checkpoint visible frames or cutoff changed')
        else:
            pending.append(q)
    if max_new_queries is not None:
        pending = pending[:max_new_queries]
    cache = FrameCache(int(image_cache_mb*1024**2))
    writer = SummaryWriter(out, lambda:oracle_summary(queries, labels, records), len(queries),
                           summary_every, summary_seconds, cache)
    writer.last_count = len(records)
    try:
        for start in range(0, len(pending), batch_size):
            selected = pending[start:start+batch_size]
            jobs = [(q, labels[q['query_id']]['ground_truth']['trigger_second']) for q in selected]
            results = infer_batch(adapter, data, jobs, window, oracle=True, cache=cache)
            for q, result in zip(selected, results):
                records[q['query_id']] = result
                dump_json(result, out/'queries'/f"{q['query_id']}.json")
                print('ORACLE_PROGRESS', len(records), '/', len(queries), flush=True)
            writer.update(len(records))
        return writer.update(len(records), final=True)
    except BaseException as exc:
        writer.update(len(records), final=True)
        dump_json(dict(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                       completed=len(records), expected=len(queries),
                       error_type=type(exc).__name__, message=str(exc)), out/'status.json')
        raise
    finally:
        cache.close()
