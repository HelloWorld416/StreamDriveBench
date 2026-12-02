"""Adapted from PIE pie_event_eval: causal prompts and first-response scoring."""
from collections import Counter
import statistics
import re

HEADER='''You are a driving video assistant viewing chronological forward camera images at 1 FPS. Use only observations supplied through the current time. For AD, predict the requested future state without future images. For HGI, use visible history to interpret the current state. For ETP, respond with the option meaning SILENT until the requested NEW event becomes visibly established after injection; then answer immediately. Turn excludes ordinary lane changes and road-following curvature unless explicitly stated otherwise. Return ONLY one uppercase supplied option letter, without text, punctuation or explanation.'''
ORACLE_HEADER='''You are a driving video assistant viewing chronological forward camera images at 1 FPS. This is a given-trigger-time diagnostic: the monitoring condition is confirmed to occur at the current supplied time. Use only observations through this time and select the non-SILENT option describing the observed outcome. You do not need to decide when to respond. Return ONLY one uppercase supplied option letter, without text, punctuation or explanation.'''

def frames_at(t, window=15, history_start=0):
    if history_start>t:raise ValueError("History starts after query")
    return list(range(max(0,history_start,t-window),t+1))

def prompt(q,t,window=15,oracle=False):
    if t<q['query_second']:raise ValueError('Before question injection')
    m=q['model_input'];frames=frames_at(t,window,q['input_policy'].get('history_start_second',0))
    lines=[ORACLE_HEADER if oracle else HEADER,f'Task: {q["family"]}. Injection/query time: {q["query_second"]} seconds. Current time: {t} seconds.',
           f'Only absolute times [{frames[0]}, {t}] seconds are supplied. Native video time zero corresponds to absolute {frames[0]} seconds. No earlier memory or previous answers are supplied.',
           'Target at injection: '+m.get('target_description',''),m['question']]
    if m.get('monitoring_instruction'):lines.append(m['monitoring_instruction'])
    if q['family']=='AD' and m.get('prediction_semantics'):
        lines.append('Prediction semantics: '+m['prediction_semantics'])
    if q['family']=='AD':
        lines.append(f'Review ALL supplied historical frames before predicting at the unchanged query time. Available history spans {t-frames[0]} seconds; the requested maximum is {window} seconds. No future frames are supplied.')
    if q['family']=='ETP' and not oracle:lines.append('Your first non-SILENT response is final and cannot be corrected. Select your response NOW.')
    if oracle:
        lines.append('ORACLE-TIME DIAGNOSTIC ONLY: The condition is confirmed at the current supplied time. Answer the observed outcome NOW; do not wait for a later frame.')
    lines.extend(f'{letter}. {text}' for letter,text in m['choices'].items())
    return '\n'.join(lines)

def parse(raw,choices):
    value=str(raw).strip()
    if value in choices:return value
    match=re.fullmatch(r'([A-E])(?:[.)])?(?:\s+(.+))?',value)
    if not match or match[1] not in choices:return None
    text=match[2]
    if text and text.strip().rstrip('.')!=choices[match[1]].strip().rstrip('.'):return None
    return match[1]

def silent_letter(q):
    return next((k for k,v in q['model_input']['choices'].items() if v=='SILENT'),None)

def timeline(q,ticks):
    start=q['query_second'];end=q['input_policy']['online_monitor_end_second']
    expected=list(range(start,end+1)) if q['family']=='ETP' else [start]
    if [r['second'] for r in ticks]!=expected[:len(ticks)] or len(ticks)>len(expected):raise ValueError('Noncausal/missing/extra polls')
    silent=silent_letter(q)
    if q['family']=='ETP' and silent is None:raise ValueError('Missing SILENT option')
    answers=[parse(r['raw_response'],q['model_input']['choices']) for r in ticks]
    if q['family']=='ETP' and any(a!=silent for a in answers[:-1]):raise ValueError('Continued after terminal response')
    terminal=bool(ticks) and (q['family']!='ETP' or answers[-1]!=silent)
    return dict(complete=terminal or len(ticks)==len(expected),terminal=terminal,
                answer=answers[-1] if terminal else None,second=ticks[-1]['second'] if terminal else None)

def score(q,label,ticks):
    state=timeline(q,ticks)
    if not state['complete']:return dict(complete=False)
    gt=label['ground_truth'];answer=state['answer'];second=state['second']
    if q['family']!='ETP':return dict(complete=True,success=answer==gt['answer'],outcome='invalid' if answer is None else 'correct' if answer==gt['answer'] else 'wrong_answer')
    negative=gt['outcome']=='not_observed_within_window'
    result=dict(complete=True,positive=not negative,success=False,answer_correct=False,on_time=False,trigger_error_sec=None)
    if state['terminal'] and answer is None:return dict(result,outcome='invalid')
    if negative:return dict(result,success=not state['terminal'],outcome='false_alarm' if state['terminal'] else 'correct_silent')
    if not state['terminal']:return dict(result,outcome='miss')
    delta=second-gt['trigger_second'];correct=answer==gt['answer'];on_time=0<=delta<=gt.get('response_grace_seconds',1)
    return dict(result,success=correct and on_time,answer_correct=correct,on_time=on_time,trigger_error_sec=delta,
                outcome='wrong_answer' if not correct else 'early' if delta<0 else 'late' if not on_time else 'correct_trigger')

def summarize(queries,labels,timelines):
    rows=[]
    for q in queries:
        r=score(q,labels[q['query_id']],timelines.get(q['query_id'],[]))
        rows.append(dict(query_id=q['query_id'],episode_id=q['episode_id'],family=q['family'],**r))
    metrics={}
    for family in ('HGI','AD','ETP'):
        expected=sum(q['family']==family for q in queries);done=[r for r in rows if r['family']==family and r['complete']]
        rate=lambda n,d:n/d if d else None
        m=dict(expected=expected,completed=len(done),success_rate=rate(sum(r['success'] for r in done),len(done)),
               outcomes=dict(Counter(r['outcome'] for r in done)))
        if family=='ETP':
            pos=[r for r in done if r['positive']];neg=[r for r in done if not r['positive']]
            ps=rate(sum(r['success'] for r in pos),len(pos));ns=rate(sum(r['success'] for r in neg),len(neg))
            errors=[r['trigger_error_sec'] for r in pos if r['trigger_error_sec'] is not None]
            m.update(positive_count=len(pos),negative_count=len(neg),positive_joint_success=ps,negative_correct_silent_rate=ns,
                balanced_success=(ps+ns)/2 if ps is not None and ns is not None else None,
                positive_answer_accuracy=rate(sum(r['answer_correct'] for r in pos),len(pos)),
                positive_on_time_rate=rate(sum(r['on_time'] for r in pos),len(pos)),
                negative_false_alarm_rate=rate(sum(r['outcome']=='false_alarm' for r in neg),len(neg)),
                negative_invalid_rate=rate(sum(r['outcome']=='invalid' for r in neg),len(neg)),
                early_count=sum(x<0 for x in errors),
                late_count=sum(r['trigger_error_sec']>labels[r['query_id']]['ground_truth'].get('response_grace_seconds',1)
                               for r in pos if r['trigger_error_sec'] is not None),
                mean_absolute_trigger_error=statistics.mean(abs(x) for x in errors) if errors else None,
                timing_denominator='valid emitted responses on positive samples; misses/invalids excluded')
        metrics[family]=m
    by_episode={}
    for eid in sorted({q['episode_id'] for q in queries}):
        rs=[r for r in rows if r['episode_id']==eid and r['complete']]
        by_episode[eid]=dict(completed=len(rs),success_rate=sum(r['success'] for r in rs)/len(rs) if rs else None)
    return dict(complete=all(r['complete'] for r in rows),expected=len(rows),completed=sum(r['complete'] for r in rows),metrics=metrics,by_episode=by_episode,rows=rows)
