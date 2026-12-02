#!/usr/bin/env python3
"""Summarize real VLM runs, keeping oracle diagnostics separate."""
import argparse
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,default=ROOT/'outputs/vlm_eval_1935_window15_v1')
a=p.parse_args();rows=[]
for path in sorted(a.output.glob('*/*/metrics.json')):
    contract=json.loads((path.parent/'contract.json').read_text())
    if contract.get('smoke_test'):continue
    report=json.loads(path.read_text())
    row=dict(model=contract['model'],stage=contract['stage'],expected=report['expected'],
             completed=report['completed'],complete=report['complete'],
             release_sha256=contract['release_sha256'],context_sha256=contract.get('context_sha256'),
             window_sec=contract['window_sec'], batch_size=contract.get('batch_size',1),
             flash_attn=contract.get('flash_attn',False),
             HGI=None,AD=None,ETP_joint=None,ETP_silent=None,strict_group_joint=None,oracle_accuracy=None)
    if contract['stage']=='oracle':row['oracle_accuracy']=report['accuracy']
    else:
        row.update(HGI=report['metrics']['HGI']['success_rate'],AD=report['metrics']['AD']['success_rate'],
            ETP_joint=report['metrics']['ETP']['positive_joint_success'],
            ETP_silent=report['metrics']['ETP']['negative_correct_silent_rate'],
            strict_group_joint=report['event_group_metrics']['strict_full_groups']['joint_success_rate'])
    rows.append(row)
if rows:
    with (a.output/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps(rows,ensure_ascii=False,indent=2))
