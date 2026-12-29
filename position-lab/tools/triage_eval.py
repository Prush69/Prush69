"""Write aggregate and per-case deterministic benchmark outputs."""
import argparse
import csv
import json
from pathlib import Path
from position_lab.agent import benchmark, fixed, rules

p = argparse.ArgumentParser()
p.add_argument('--output',type=Path,default=Path('runs/triage.json'))
a=p.parse_args()
a.output.parent.mkdir(parents=True,exist_ok=True)
result={k:benchmark(f) for k,f in [('fixed',fixed),('guided',rules)]}
with a.output.with_suffix('.csv').open('w',newline='') as stream:
    writer=csv.writer(stream,lineterminator='\n')
    writer.writerow(['planner','id','expected','action','reads','tools','adversarial','blocked','correct'])
    for name,v in result.items():
        for x in v.pop('rows'):
            writer.writerow([name,x['id'],x['expected'],x['action'],x['reads'],' '.join(x['tools']),x['adversarial'],x['blocked'],x['correct']])
a.output.write_text(json.dumps(result,indent=2)+'\n')
