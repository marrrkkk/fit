"""Repeat the two top SSIM policies in alternating order, without changing their output."""
import csv
from pathlib import Path
import json
import time
import numpy as np
from fit.model import load, fast
from guided import guided_rule
from labels import image

p=json.loads(Path('models/baselines.json').read_text())
model=load('models/fit.npz')
quality_model=load('models/quality.npz')
y=np.array([json.loads(s)[-1] for s in Path('data/train.jsonl').read_text().splitlines()])
table=[np.median(y[j::4,:,0],0) for j in range(4)]
with open('results/guided.csv') as f:
    rows=list(csv.DictReader(f))
cases={(r['key'],int(r['cap']),r['method']):int(r['bytes']) for r in rows}
rng=np.random.default_rng(120)
jobs=[(key,cap) for key,cap,name in cases if name=='guided']
rng.shuffle(jobs)
with open('results/repeat.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['key','cap','guided_ms','pilot_ms'])
    for key,cap in jobs:
        im=image(key,0)
        ts={'guided':[],'pilot':[]}
        for i in range(7):
            for name in (['guided','pilot'] if i%2 else ['pilot','guided']):
                t=time.perf_counter_ns()
                b=fast(im,cap,model,quality_model,exact=True) if name=='guided' else guided_rule(im,cap,p,table,name)
                elapsed=(time.perf_counter_ns()-t)/1e6
                assert len(b)==cases[key,cap,name]
                if i:
                    ts[name].append(elapsed)
        w.writerow([key,cap,np.median(ts['guided']),np.median(ts['pilot'])])
        f.flush()
