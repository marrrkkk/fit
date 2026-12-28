"""Measure the cost of inspecting all compressed candidates."""
import time
import csv
from inspect_fit import compress_inspected
from core import load, compress
from latency import baseline
from generate import source
import numpy as np
import json

if __name__=='__main__':
    with open('inspection.csv') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==2400
    with open('rules.json') as f:
        params=json.load(f)
    fast=load()
    inspect=load('inspect.npz')
    methods={
        'fit1':lambda im,c:compress(im,c,fast),
        'inspect':lambda im,c:compress_inspected(im,c,inspect),
        'tradeoff':lambda im,c:baseline(im,c,'tradeoff',params['tradeoff']),
        'pilot':lambda im,c:baseline(im,c,'pilot',params['pilot'])
    }
    rng=np.random.default_rng(614)
    ids=rng.choice(len(rows),150,replace=False)
    samples=[(source(int(rows[j]['id']))[0],int(rows[j]['budget']),rows[j]) for j in ids]
    times={k:[] for k in methods}
    for rep in range(4):
        for im,cap,r in samples:
            for name in rng.permutation(list(methods)):
                t=time.perf_counter_ns()
                b=methods[name](im,cap)
                dt=(time.perf_counter_ns()-t)/1e6
                assert 0<len(b)==int(r[name+'_bytes'])<=cap
                if rep:
                    times[name].append(dt)
    for k,v in times.items():
        print(k,'ms p50/p95',np.percentile(v,[50,95]))
