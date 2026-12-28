"""Diagnose the reference guided path on the original regression set."""
from collections import Counter
import json
from pathlib import Path
from time import perf_counter_ns
from fit import model
from labels import image

def main():
    weights=[model.load('models/'+n+'.npz') for n in ('fit','quality')]
    clock=Counter()
    calls=Counter()
    original={}
    def wrap(name):
        fn=getattr(model,name)
        original[name]=fn
        def timed(*a,**kw):
            start=perf_counter_ns()
            result=fn(*a,**kw)
            clock[name]+=perf_counter_ns()-start
            calls[name]+=1
            return result
        return timed
    for name in ('features','predict','scaled','guided_search'):
        setattr(model,name,wrap(name))
    try:
        for line in Path('data/test.jsonl').read_text().splitlines():
            key,v,_,cap,_=json.loads(line)
            model.fast(image(key,v),cap,*weights,exact=True)
    finally:
        for name,fn in original.items():
            setattr(model,name,fn)
    for name,ns in clock.items():
        print(name,calls[name],round(ns/1e6,2),'ms',round(100*ns/sum(clock.values()),1),'%')

if __name__=='__main__':
    main()
