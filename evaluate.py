"""Held-out paired OCR comparison. No training or model selection here."""
import csv
import os
import numpy as np
from train import data, rule, feasible, json
from core import predict, load, SCALES
from generate import FONTS

def evaluate():
    rows,x,q,y=data(2400,3600)
    with open('rules.json') as f:
        params=json.load(f)
    net=params.pop('net')
    winner=params.pop('winner')
    model=load()
    assert os.path.getsize('fit1.npz')<100000
    print('bytes',os.path.getsize('fit1.npz'),'weights',sum(a.size for a in model[2:]))
    print('validation choices',winner,net)
    choices={key:rule(x,q,key,p) for key,p in params.items()}
    choices['fit1']=feasible(predict(x[:,4:],model).argmax(1),q)
    choices['oracle']=np.where(q>0,y,-1).argmax(1)
    with open('test.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','font','budget','original_hits']+
                   [name+'_'+s for name in choices for s in ['scale','q','bytes','hits']])
        for i,r in enumerate(rows):
            assert all(0<r[4+k[i]][1]<=r[1] for k in choices.values())
            w.writerow([r[0],FONTS[r[2][0]],r[1],r[3]]+
                       [v for k in choices.values() for v in [SCALES[k[i]],*r[4+k[i]]]])
    ids=np.arange(len(rows))
    scores={name:y[ids,k] for name,k in choices.items()}
    scores['source']=np.array([r[3] for r in rows])
    rng=np.random.default_rng(82)
    budgets=np.array([r[1] for r in rows])
    subsets={'all':ids,'seen fonts':ids[:600],'new fonts':ids[600:],
             'plain':ids[::2],'shaded':ids[1::2]}
    subsets.update({str(b):ids[budgets==b] for b in np.unique(budgets)})
    for label,indices in subsets.items():
        print(label,len(indices),'images')
        print(' '.join('%s=%d (%.3f%%)'%(n,s[indices].sum(),s[indices].mean()*100/15)
                       for n,s in scores.items()))
        for method in (params if label=='all' else [winner]):
            d=(scores['fit1']-scores[method])[indices]*100/15
            means=np.concatenate([rng.choice(d,(500,len(d))).mean(1) for _ in range(20)])
            print('Fit-1 minus',method,'pp %.3f [%.3f, %.3f]'%
                  (d.mean(),*np.percentile(means,[2.5,97.5])),
                  'W/T/L',sum(d>0),sum(d==0),sum(d<0))
if __name__=='__main__':
    evaluate()
