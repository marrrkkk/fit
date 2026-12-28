"""Paired image bootstrap on the independent replication, run after locking all choices."""
import csv
import numpy as np
from trial import names, N

with open('inspection.csv') as f:
    rows=list(csv.DictReader(f))
assert [int(r['id']) for r in rows]==list(range(60000,60000+N))
assert all(0<int(r[name+'_bytes'])<=int(r['budget']) for name in names for r in rows)
s={name:np.array([int(r[name+'_hits']) for r in rows]) for name in names}
rng=np.random.default_rng(751)
for label,ids in [('all',slice(None)),('seen',slice(0,N//2)),('unseen',slice(N//2,None))]:
    print(label)
    for name in names:
        v=s[name][ids]
        d=(s['inspect'][ids]-v)*100/15
        print(name,'hits',v.sum(),'recovery %.4f%%'%(v.mean()*100/15),end=' ')
        if name!='inspect':
            means=np.concatenate([rng.choice(d,(250,len(d))).mean(1) for _ in range(40)])
            print('Inspection lead pp %.4f [%.4f, %.4f]'%(d.mean(),*np.percentile(means,[2.5,97.5])),
                  'W/T/L',sum(d>0),sum(d==0),sum(d<0))
        else:
            print()
