"""Independent, fixed-size replication after the initial test. No tuning."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from generate import source,init,score,Image,io,Pool,json
from core import descriptors,features,predict,load,SCALES,fit
from train import rule,np
import csv

from inspect_fit import candidates,select
N=2400
names=['fixed','pilot','threshold','previous','tradeoff','contrast','fit1','inspect']


def setup():
    global params,model,judge
    init()
    model=load()
    judge=load('inspect.npz')
    with open('rules.json') as f:
        params=json.load(f)


def measure(i):
    im,vals,cap,meta=source(i+60000)
    x=descriptors(im,cap)
    shared=np.r_[features(im,cap,'pilot'),x][None,:]
    items=candidates(im,cap)
    matrix=np.array([v for b,v in items])
    options=[(int(v[81]),b) for b,v in items]
    q=np.array([[opt[0] for opt in options]])
    picks=[rule(shared,q,name,params[name])[0] for name in names[:-2]]
    k=int(predict(x,model).argmax())
    while k<4 and not options[k][1]:
        k+=1
    picks.extend([k,select(matrix,judge)[0]])
    hits={}
    result=[i+60000,meta[0],cap]
    for j in picks:
        quality,b=options[j]
        assert b and len(b)<=cap
        if j not in hits:
            decoded=Image.open(io.BytesIO(b)).resize(im.size,Image.Resampling.LANCZOS)
            hits[j]=score(decoded,vals)
        result.extend([SCALES[j],quality,len(b),hits[j]])
    return result


if __name__=='__main__':
    with Pool(7,initializer=setup) as pool,open('inspection.csv','w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['id','font_index','budget']+[name+'_'+field for name in names
                       for field in ['scale','q','bytes','hits']])
        for row in pool.imap(measure,range(N)):
            out.writerow(row)
            f.flush()
