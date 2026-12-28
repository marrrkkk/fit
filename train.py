"""Select all policies without opening the held-out scores file."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import itertools
import json
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from core import SCALES, predict, load


def data(start,stop):
    with open(f'scores-{start}.jsonl') as f:
        rows=[json.loads(s) for s in f]
    assert [r[0] for r in rows]==list(range(start,stop))
    x=np.load(f'x-{start}.npy')
    assert len(x)==len(rows) and np.isfinite(x).all()
    z=np.array([r[4:] for r in rows])
    return rows,x,z[:,:,0],z[:,:,2]


def feasible(k,q):
    k=k.copy()
    for _ in range(4):
        k=np.minimum(4,k+(q[np.arange(len(k)),k]==0))
    return k


def rule(x,q,kind,p):
    if kind=='fixed':
        k=np.full(len(x),p[0],dtype=int)
    elif kind=='pilot':
        a,b,c=p
        target=np.clip(a*x[:,3]+b+c/np.maximum(x[:,0],3),.4,1)
        k=np.abs(target[:,None]-SCALES).argmin(1)
    elif kind=='threshold':
        a,b=p
        good=q>=np.clip(a+b*x[:,0,None],1,95)
        k=np.where(good.any(1),good.argmax(1),4)
    elif kind in ('tradeoff','previous'):
        a,b,c=p
        v=np.minimum(x[:,0,None]*SCALES,a)
        k=(b*np.log(1+v)+np.log(1+np.minimum(q,c))).argmax(1)
    elif kind=='contrast':
        # At low ink contrast, increase desired JPEG quality before saturation.
        a,b,c=p
        v=np.minimum(x[:,4,None]*SCALES,a)
        k=(b*np.log(1+v)+np.log(1+np.minimum(q*x[:,20,None]/150,c))).argmax(1)
    else:
        raise KeyError(kind)
    return feasible(k,q)


def ranking(y,k):
    return y[np.arange(len(y)),k].mean()/15


def train():
    _,x,q,y=data(0,2400)
    tr=slice(0,2000)
    va=slice(2000,2400)
    grid={'fixed':[(k,) for k in range(5)],
          'pilot':itertools.product(np.arange(.05,.81,.05),np.arange(-.25,.56,.05),range(0,9)),
          'threshold':itertools.product(range(-20,41,2),np.arange(-1,4,.25)),
          'previous':[(9,3.,40)]}
    for kind in ('tradeoff','contrast'):
        grid[kind]=itertools.product(range(5,21),np.arange(.25,5.1,.25),range(10,91,5))
    params={}
    valid={}
    for key,options in grid.items():
        best=max(options,key=lambda p:ranking(y[tr],rule(x[tr],q[tr],key,p)))
        params[key]=best
        valid[key]=ranking(y[va],rule(x[va],q[va],key,best))
        print(key,best,valid[key],flush=True)
    params['winner']=max(valid,key=valid.get)
    norm=StandardScaler().fit(x[tr,4:])
    X=np.clip(norm.transform(x[:,4:]),-5,5)
    best=-1
    for hidden in [(24,12),(48,24),(64,32)]:
        for target in ['relative','root','absolute']:
            loss=(y.max(1,keepdims=True)-y)/15
            Y={'relative':-loss,'root':-np.sqrt(loss),'absolute':y/15}[target]
            m=[norm.mean_.astype('f'),norm.scale_.astype('f')]
            for seed in (32,93,77):
                net=MLPRegressor(hidden_layer_sizes=hidden,random_state=seed,batch_size=64,
                    max_iter=250,learning_rate_init=.002,n_iter_no_change=18,
                    tol=1e-5,alpha=.005).fit(X[tr],Y[tr].astype('f'))
                m.extend(j.astype('f') for pair in zip(net.coefs_,net.intercepts_) for j in pair)
            k=feasible(predict(x[va,4:],m).argmax(1),q[va])
            val=ranking(y[va],k)
            print(hidden,target,val,flush=True)
            if val>best:
                best=val
                params['net']=[hidden,target]
                np.savez('fit1.npz',*m)
                assert os.path.getsize('fit1.npz')<100000
    with open('rules.json','w') as f:
        json.dump(params,f,indent=2)
    print('Selected',params['winner'],params['net'],os.path.getsize('fit1.npz'))


if __name__=='__main__':
    train()
