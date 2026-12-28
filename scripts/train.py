import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import itertools,json
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from fit.codec import CONFIGS
from fit.model import features, predict
from labels import image


def read(split):
    rows=[json.loads(s) for s in Path('data/'+split+'.jsonl').read_text().splitlines()]
    labels=np.array([r[-1] for r in rows])
    x=np.array([features(image(k,v),cap) for k,v,_,cap,_ in rows])
    return rows,x,labels


def score(y,choices):
    return y[np.arange(len(y)),choices].mean()


def choose(scores,q):
    return np.where(q>0,scores,-np.inf).argmax(axis=1)


def rules(q, config):
    scale,sub=np.array(CONFIGS).T
    a,b,c=config
    return a*np.log(scale)+np.log(1+np.minimum(q,b))+c*(sub==0)


def tune(q,y):
    options=itertools.product(np.arange(.25,6.01,.25),range(5,96,5),[-.5,-.1,0,.025,.075,.15,.3,.5])
    return max(options,key=lambda p:score(y,choose(rules(q,p),q)))


def train():
    rows,x,z=read('train')
    q=z[:,:,0]
    y=z[:,:,2]
    # Reserve complete apps and documents, plus independent photo sources.
    valid=np.array([r[0].split('-')[0] in {
        'screen_top0','screen_top1','screen_top2','screen_top3','screen_top4','screen_ui40',
        'doc_miner4','doc_pl2','photo_cv1','photo_cv6','photo_cv16','photo_sk3',
        'photo_sk8','photo_sk12','photo_ml1'} for r in rows])
    assert not np.any(np.max(q,axis=1)==0)
    best=-np.inf
    for mode in ['regret','root','relative']:
        regret=np.minimum(y.max(1,keepdims=True)-y,.20)
        target={'regret':regret*10,'root':np.sqrt(regret)*4,
                'relative':regret/(.01+regret.mean(1,keepdims=True))}[mode]
        for size in [(24,16),(48,24)]:
            m=learn(x[~valid],-target[~valid],size)
            k=choose(predict(x[valid],m),q[valid])
            v=score(y[valid],k)
            print(mode,size,v,flush=True)
            if v>best:
                best=v
                selected=mode,size
                answer=target
    m=learn(x,-answer,selected[1])
    np.savez('models/fit.npz',*m)
    print('selection',selected,'bytes',os.path.getsize('models/fit.npz'))
    assert os.path.getsize('models/fit.npz')<100000
    params=tune(q,y)
    order=np.argsort(-np.where(q>0,y,0).mean(0))
    print('quality rule',params,'fixed order',order)
    Path('models/rules.json').write_text(json.dumps(dict(tradeoff=params,fixed=order.tolist())))


def learn(x,y,size):
    norm=StandardScaler().fit(x)
    m=[norm.mean_.astype('f'),norm.scale_.astype('f')]
    for seed in (12,37,62,201):
        net=MLPRegressor(hidden_layer_sizes=size,random_state=seed,batch_size=48,
                         learning_rate_init=.003,max_iter=350,n_iter_no_change=25,
                         tol=1e-5,alpha=.003)
        net.fit(norm.transform(x).clip(-4,4),y.astype('f'))
        m.extend(j.astype('f') for pair in zip(net.coefs_,net.intercepts_) for j in pair)
    return m


if __name__=='__main__':
    train()
