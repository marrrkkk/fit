"""Non-neural JPEG policies. Constants are tuned on train images only."""
from fit.codec import search, scaled, full_grid, CONFIGS, encode
import numpy as np
import json
from pathlib import Path


def fallback(im,limit,order):
    for j in order:
        s,sub=CONFIGS[j]
        _,b=search(scaled(im,s),limit,sub)
        if b:
            return b
    raise ValueError('Infeasible limit')


def tradeoff(im,limit,params):
    options=full_grid(im,limit)
    a,b,c=params['tradeoff']
    def rank(j):
        scale,sub=CONFIGS[j]
        return a*np.log(scale)+np.log(1+min(options[j][0],b))+c*(sub==0)
    return options[max((j for j,(q,_) in enumerate(options) if q),key=rank)][1]


def rate_index(im,limit):
    return int(np.argmin(np.abs(np.array([.25,.5,1.,2.])-8*limit/(im.width*im.height))))


def pilot(im,limit):
    return np.log(limit/len(encode(im,42,2)))


def run(name,im,limit,params):
    if name=='tradeoff':
        return tradeoff(im,limit,params)
    if name=='native':
        order=[0,2,4,6,8]
    if name=='fixed':
        order=params['fixed']
    if name=='rate':
        order=params['rate'][rate_index(im,limit)]
    if name=='pilot':
        idx=np.searchsorted(params['edges'],pilot(im,limit))
        order=params['pilot'][idx]
    return fallback(im,limit,order)


def tune_more():
    from labels import image
    rows=[json.loads(s) for s in Path('data/train.jsonl').read_text().splitlines()]
    vals=np.array([r[-1] for r in rows])
    y=vals[:,:,2]
    ratio=np.array([pilot(image(k,v),limit) for k,v,_,limit,_ in rows])
    params=json.loads(Path('models/rules.json').read_text())
    def order(mask):
        # Select by mean score. An infeasible scale gets a fallback penalty.
        return np.argsort(-np.where(y[mask]>=0,y[mask],y[mask].max(1)[:,None]-.12).mean(0)).tolist()
    params['rate']=[order(np.arange(len(rows))%4==j) for j in range(4)]
    params['edges']=np.quantile(ratio,np.arange(1,12)/12).tolist()
    idx=np.searchsorted(params['edges'],ratio)
    params['pilot']=[order(idx==j) for j in range(12)]
    Path('models/baselines.json').write_text(json.dumps(params,indent=2))


if __name__=='__main__':
    tune_more()
