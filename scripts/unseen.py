"""Fresh source groups. Run from the repository root with PYTHONPATH=src."""
from pathlib import Path
import csv, json, time, sys
from fit.model import adaptive, smart, features, _select
import numpy as np
from PIL import Image
from data import render
from labels import quality, RATES
from baselines import pilot, rate_index
from fit.model import load, guided_search
from fit.codec import scaled, CONFIGS

def main():

    terminal = '--terminal' in sys.argv
    followup = terminal or '--followup' in sys.argv
    guard = terminal or '--regression' in sys.argv
    label = 'terminal' if terminal else 'followup' if followup else 'unseen'
    src=json.loads(Path(f'data/{label}.json').read_text())
    prev=[row for name in ('sources','holdout','extra')
          for row in json.loads(Path(f'data/{name}.json').read_text())]
    if terminal:
        prev += json.loads(Path('data/followup.json').read_text())
    if followup:
        prev += json.loads(Path('data/unseen.json').read_text())
    assert not {s['repo'].lower() for s in src} & {s['repo'].lower() for s in prev}
    with np.load('.cache/training.npz') as d:
        x,z=d['x'],d['z']
    # Non-neural table, grouped by flatness and the Q42 strip cost ratio.
    # Order by average quality, and initialize Q at each cell's median.
    cells={}
    for flat in (False,True):
        mask=(x[:,15]>=.5)==flat
        edges=np.quantile(x[mask,2],np.arange(1,17)/17)
        for i in range(17):
            sub=z[mask & (np.searchsorted(edges,x[:,2])==i)]
            y=sub[:,:,2]
            cells[flat,i]=(np.where(y<0,y.max(1)[:,None]-.12,y).mean(0),
                           np.median(sub[:,:,0],axis=0))
        cells[flat]=edges
    new=[load('models/'+s+'.npz') for s in ('fit','quality')]
    assert not {s['blob'] for s in src} & {s['blob'] for s in prev}
    params=json.loads(Path('models/baselines.json').read_text())
    y=np.array([json.loads(s)[-1] for s in Path('data/train.jsonl').read_text().splitlines()])
    table=[np.median(y[j::4,:,0],0) for j in range(4)]
    model=load('archive/v04/fit.npz')
    qmodel=load('archive/v04/quality.npz')
    def run(name, im, cap):
        if name=='swift':
            return smart(im,cap,*new,swift=True,guard=guard)
        if name=='smart':
            return smart(im,cap,*new,guard=guard)
        if name in ('lookup','lookup-swift'):
            v=features(im,cap,sparse=True)
            flat=v[15]>=.5
            scores,guesses=cells[flat,np.searchsorted(cells[flat],v[2])]
            return _select(im,cap,1,v,scores.copy(),guesses,name=='lookup-swift',guard) or run('native',im,cap)
        if name=='adaptive':
            return adaptive(im,cap,model,qmodel)
        r=rate_index(im,cap)
        if name=='pilot':
            order=params['pilot'][np.searchsorted(params['edges'],pilot(im,cap))]
        else:
            order=params['rate'][r] if name=='rate' else [0,2,4,6,8]
        for j in order:
            s,sub=CONFIGS[j]
            buf=guided_search(scaled(im,s),cap,sub,table[r][j],balanced=True)
            if buf:
                return buf
        raise ValueError('Infeasible cap')
    rng=np.random.default_rng(321)
    methods=['smart','adaptive','pilot','rate','native','lookup']
    if followup:
        methods += ['swift','lookup-swift']
    if '--regression' in sys.argv:
        label += '-regression'
    with open(f'results/{label}.csv','w',newline='') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(['key','group','kind','bpp','cap','method','bytes','ssim','psnr','ms'])
        for row in src:
            for page,im in render(row):
                im.thumbnail((960,960),Image.Resampling.LANCZOS)
                key=row['id']+'-'+str(page)
                group=row['repo']
                for rate in RATES:
                    cap=max(1250,round(rate*im.width*im.height/8))
                    times={name:[] for name in methods}
                    outputs={}
                    for rep in range(4):
                        for name in rng.permutation(methods):
                            start=time.perf_counter_ns()
                            b=run(name,im,cap)
                            t=(time.perf_counter_ns()-start)/1e6
                            assert 0<len(b)<=cap
                            if rep:
                                assert outputs[name]==b
                                times[name].append(t)
                            outputs[name]=b
                    for name,b in outputs.items():
                        out.writerow([key,group,row['kind'],rate,cap,name,len(b),
                                      *quality(im.tobytes(),im.size,b),np.median(times[name])])
                    f.flush()

if __name__=='__main__':
    main()
