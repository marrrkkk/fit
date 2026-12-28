"""Group bootstrap over independent sources, retaining all byte caps."""
import sys
terminal = "--terminal" in sys.argv
followup = terminal or "--followup" in sys.argv
fresh = followup or "--unseen" in sys.argv
compare = "--adaptive" in sys.argv
primary = "smart" if terminal else "swift" if followup else "smart" if fresh else "adaptive" if compare else "balanced"
import csv
import json
from pathlib import Path
import numpy as np

rows = list(csv.DictReader(Path('results/terminal.csv' if terminal else 'results/followup.csv' if followup else 'results/unseen.csv' if fresh else 'results/adaptive.csv' if compare else 'results/holdout.csv').open()))
methods = ['balanced', 'guided', 'native', 'pilot', 'rate']
if compare: methods[1]=primary
if fresh: methods = ['smart','adaptive','pilot','rate','native','lookup']
if followup: methods += ['swift','lookup-swift']
manifest = json.loads(Path('data/terminal.json' if terminal else 'data/followup.json' if followup else 'data/unseen.json' if fresh else 'data/holdout.json').read_text())
expected = {(r['id']+'-'+str(page), rate, method)
            for r in manifest for page in r['pages']
            for rate in (.25,.5,1.,2.) for method in methods}
keys = [(r['key'],float(r['bpp']),r['method']) for r in rows]
assert len(keys)==len(expected) and set(keys)==expected
assert all(0<int(r['bytes'])<=int(r['cap']) for r in rows)
rng = np.random.default_rng(71)
for kind in ['all','photo','screen','doc']:
    sample = [r for r in rows if kind=='all' or r['kind']==kind]
    if not sample: continue
    matrix = {}
    for name in methods:
        sub = sorted((r for r in sample if r['method']==name),key=lambda r:(r['key'],r['bpp']))
        matrix[name]=np.array([[float(r[k]) for k in ('ssim','psnr','ms')] for r in sub])
    groups = np.array([r['group'] for r in sub])
    mask = groups[None,:]==np.unique(groups)[:,None]
    n=len(mask)
    counts=rng.multinomial(n,np.full(n,1/n),size=5000)
    print(kind,len(groups)//4,'images',n,'groups')
    for name,a in matrix.items():
        delta = (matrix[primary]-a)[:,[0,2]]
        boot = counts@(mask@delta)/(counts@mask.sum(1))[:,None]
        print(name,'SSIM %.6f PSNR %.3f median %.3f p95 %.3f'%
              (*a[:,:2].mean(0),*np.percentile(a[:,2],[50,95])))
        if name!=primary:
            print('  '+primary+' minus row, means and paired 95% bounds (SSIM, ms)',
                  np.round(np.column_stack((delta.mean(0),np.percentile(boot,[2.5,97.5],axis=0).T)),6).tolist())
