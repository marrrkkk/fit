"""Report the effect of the final dark-background guard on already scored sets."""
import csv
import json
from pathlib import Path
from PIL import Image
from data import render
from fit import Encoder
from fit.model import features, smart
from labels import quality, RATES


encoder = Encoder()
for name in ('unseen','followup','terminal'):
    table = {(r['key'],int(r['cap'])):float(r['ssim'])
             for r in csv.DictReader(open('results/'+name+'.csv')) if r['method']=='smart'}
    delta = []
    for row in json.loads(Path(f'data/{name}.json').read_text()):
        for page,im in render(row):
            im.thumbnail((960,960),Image.Resampling.LANCZOS)
            x = features(im,10000,sparse=True)
            if x[15] < .5 or x[27] <= .5:
                continue
            for rate in RATES:
                cap = max(1250,round(rate*im.width*im.height/8))
                key = row['id']+'-'+str(page)
                before = smart(im,cap,encoder.model,encoder.quality,guard=False)
                after = encoder.encode(im,cap)
                assert max(len(before),len(after)) <= cap
                old,new = [quality(im.tobytes(),im.size,b)[0] for b in (before,after)]
                assert abs(table[key,cap]-(new if name=='terminal' else old)) < 1e-6
                delta.append(new-old)
                print(key,rate,'before %.6f after %.6f'%(old,new))
    print(name,len(delta),'eligible cases out of',len(table),'mean SSIM change across all cases',sum(delta)/len(table))
