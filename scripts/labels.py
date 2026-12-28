"""Measure all candidates in a shared CPU benchmark, grouped by source."""
from pathlib import Path
from multiprocessing import Pool
import ctypes as ct
import json,sys
from io import BytesIO
from PIL import Image
from fit.codec import full_grid

measure=ct.CDLL('./.cache/metric.so').measure
measure.argtypes=[ct.c_char_p,ct.c_char_p,ct.c_int,ct.c_int,ct.POINTER(ct.c_double)]
measure.restype=None
RATES=(.25,.5,1.,2.)


def quality(raw, size, b):
    if not b:
        return [-1.,0.]
    decoded=Image.open(BytesIO(b)).convert('RGB')
    if decoded.size!=size:
        decoded=decoded.resize(size,Image.Resampling.LANCZOS)
    res=(ct.c_double*2)()
    measure(raw,decoded.tobytes(),*size,res)
    return list(res)


def image(key,view):
    im=Image.open(f'.cache/images/{key}.png').convert('RGB')
    if view:
        w,h=im.size
        # Training-only crops of original pixels.
        x,y=round(w*.34),round(h*.34)
        im=im.crop((0,0,w-x,h-y) if view==1 else (x,y,w,h))
    return im


def evaluate(job):
    key,view,rate=job
    im=image(key,view)
    raw=im.tobytes()
    limit=max(1250,round(rate*im.width*im.height/8))
    out=[[q,len(b) if b else 0,*quality(raw,im.size,b)] for q,b in full_grid(im,limit)]
    assert any(r[0]>0 for r in out),(key,limit)
    return [key,view,rate,limit,out]


if __name__=='__main__':
    split=sys.argv[1]
    rows=json.loads(Path('data/sources.json').read_text())
    jobs=[(f"{row['id']}-{page}",view,rate) for row in rows if row['split']==split
          for page in row['pages'] for view in range(3 if split=='train' else 1) for rate in RATES]
    with Pool(7) as pool,open(f'data/{split}.jsonl','w') as f:
        for result in pool.imap(evaluate,jobs):
            print(json.dumps(result,separators=(',',':')),file=f,flush=True)
