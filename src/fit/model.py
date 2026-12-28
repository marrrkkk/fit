"""NumPy-only inference with byte-checked Pillow JPEG output."""
from pathlib import Path
import numpy as np
from PIL import Image
from .codec import CONFIGS, scaled, encode, search


def features(im, cap, *, sparse=False):
    w,h=im.size
    # Four strips at original resolution. JPEG MCU-aligned boundaries.
    sample=Image.new('RGB',(w,64))
    for i,t in enumerate((.17,.39,.61,.83)):
        y=16*max(0,round((h-16)*t/16))
        sample.paste(im.crop((0,y,w,y+16)),(0,16*i))
    n=sample.width*64
    low,med,high,full=[max(1,len(encode(sample,q,sub))-625)/n
                       for q,sub in ((12,2),(42,2),(83,2),(42,0))]
    a=np.asarray(sample)[::4 if sparse else 1,::2,:].astype('f')
    y=(a[:,:,0]+2*a[:,:,1]+a[:,:,2])*.25
    dy=np.abs(np.diff(y,axis=1))
    c=a[:,:,0]-a[:,:,2]
    dc=np.abs(np.diff(c,axis=1))
    budget=max(cap-625,1)/(w*h)
    return np.array([np.log(budget),np.log(budget/low),np.log(budget/med),np.log(budget/high),
        np.log(budget/full),low,med,high,full,low/med,med/high,full/med,
        y.std(),dy.mean(),dy.std(),(dy<1).mean(),(dy>20).mean(),(dy>85).mean(),
        c.std(),dc.mean(),dc.std(),(dc>8).mean(),(dc>35).mean(),
        dc.mean()/(dy.mean()+.1),np.abs(c).mean(),(np.abs(c)<3).mean(),
        (y>250).mean(),(y<8).mean()],dtype='f')


def load(path):
    with np.load(path,allow_pickle=False) as f:
        return [f[k] for k in f.files]


def predict(x,model):
    v=np.clip((x-model[0])/model[1],-4,4)
    output=0
    for i in range(2,len(model),6):
        a,b,c,d,e,f=model[i:i+6]
        output+=np.maximum(np.maximum(v@a+b,0)@c+d,0)@e+f
    return output/((len(model)-2)//6)


def compress(im, cap, model, *, minimum=1):
    if im.mode!='RGB' or min(im.size)<32:
        raise ValueError('Expected RGB input of at least 32 pixels on each side')
    if cap<=0:
        raise ValueError('Positive limit required')
    scores=predict(features(im,cap),model)
    for j in np.argsort(-scores[:10]):
        scale,sub=CONFIGS[j]
        q,data=search(scaled(im,scale),cap,sub,minimum=minimum)
        if data is not None and len(data)<=cap:
            return data
    raise ValueError('No feasible JPEG found')


def guided_search(im,limit,sub,guess,*,exact=False,balanced=False,minimum=1):
    """Bracket target bytes using an initial Q prediction, then interpolate."""
    import math
    q=min(95,max(minimum,round(float(guess))))
    lower,upper=(minimum-1,0),(96,0)
    best=None
    for i in range(8):
        buf=encode(im,q,sub)
        n=len(buf)
        if n<=limit:
            best=buf
            lower=q,n
            if not exact and n>=limit*(.99 if balanced else .965):
                return best
        else:
            upper=q,n
        lo,nlo=lower
        hi,nhi=upper
        if hi-lo<=1:
            break
        if nlo and nhi:
            step=(limit-nlo)*(hi-lo)/(nhi-nlo)
            next_q=lo+round(step)
        else:
            # Approximate the local slope of log bytes as a function of quality.
            gain=min(28.,max(4.,min(1.15*q,1.6*(100-q))))
            next_q=q+round(gain*math.log(max(1,limit-600)/max(1,n-600)))
        q=max(lo+1,min(hi-1,next_q))
    if exact and hi-lo>1:
        return search(im,limit,sub,minimum=minimum)[1]
    if best is None and hi>minimum:
        b=encode(im,minimum,sub)
        return b if len(b)<=limit else None
    return best


def fast(im,cap,model,quality_model,*,exact=False,minimum=1):
    if im.mode!='RGB' or min(im.size)<32 or cap<=0:
        raise ValueError('Use RGB input at least 32x32 and a positive cap')
    x=features(im,cap)
    guess=predict(x,quality_model)*95
    for j in np.argsort(-predict(x,model)):
        scale,sub=CONFIGS[j]
        data=guided_search(scaled(im,scale),cap,sub,guess[j],exact=exact,minimum=minimum)
        if data is not None and len(data)<=cap:
            return data
    raise ValueError('No feasible JPEG found')

def balanced(im, cap, model, quality_model, *, minimum=1):
    """Use fewer samples for pixel statistics and stop within 1% of the cap."""
    if im.mode != 'RGB' or min(im.size) < 32 or cap <= 0:
        raise ValueError('Use RGB input at least 32x32 and a positive cap')
    x = features(im, cap, sparse=True)
    guess = predict(x, quality_model) * 95
    for j in np.argsort(-predict(x, model)):
        scale, sub = CONFIGS[j]
        data = guided_search(scaled(im,scale), cap, sub, guess[j], balanced=True, minimum=minimum)
        if data and len(data) <= cap:
            return data
    raise ValueError('No feasible JPEG found')


def adaptive(im, cap, model, quality_model, *, minimum=1):
    """Favor readable full-color edges on flat graphics. Respect the explicit floor."""
    if im.mode != "RGB" or min(im.size) < 32 or cap <= 0:
        raise ValueError("Use an RGB input at least 32x32 and a positive cap")
    x = features(im, cap, sparse=True)
    guess = predict(x, quality_model) * 95
    order = list(np.argsort(-predict(x, model)))
    # A full-size, near-minimum-quality encode can destroy colored glyphs.
    # Only raise the floor at native scale. Smaller options retain the user floor.
    flat = x[15] >= .58
    for j in order:
        scale, sub = CONFIGS[j]
        floor = max(7, minimum) if flat and scale == 1 else minimum
        data = guided_search(scaled(im, scale), cap, sub, guess[j],
                             balanced=True, minimum=floor)
        if not data:
            continue
        if flat and j == 0 and 0.90 < x[25] < 1 and guess[1] >= 20:
            # Sparse colored details on largely gray screens may be lost in 4:2:0.
            other = guided_search(im, cap, 0, guess[1], balanced=True, minimum=floor)
            if other and _screen_error(im, other) < _screen_error(im, data):
                return other
        return data
    if flat and minimum < 7:
        for sub in (2, 0):
            _, data = search(im, cap, sub, minimum=minimum)
            if data:
                return data
    scale = .25
    while min(im.size) * scale >= 32:
        _, data = search(scaled(im, scale), cap, 2, minimum=minimum)
        if data:
            return data
        scale *= .7
    raise ValueError("No JPEG fits. Increase the byte limit or lower the quality floor.")


def _screen_error(im, jpeg):
    from io import BytesIO
    with Image.open(BytesIO(jpeg)) as decoded:
        diff = np.asarray(im)[::4, ::4].astype("f") - np.asarray(decoded)[::4, ::4]
    return np.mean(diff * diff)
