"""Fit-1 numeric document JPEG controller. Only Pillow and NumPy at runtime."""
import io
import numpy as np
from PIL import Image

SCALES = [1, .82, .66, .52, .40]


def shrink(im, s):
    if s == 1:
        return im
    size = tuple(max(1, round(n*s)) for n in im.size)
    return im.resize(size, Image.Resampling.LANCZOS)


def encode(im, q):
    f = io.BytesIO()
    im.save(f, 'JPEG', quality=q)
    return f.getvalue()


def fit(im, s, cap):
    """Keep a feasible JPEG on every successful step of the quality search."""
    x = shrink(im, s)
    lo, hi = 1, 95
    best = (0, None)
    while lo <= hi:
        q = (lo+hi)//2
        b = encode(x, q)
        if len(b) <= cap:
            best = q, b
            lo = q+1
        else:
            hi = q-1
    return best


def features(im, cap, mode):
    """Lightweight baseline descriptors from the first prototype."""
    a = np.asarray(im, dtype=np.float32)
    pilot = len(encode(im, 30)) if mode == 'pilot' else 1
    z = a.std(axis=1)
    mask = z > np.percentile(z, 10)+.3*(np.percentile(z, 95)-np.percentile(z, 10))
    runs = np.diff(np.flatnonzero(np.diff(np.r_[False, mask, False])))[::2]
    runs = runs[runs >= 3]
    h = np.median(runs) if len(runs) else 0
    return np.array([h, cap/a.size, pilot/a.size, cap/pilot], dtype=np.float32)


def descriptors(im, cap):
    """Estimate paper contrast, stroke thickness, background noise and complexity."""
    a = np.asarray(im)
    n = a.size
    pilot = len(encode(im, 30))
    # Sparse columns for line detection. Horizontal differences ignore shading.
    v = a[:, ::4].astype(np.float32)
    diff = np.abs(np.diff(v, axis=1))
    energy = (diff**2).mean(1)
    z = np.sqrt(energy)
    low, high = np.percentile(z, [10, 95])
    active = z > low + .3*(high-low)
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    runs = np.diff(edges)[::2]
    runs = runs[runs >= 3]
    height = np.median(runs) if len(runs) else 1.
    h = max(1.,height)
    # Edge counts estimate stroke width after normalizing uneven illumination.
    sub = a[::3, :].astype(np.float32)
    profile = sub.max(0) if sub.shape[0] < 3 else np.partition(sub, -3, axis=0)[-3]
    ink = profile-sub
    hist = np.cumsum(im.histogram())
    p = hist.searchsorted(n*np.array([.003,.01,.03,.07,.25,.5,.95]))
    contrast = max(5.,p[5]-p[0])
    mask = ink > contrast*.55 + low*.9
    area = mask.sum()
    crossings = np.count_nonzero(mask[:,1:] != mask[:,:-1])
    thickness = 2*area/max(1,crossings)
    dx = np.abs(np.diff(sub,axis=1))
    return np.array([
        h,cap/n,pilot/n,cap/pilot,low,high,z.mean(),z.std(),active.mean(),
        *p,contrast,high/contrast,low/contrast,area/sub.size,crossings/sub.size,
        thickness,thickness/h,area/(1+h),cap/(1+area),cap/(1+crossings),
        cap/(contrast*h),cap/h,cap*h/pilot,cap/contrast,
        dx.mean(),dx.std(),(dx>contrast*.4).mean(),(dx>contrast*.7).mean(),
        (dx>contrast*.2).mean(),dx.std()/contrast,
        (ink>contrast*.85).mean(),(ink>contrast*.35).mean(),
        np.log(cap/pilot),np.log(h),np.log(contrast),
    ], dtype=np.float32)


def load(path='fit1.npz'):
    with np.load(path, allow_pickle=False) as f:
        return [f[k] for k in f.files]


def predict(x, model):
    """Average ReLU networks with shared input scaling."""
    y = np.clip((x-model[0])/model[1], -5, 5)
    result = 0
    for j in range(2,len(model),6):
        a,b,c,d,e,f = model[j:j+6]
        result = result + np.maximum(np.maximum(y@a+b,0)@c+d,0)@e+f
    return result/((len(model)-2)//6)


def compress(im, cap, model):
    if im.mode != 'L':
        raise ValueError('Only 8-bit grayscale is supported')
    if cap <= 0:
        raise ValueError('Positive byte limit required')
    k = int(predict(descriptors(im,cap),model).argmax())
    for s in SCALES[k:]:
        q,b = fit(im,s,cap)
        if b is not None and len(b) <= cap:
            return b
    raise ValueError('No feasible setting found')


if __name__=='__main__':
    import sys
    from pathlib import Path
    _,src,limit,dest=sys.argv
    data=compress(Image.open(src),int(limit),load(Path(__file__).with_name('fit1.npz')))
    with open(dest,'xb') as f:
        f.write(data)
