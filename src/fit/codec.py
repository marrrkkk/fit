"""Standard RGB JPEG candidates. Subsampling 2 is 4:2:0, 0 is 4:4:4."""
from io import BytesIO
from PIL import Image

CONFIGS = [(s, sub) for s in (1., .83, .67, .50, .36) for sub in (2,0)]


def scaled(im, scale):
    if scale == 1:
        return im
    return im.resize(tuple(max(1,round(v*scale)) for v in im.size),Image.Resampling.LANCZOS)


def encode(im, q, sub):
    buf=BytesIO()
    im.save(buf,format='JPEG',quality=int(q),subsampling=sub)
    return buf.getvalue()


def search(im, limit, sub, *, minimum=1):
    lo,hi=minimum,95
    best=(0,None)
    while lo<=hi:
        q=(lo+hi)//2
        data=encode(im,q,sub)
        if len(data)<=limit:
            best=q,data
            lo=q+1
        else:
            hi=q-1
    return best


def full_grid(im, limit):
    out=[]
    for scale,sub in CONFIGS:
        if sub==2:
            small=scaled(im,scale)
        out.append(search(small,limit,sub))
    return out
