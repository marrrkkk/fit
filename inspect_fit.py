"""Second-stage option. Evaluate the actual JPEG candidates without OCR."""
import io
import numpy as np
from PIL import Image
from scipy.ndimage import label
from core import fit, SCALES, descriptors, load, predict


def describe(im):
    # Refine the foreground threshold twice for a two-tone document.
    hist=np.array(im.histogram())
    count=hist.cumsum()
    sums=(hist*np.arange(256)).cumsum()
    total=count[-1]
    t=np.clip(np.searchsorted(count,.02*total),1,254)
    for _ in range(3):
        black=sums[t]/max(1,count[t])
        white=(sums[-1]-sums[t])/max(1,total-count[t])
        t=int((black+white)/2)
    mask=np.array(im)<t
    components,n=label(mask)
    sizes=np.bincount(components.ravel())[1:]
    _,holes=label(~mask)
    area=mask.sum()
    perimeter=np.count_nonzero(np.diff(mask,axis=0))+np.count_nonzero(np.diff(mask,axis=1))
    return mask,np.array([t,white-black,np.log1p(n),np.log1p(holes),area,perimeter,
        (sizes>10).sum(),(sizes>25).sum(),(sizes>50).sum(),
        (sizes>100).sum(),sizes.max(initial=0),perimeter/max(1,area),
        np.log1p((sizes<6).sum())],dtype=np.float32)


def candidates(im,cap):
    x=descriptors(im,cap)
    mask,a=describe(im)
    den=max(1,mask.sum())
    raw=np.asarray(im,dtype=np.float32)
    out=[]
    for scale in SCALES:
        q,buf=fit(im,scale,cap)
        decoded=Image.open(io.BytesIO(buf)).resize(im.size,Image.Resampling.LANCZOS) if buf else im
        m,b=describe(decoded)
        error=np.abs(raw-np.asarray(decoded,dtype=np.float32))
        iou=(mask&m).sum()/max(1,(mask|m).sum())
        diff=np.abs(b-a)/(a+1)
        h=scale*x[0]
        vec=np.r_[x,a,b,diff,scale,q,np.log(1+q),h,h*x[21]/x[0],q*x[16],iou,
            (mask&~m).sum()/den,(~mask&m).sum()/den,
            error.mean(),error.std(),error[mask].sum()/den,
            np.log1p(min(h,10))*3.25+np.log1p(min(q,60)),
            abs(b[2]-np.log(91)),abs(b[3]-np.log(55))]
        out.append((buf,vec.astype('f')))
    return out


def select(matrix,model):
    score=predict(matrix,model).reshape(-1,5)
    valid=matrix[...,81].reshape(-1,5)>0
    return np.where(valid,score,-np.inf).argmax(1)


def compress_inspected(im,cap,model):
    if im.mode!='L':
        raise ValueError('Expected grayscale')
    items=candidates(im,cap)
    j=select(np.array([v for b,v in items]),model)[0]
    b=items[j][0]
    if not b or len(b)>cap:
        raise ValueError('No feasible JPEG')
    return b


def extract(i):
    from generate import source
    im,_,cap,_=source(i)
    return [v for b,v in candidates(im,cap)]


if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(7) as pool:
        np.save('measured.npy',np.array(pool.map(extract,range(2400),chunksize=8)))
