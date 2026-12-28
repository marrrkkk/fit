import os
os.environ['OMP_THREAD_LIMIT']='1'
import ctypes as c,re, numpy as np, json
from PIL import ImageDraw,ImageFont
from core import Image, SCALES, fit, io
from multiprocessing import Pool
FONTS=['dejavu/DejaVuSans','dejavu/DejaVuSerif','liberation/LiberationMono-Regular','liberation/LiberationSans-Regular','dejavu/DejaVuSans-Bold','liberation/LiberationSerif-Regular','dejavu/DejaVuSansMono','liberation/LiberationSans-Bold']
FONTS += ['dejavu/DejaVuSerif-Bold','liberation/LiberationMono-Bold','open-sans/OpenSans-Regular','open-sans/OpenSans-Bold']
def source(i):
    r=np.random.default_rng(i+120000)
    f=int(r.integers(8)) if i<3000 or 50000<=i<51800 or 60000<=i<61200 else 8+i%4
    size=int(r.integers(13,31))
    font=ImageFont.truetype('/usr/share/fonts/truetype/'+FONTS[f]+'.ttf',size)
    noise=float(r.choice([0,0,3,7,12,18]))
    bg=int(r.integers(210,256))
    ink=int(r.integers(5,151))
    im=Image.new('L',(512,224),bg)
    d=ImageDraw.Draw(im)
    vals=[]
    for j in range(5):
        line=[str(v) for v in r.integers(100000,1000000,3)]
        vals+=line
        for k,v in enumerate(line):
            d.text((int(r.integers(9,24))+166*k,6+42*j),v,fill=ink,font=font)
    if i%2:
        from PIL import ImageFilter
        im=im.filter(ImageFilter.GaussianBlur(float(r.choice([0,.4,.8,1.1]))))
        # Simulated shaded paper
        ramp=np.linspace(-1,1,512)*r.uniform(-33,33)
        im=Image.fromarray(np.clip(np.asarray(im)+ramp,0,255).astype('uint8'))
    if noise: im=Image.fromarray(np.clip(np.asarray(im)+r.normal(0,noise,(224,512)),0,255).astype('uint8'))
    return im,vals,int(r.choice([2500,3500,5000,7000])),[f,size,noise,bg,ink]
def init():
    global api,t
    t=c.CDLL('libtesseract.so.5')
    t.TessBaseAPICreate.restype=c.c_void_p
    api=c.c_void_p(t.TessBaseAPICreate())
    if not api or t.TessBaseAPIInit3(api,None,b'eng') != 0:
        raise RuntimeError('Tesseract requires English trained data')
    t.TessBaseAPISetPageSegMode(api,6)
    t.TessBaseAPISetVariable(api,b'tessedit_char_whitelist',b'0123456789')
    t.TessBaseAPIGetUTF8Text.restype=c.c_void_p
    from multiprocessing.util import Finalize
    Finalize(None, t.TessBaseAPIDelete, args=(api,), exitpriority=10)
def score(im,vals):
    data=im.tobytes()
    t.TessBaseAPISetImage(api,data,im.width,im.height,1,im.width)
    t.TessBaseAPISetSourceResolution(api,150)
    p=c.c_void_p(t.TessBaseAPIGetUTF8Text(api))
    if not p:
        raise RuntimeError('Tesseract returned a null result')
    s=re.sub(rb'\D',b'',c.string_at(p))
    t.TessDeleteText(p)
    t.TessBaseAPIClear(api)
    return sum(v.encode() in s for v in vals)
def row(i):
    im,v,cap,meta=source(i)
    a=[i,cap,meta,score(im,v)]
    for s in SCALES:
        q,b=fit(im,s,cap)
        a.append([q,len(b),score(Image.open(io.BytesIO(b)).resize(im.size,Image.Resampling.LANCZOS),v)] if b else [0,0,0])
    return a
if __name__=='__main__':
    import sys
    start,stop=map(int,sys.argv[1:])
    with Pool(7,initializer=init) as pool,open(f'scores-{start}.jsonl','w') as f:
        for a in pool.imap(row,range(start,stop)):
            print(json.dumps(a),file=f,flush=True)
