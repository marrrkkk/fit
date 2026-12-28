import argparse
from pathlib import Path
from PIL import Image, ImageOps
from . import load, compress, fast


def main():
    p=argparse.ArgumentParser(description='Encode a standard RGB JPEG under a byte cap.')
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--bytes',type=int,required=True)
    p.add_argument('--models',type=Path,default=Path('models'))
    p.add_argument('--mode', choices=['guided','fast','binary'], default='guided')
    args=p.parse_args()
    model=load(args.models/'fit.npz')
    with Image.open(args.input) as src:
        if getattr(src,'n_frames',1)>1 or 'A' in src.getbands() or 'transparency' in src.info:
            p.error('Flatten transparency or select one frame before encoding.')
        im=ImageOps.exif_transpose(src).convert('RGB')
        data=(fast(im,args.bytes,model,load(args.models/'quality.npz'),exact=args.mode=='guided') if args.mode!='binary'
              else compress(im,args.bytes,model))
    with args.output.open('xb') as f:
        f.write(data)
    print(f'{len(data)} bytes')


if __name__=='__main__':
    main()
