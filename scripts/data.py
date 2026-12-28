"""Download public inputs and verify Git blob hashes. Do not redistribute originals."""
import json, hashlib, os, urllib.request
from pathlib import Path
from io import BytesIO
import fitz
from PIL import Image, ImageOps

CACHE = Path(os.environ.get('FIT_INPUTS', '.cache/raw'))


def sources():
    return json.loads(Path('data/sources.json').read_text())


def read(row):
    path=CACHE/row['id']
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        url='https://raw.githubusercontent.com/{repo}/{ref}/{path}'.format(**row)
        with urllib.request.urlopen(url,timeout=60) as response:
            path.write_bytes(response.read())
    raw=path.read_bytes()
    if hashlib.sha1(b'blob %d\0'%len(raw)+raw).hexdigest()!=row['blob']:
        raise ValueError('Source differs from recorded revision: '+str(path))
    return raw


def render(row):
    raw=read(row)
    if row['path'].endswith('.pdf'):
        with fitz.open(stream=raw,filetype='pdf') as doc:
            for num in row['pages']:
                page=doc[num]
                zoom=1050/max(page.rect.width,page.rect.height)
                pix=page.get_pixmap(matrix=fitz.Matrix(zoom,zoom),alpha=False)
                yield num,Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
    else:
        im=ImageOps.exif_transpose(Image.open(BytesIO(raw)))
        if 'A' in im.getbands():
            bg=Image.new('RGB',im.size,'white')
            bg.paste(im,mask=im.getchannel('A'))
            im=bg
        yield 0,im.convert('RGB')


if __name__=='__main__':
    dest=Path('.cache/images')
    dest.mkdir(exist_ok=True,parents=True)
    for row in sources():
        for page,im in render(row):
            im.thumbnail((960,960),Image.Resampling.LANCZOS)
            im.save(dest/f"{row['id']}-{page}.png",compress_level=1)
