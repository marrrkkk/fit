from io import BytesIO
from pathlib import Path
import unittest
import json
from PIL import Image,ImageDraw
from fit import load, compress, fast


class FitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=load('models/fit.npz')
        cls.quality=load('models/quality.npz')

    def test_size(self):
        self.assertLess(sum(p.stat().st_size for p in Path('models').glob('*.npz')),100000)

    def test_limit(self):
        im=Image.new('RGB',(400,320),'white')
        d=ImageDraw.Draw(im)
        for i in range(0,300,15):
            d.text((4,i),'Subscale / fit 102987 ABCDEFG',fill='navy')
        for f,models in [(compress,[self.model]),(fast,[self.model,self.quality])]:
            for cap in (1500,3800,6400):
                b=f(im,cap,*models)
                self.assertLessEqual(len(b),cap)
                with Image.open(BytesIO(b)) as image:
                    self.assertEqual(image.format,'JPEG')
                    image.load()
            with self.assertRaises(ValueError):
                f(im,17,*models)
            with self.assertRaises(ValueError):
                f(im.convert('RGBA'),2000,*models)

    def test_split(self):
        rows=json.loads(Path('data/sources.json').read_text())
        for attr in ('blob','id'):
            a,b=[{r[attr] for r in rows if r['split']==split} for split in ('train','test')]
            self.assertFalse(a&b)
        a,b=[{r['repo'] for r in rows if r['kind']=='screen' and r['split']==s} for s in ('train','test')]
        self.assertFalse(a&b)

    def test_unseen_sources(self):
        prev = [r for name in ('sources','holdout','extra')
                for r in json.loads(Path(f'data/{name}.json').read_text())]
        for name in ('unseen','followup','terminal'):
            fresh = json.loads(Path(f'data/{name}.json').read_text())
            for field in ('id','blob','repo'):
                self.assertTrue({r[field].lower() for r in fresh}.isdisjoint(
                    r[field].lower() for r in prev))
            self.assertEqual(len(fresh),len(set(r['blob'] for r in fresh)))
            prev.extend(fresh)

    def test_smart(self):
        from fit import Encoder
        enc = Encoder()
        self.assertEqual(enc.mode,'smart')
        im = Image.new('RGB',(640,480),'white')
        draw = ImageDraw.Draw(im)
        for y in range(0,480,22):
            draw.text((12,y),'File   Edit   Tools   Help   12345',fill='#25719c')
        for cap in (9000,20000,90000):
            data = enc.encode(im,cap)
            self.assertLessEqual(len(data),cap)
            self.assertEqual(data,enc.encode(im,cap))
            Image.open(BytesIO(data)).verify()
        with self.assertRaises(ValueError):
            Encoder('smart','archive/v04').encode(im,9000)

    def test_dark_background(self):
        from fit import Encoder
        im = Image.new('RGB',(640,480),'black')
        draw = ImageDraw.Draw(im)
        for y in range(0,480,14):
            draw.text((40,y),'Screen  12  34  56  '*4,fill='lightgreen')
        for mode in ('smart','swift'):
            b = Encoder(mode).encode(im,12000)
            self.assertLessEqual(len(b),12000)
            with Image.open(BytesIO(b)) as result:
                self.assertEqual(result.getpixel((0,0)),(0,0,0))
