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
