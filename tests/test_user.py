import argparse
from io import BytesIO
import unittest
from PIL import Image
from fit import Encoder
from fit.__main__ import size
from fit.codec import encode


class UserTests(unittest.TestCase):
    def test_limits(self):
        for text, count in [('500KB',500000),('1.5mb',1500000),('512 KiB',524288),('5',5)]:
            self.assertEqual(size(text),count)
        for text in ['0','-1','1kbps','nan']:
            with self.assertRaises(argparse.ArgumentTypeError):
                size(text)

    def test_floor(self):
        im=Image.open('experiments/digits/example.png').convert('RGB')
        expected=Image.open(BytesIO(encode(im,50,2))).quantization[0]
        for mode in ('smart','swift','adaptive','guided','balanced','fast','binary'):
            encoder=Encoder(mode,min_quality=50)
            b=encoder.encode(im,6500)
            self.assertLessEqual(len(b),6500)
            out=Image.open(BytesIO(b))
            self.assertTrue(all(x<=y for x,y in zip(out.quantization[0],expected)))
            self.assertLess(out.width,im.width)
            with self.assertRaises(ValueError):
                encoder.encode(im,100)
        with self.assertRaises(ValueError):
            Encoder(min_quality=96)
