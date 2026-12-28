import io
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from core import load, predict, descriptors, compress
from generate import source


class TestExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load()

    def test_size(self):
        self.assertLess(Path('fit1.npz').stat().st_size, 100000)

    def test_reject_invalid(self):
        for mode,limit in [('RGB',4000),('L',0),('L',100)]:
            with self.assertRaises(ValueError):
                compress(Image.new(mode,(512,224)),limit,self.model)

    def test_inference_and_budgets(self):
        for i in (24,45,77,85):
            im,_,_,_=source(i)
            for cap in (2500,3500,5000,7000):
                pred=predict(descriptors(im,cap),self.model)
                self.assertEqual(pred.shape,(5,))
                self.assertTrue(np.isfinite(pred).all())
                data=compress(im,cap,self.model)
                self.assertLessEqual(len(data),cap)
                self.assertEqual(data,compress(im,cap,self.model))
                with Image.open(io.BytesIO(data)) as out:
                    self.assertEqual(out.format,'JPEG')
                    out.load()

if __name__=='__main__':
    unittest.main()
