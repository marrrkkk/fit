import os
import unittest
from core import load
from generate import source
from inspect_fit import compress_inspected


class InspectTest(unittest.TestCase):
    def test_export(self):
        self.assertLess(os.path.getsize('inspect.npz'),100000)
        model=load('inspect.npz')
        for i in (10,11,15):
            im,_,cap,_=source(i)
            data=compress_inspected(im,cap,model)
            self.assertLessEqual(len(data),cap)
            self.assertGreater(len(data),0)
        with self.assertRaises(ValueError):
            compress_inspected(im,50,model)
