import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from PIL import Image


class CommandTest(unittest.TestCase):
    def test_cli(self):
        with tempfile.TemporaryDirectory() as td:
            original=Path(td)/'in.png'
            Image.new('RGB',(512,480),'navy').save(original)
            for mode in ('smart','swift','binary','guided','fast'):
                result=Path(td)/(mode+'.jpg')
                cmd=[sys.executable,'-m','fit',str(original),str(result),'--bytes','2500','--mode',mode]
                subprocess.run(cmd,check=True,capture_output=True)
                self.assertLessEqual(result.stat().st_size,2500)
                self.assertNotEqual(subprocess.run(cmd,capture_output=True).returncode,0)
