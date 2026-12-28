"""Spot-check regenerated pixels, features, OCR labels and the export."""
from generate import init,row
from prepare import extract
from train import data, np

if __name__ == '__main__':
    init()
    for a,b in [(0,2400),(2400,3600)]:
        rows,x,_,_=data(a,b)
        for i in (a,a+1,b-1):
            assert row(i)==rows[i-a]
            np.testing.assert_allclose(extract(i),x[i-a],atol=1e-6)
    print('Cached score and feature spot checks passed')
