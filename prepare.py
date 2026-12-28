import sys
from multiprocessing import Pool
from generate import source
from core import descriptors, features
import numpy as np


def extract(i):
    im, _, cap, _ = source(i)
    return np.r_[features(im,cap,"pilot"),descriptors(im,cap)]


if __name__=='__main__':
    start,stop = map(int,sys.argv[1:])
    with Pool(3) as pool:
        np.save(f'x-{start}.npy',np.array(pool.map(extract,range(start,stop))))
