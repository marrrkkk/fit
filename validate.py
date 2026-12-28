"""Audit all reported Fit-1 output sizes against the exported inference API."""
from multiprocessing import Pool
from generate import source
from core import load, compress
import csv

def init():
    global model
    model=load()

def audit(row):
    im,_,cap,_=source(int(row['id']))
    data=compress(im,cap,model)
    if len(data)!=int(row['fit1_bytes']) or not 0<len(data)<=cap:
        raise ValueError(row['id'])
    return 1

if __name__=='__main__':
    with Pool(3,initializer=init) as pool:
        for name in ['test.csv','replication.csv']:
            with open(name) as f:
                count=sum(pool.imap(audit,csv.DictReader(f),chunksize=16))
            print(name,count,'verified')
