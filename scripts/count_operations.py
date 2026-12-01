"""Instrumentation replay, never a new scientific unit or tuning run.

Count public NumPy solver/factorization calls in the identical frozen programs.
Preserve replay artifacts and require exact primary-row equality to archived runs.
"""
import collections
import argparse
import csv
import json
from pathlib import Path
import runpy
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument('--out',required=True)
p.add_argument('--only',choices=['linear','pendulum','both'],default='both')
args=p.parse_args()
OUT=ROOT/args.out
OUT.mkdir(exist_ok=False)
counts=collections.Counter()
for name in ('solve','svd','eigh','eigvalsh','qr','cholesky','lstsq','inv'):
    original=getattr(np.linalg,name)
    def counted(*args,_name=name,_function=original,**kwargs):
        counts[_name+':'+str(tuple(np.shape(args[0])))]+=1
        return _function(*args,**kwargs)
    setattr(np.linalg,name,counted)

result={'purpose':'Deterministic resource instrumentation; not independent replication',
        'scope':'Explicit np.linalg calls; implicit BLAS/LAPACK internals are not counted separately'}
for module,folder in (('crm.runner','linear'),('crm.pendulum','pendulum')):
    if args.only not in ('both',folder): continue
    counts.clear()
    sys.argv=[module,'--out',str(OUT/folder)]
    runpy.run_module(module,run_name='__main__',alter_sys=True)
    original=list(csv.DictReader((ROOT/'results/A2'/folder/'raw.csv').open()))
    replay=list(csv.DictReader((OUT/folder/'raw.csv').open()))
    differences=collections.Counter()
    for x,y in zip(original,replay):
        for key in x:
            if x[key]!=y[key]: differences[key]+=1
    assert len(original)==len(replay)
    result[folder]={'calls':dict(sorted(counts.items())), 'rows':len(replay),
                    'different_fields':dict(differences)}
    assert set(differences)<={'python_heap_bytes'}, 'scientific/serialized/numeric state changed'
    (OUT/'operation_counts.json').write_text(json.dumps(result,indent=2))
(OUT/'operation_counts.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
