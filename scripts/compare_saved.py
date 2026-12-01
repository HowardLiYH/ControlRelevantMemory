"""Compare a deterministic rerun's scientific rows, allowing runtime byte metadata drift."""
import argparse
import csv
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('reference',type=Path)
p.add_argument('replay',type=Path)
a=p.parse_args()
checked=0
for sub,metrics in [('linear/raw.csv',{'J','J_star','excess','mse','noiseless_mse'}),
                    ('linear/prequential.csv',{'mse'}),
                    ('pendulum/raw.csv',{'cost','effort'})]:
    first=list(csv.DictReader((a.reference/sub).open()))
    second=list(csv.DictReader((a.replay/sub).open()))
    assert len(first)==len(second),sub
    for x,y in zip(first,second):
        assert x.keys()==y.keys()
        for key in x:
            if key.endswith('_bytes'): continue  # Python/build metadata is separately reported.
            if key in metrics and x[key]!='':
                np.testing.assert_allclose(float(x[key]),float(y[key]),rtol=1e-9,atol=1e-10)
            else: assert x[key]==y[key],(sub,key,x[key],y[key])
        checked+=1
print(f'PASS: {checked} saved scientific rows agree; byte fields excluded from portability comparison')
