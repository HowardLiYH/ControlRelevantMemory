"""Descriptive aggregation only; suites, not visits or goals, are independent units."""
import numpy as np


def describe(values):
    a=np.asarray(values,dtype=float)
    if len(a)==0 or not np.isfinite(a).all(): raise ValueError('missing/nonfinite observations')
    return dict(n=len(a),mean=float(a.mean()),minimum=float(a.min()),maximum=float(a.max()),
                sample_sd=float(a.std(ddof=1)) if len(a)>1 else None)
