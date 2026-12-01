"""Only causal classical estimators; no imports of systems/tapes/evaluators."""
import pickle
import sys
import numpy as np
from .lqr import lqr


class PackedStats:
    def __init__(self,n,p,beta,prior=None):
        self.n,self.p,self.beta,self.count = n,p,float(beta),0
        self.packed = (beta*np.eye(p))[np.triu_indices(p)].copy()
        self.cross = np.zeros((n,p)) if prior is None else beta*prior.copy()

    def gram(self):
        g = np.zeros((self.p,self.p)); ix = np.triu_indices(self.p)
        g[ix] = self.packed
        return g+g.T-np.diag(np.diag(g))

    def update(self,Z,Y):
        assert Z.ndim == Y.ndim == 2 and Z.shape[0] == Y.shape[0]
        assert Z.shape[1] == self.p and Y.shape[1] == self.n
        self.packed += (Z.T@Z)[np.triu_indices(self.p)]
        self.cross += Y.T@Z; self.count += len(Z)

    def model(self):
        return np.linalg.solve(self.gram(),self.cross.T).T


class RecursiveRidge:
    def __init__(self,n,p,beta):
        self.P = np.eye(p)/beta; self.theta = np.zeros((n,p))
    def update(self,z,y):
        pz = self.P@z; k = pz/(1+z@pz)
        self.theta += np.outer(y-self.theta@z,k)
        self.P -= np.outer(k,z@self.P)


class Estimator:
    """A learner has only state derived from start/predict/update/end calls.

    Public goals/configuration are serialized and charged in each checkpoint.
    No retained tape, evaluator, RNG, future schedule, callback or file handles.
    """
    def __init__(self,method,n,m,H,beta,goals):
        if method not in {'Reset','Pooled','CtxStats','RLSBank','ModelBank','GainBank'}:
            raise ValueError(method)
        self.method,self.n,self.m,self.H,self.beta = method,n,m,H,beta
        self.goals = tuple(np.array(g,copy=True) for g in goals[:2])
        self.R = np.eye(m)
        self.bank = {}; self.current = None; self.r = None; self.s = None
        self.visit_count = 0; self.observations = 0
        if method in {'Pooled','CtxStats'}:
            self.current = PackedStats(n,(n+m)*(2 if method=='CtxStats' else 1),beta)

    def start(self,r,s):
        self.r,self.s = int(r),float(s); self.observations = 0; self.visit_count += 1
        p = self.n+self.m
        if self.method == 'RLSBank':
            if r not in self.bank:
                self.bank[r] = PackedStats(self.n,p,self.beta)
            self.current = self.bank[r]
        elif self.method in {'Reset','GainBank','ModelBank'}:
            prior = self.bank.get(r) if self.method == 'ModelBank' else None
            self.current = PackedStats(self.n,p,self.beta,prior)

    def features(self,Z):
        return np.concatenate((Z,self.s*Z),axis=1) if self.method=='CtxStats' else Z

    def model(self):
        if self.method=='ModelBank' and self.observations==0 and self.r in self.bank:
            return self.bank[self.r].copy()
        theta = self.current.model()
        if self.method=='CtxStats':
            p = self.n+self.m
            theta = theta[:,:p]+self.s*theta[:,p:]
        return theta

    def predict(self,Z):
        return Z@self.model().T

    def update(self,Z,Y):
        self.current.update(self.features(Z),Y)
        self.observations += len(Z)

    def gains(self,Q,goal):
        if self.method=='GainBank':
            if goal not in (0,1):
                return None
            if self.observations==0 and self.r in self.bank:
                return self.bank[self.r][goal].copy()
        theta = self.model()
        return lqr(theta[:,:self.n],theta[:,self.n:],Q,self.R,Q,self.H)[0]

    def end(self):
        if self.method=='ModelBank':
            self.bank[self.r] = self.model().copy()
        elif self.method=='GainBank':
            self.bank[self.r] = tuple(self.gains(q,i) for i,q in enumerate(self.goals))

    def snapshot(self):
        return pickle.dumps(self,protocol=5)


def inventory(learner):
    """Serialized bytes are an exact portable all-state measurement, not heap RSS.

    Also report distinct numerical buffers and recursive live Python heap size.
    Executable code/shared interpreter are process overhead, measured in RSS.
    """
    seen = set(); numeric = 0
    def walk(o):
        nonlocal numeric
        if id(o) in seen:
            return 0
        seen.add(id(o)); size = sys.getsizeof(o)
        if isinstance(o,np.ndarray):
            numeric += o.nbytes
            return size + (o.nbytes if not o.flags.owndata else 0)
        if isinstance(o,dict):
            return size+sum(walk(k)+walk(v) for k,v in o.items())
        if isinstance(o,(tuple,list)):
            return size+sum(walk(v) for v in o)
        if hasattr(o,'__dict__'):
            return size+walk(vars(o))
        return size
    heap = walk(learner)
    return dict(serialized_bytes=len(learner.snapshot()),numeric_bytes=numeric,python_heap_bytes=heap)
