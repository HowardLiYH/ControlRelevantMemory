"""Evaluator-only generation; learners must never import this module."""
import numpy as np


def rng(seed,*key):
    if not 110000 <= seed < 111000:
        raise ValueError('only development seed namespace is enabled')
    return np.random.default_rng(np.random.SeedSequence(seed,spawn_key=key))


def plants(seed,related,n=4,m=2):
    g = rng(seed,0)
    def draw():
        a = g.normal(size=(n,n)); a *= .75/max(np.linalg.norm(a,2),1e-12)
        b = g.normal(scale=1/np.sqrt(n),size=(n,m))
        return a,b
    if related:
        a,b = draw()
        ea = g.normal(size=(n,n)); ea *= .08/np.linalg.norm(ea,2)
        eb = g.normal(size=(n,m)); eb *= .2/np.linalg.norm(eb)
        return [(a+s*ea,b+s*eb) for s in (-1,0,1)]
    return [draw() for _ in range(3)]


def tape(A,B,gen,segments=20,length=10,variance=.01):
    n,m = B.shape; Z=[]; Y=[]
    for _ in range(segments):
        x = gen.normal(size=n)
        for _ in range(length):
            u = gen.uniform(-1,1,size=m)
            y = A@x+B@u+gen.normal(scale=np.sqrt(variance),size=n)
            Z.append(np.r_[x,u]); Y.append(y); x=y
    return np.array(Z),np.array(Y)
