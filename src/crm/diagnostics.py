import numpy as np
from .lqr import geometry,lqr,evaluate


def geometry_diagnostic(A,B,theta,stats,goals,H,X0,W,gen):
    n,m=B.shape; d=theta.size; R=np.eye(m)
    def task(t):
        return sum(geometry(t[:,:n],t[:,n:],q,R,q,H,X0,W) for q in goals)/len(goals)
    truth=np.c_[A,B]; ht=task(truth); he=task(theta)
    hp=np.kron((stats.gram()-stats.beta*np.eye(stats.p))/stats.count,np.eye(n))
    et,ut=np.linalg.eigh(ht); ee,ue=np.linalg.eigh(he); ep,up=np.linalg.eigh(hp)
    def angles(u,v,k):
        singular=np.linalg.svd(u[:,-k:].T@v[:,-k:],compute_uv=False)
        return np.degrees(np.arccos(np.clip(singular,-1,1))).tolist()
    def f(t):
        return sum(evaluate(A,B,lqr(t[:,:n],t[:,n:],q,R,q,H)[0],q,R,q,X0,W)[0] for q in goals)/len(goals)
    fstar=f(truth); fa=f(theta); gradient=np.zeros(d)
    eps=1e-5
    for j in range(d):
        e=np.zeros(d); e[j]=eps; e=e.reshape(theta.shape,order='F')
        gradient[j]=(f(theta+e)-f(theta-e))/(2*eps)
    directions={'estimated_top':ue[:,-1],'estimated_bottom':ue[:,0],'prediction_top':up[:,-1]}
    v=gen.normal(size=d); directions['random']=v/np.linalg.norm(v)
    rows=[]
    for name,v in directions.items():
        delta=v.reshape(theta.shape,order='F')
        for radius in (1e-4,1e-3,1e-2,.1):
            rows.append(dict(direction=name,radius=radius,anchor_delta=f(theta+radius*delta)-fa,
                plugin_quadratic=.5*radius**2*float(v@he@v),anchor_linear=radius*float(gradient@v),
                optimum_regret=f(truth+radius*delta)-fstar,
                oracle_quadratic=.5*radius**2*float(v@ht@v)))
    return dict(estimated_eigenvalues=ee.tolist(),oracle_eigenvalues=et.tolist(),prediction_eigenvalues=ep.tolist(),
                relative_operator_error=float(np.linalg.norm(he-ht,2)/np.linalg.norm(ht,2)),
                angle_rank1=angles(ue,ut,1),angle_rank4=angles(ue,ut,4),
                prediction_angle_rank4=angles(up,ut,4),
                estimated_tail_rank1=float(ee[:-1].sum()/ee.sum()),
                estimated_tail_rank4=float(ee[:-4].sum()/ee.sum()),
                oracle_tail_rank4=float(et[:-4].sum()/et.sum()),
                gradient_norm=float(np.linalg.norm(gradient)),anchor_regret=fa-fstar,
                perturbations=rows)
