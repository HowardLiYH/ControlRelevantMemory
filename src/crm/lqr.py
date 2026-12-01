"""Finite-horizon signed-gain LQR and independent true-plant evaluators."""
import numpy as np


def lqr(A, B, Q, R, Qf, horizon):
    n, m = B.shape
    assert A.shape == (n,n) and Q.shape == Qf.shape == (n,n)
    assert R.shape == (m,m) and horizon > 0
    if not all(np.isfinite(a).all() for a in (A,B,Q,R,Qf)):
        raise ValueError('nonfinite input')
    if np.linalg.eigvalsh(R).min() <= 0:
        raise ValueError('R must be positive definite')
    P = np.empty((horizon+1,n,n)); P[-1] = Qf
    K = np.empty((horizon,m,n)); M = np.empty((horizon,m,m))
    for t in range(horizon-1,-1,-1):
        M[t] = R+B.T@P[t+1]@B
        K[t] = -np.linalg.solve(M[t], B.T@P[t+1]@A)
        F = A+B@K[t]
        P[t] = Q+K[t].T@R@K[t]+F.T@P[t+1]@F
        P[t] = (P[t]+P[t].T)/2
    return K,P,M


def evaluate(A,B,K,Q,R,Qf,X0,W):
    X = X0.copy(); cost = 0.; moments = []
    for gain in K:
        moments.append(X.copy())
        cost += np.trace((Q+gain.T@R@gain)@X)
        F = A+B@gain
        X = F@X@F.T+W
    cost += np.trace(Qf@X)
    if not np.isfinite(cost):
        raise FloatingPointError('nonfinite finite-horizon cost')
    return float(cost),np.array(moments)


def value_cost(A,B,K,Q,R,Qf,X0,W):
    """Backward recursion, independent of the forward state-moment evaluation."""
    V = Qf.copy(); c = 0.
    for gain in K[::-1]:
        c += np.trace(V@W)
        F = A+B@gain
        V = Q+gain.T@R@gain+F.T@V@F
    return float(np.trace(V@X0)+c)


def performance_difference(A,B,K,Q,R,Qf,X0,W):
    star,_,M = lqr(A,B,Q,R,Qf,len(K))
    _,X = evaluate(A,B,K,Q,R,Qf,X0,W)
    return float(sum(np.trace((k-s).T@mt@(k-s)@xt)
                     for k,s,mt,xt in zip(K,star,M,X)))


def directional(A,B,Q,R,Qf,H,dA,dB):
    K,P,M = lqr(A,B,Q,R,Qf,H)
    dP = np.zeros_like(P); dK = np.zeros_like(K)
    for t in range(H-1,-1,-1):
        p,dp,k = P[t+1],dP[t+1],K[t]
        dM = dB.T@p@B+B.T@dp@B+B.T@p@dB
        dN = dB.T@p@A+B.T@dp@A+B.T@p@dA
        dK[t] = -np.linalg.solve(M[t],dN+dM@k)
        F = A+B@k; dF_partial = dA+dB@k
        dP[t] = dF_partial.T@p@F+F.T@dp@F+F.T@p@dF_partial
    return dK,dP


def geometry(A,B,Q,R,Qf,H,X0,W):
    n,m = B.shape; d = n*(n+m)
    K,_,M = lqr(A,B,Q,R,Qf,H)
    _,X = evaluate(A,B,K,Q,R,Qf,X0,W)
    D = np.empty((H,m*n,d))
    for j in range(d):
        e = np.zeros(d); e[j] = 1.
        delta = e.reshape((n,n+m),order='F')
        dk,_ = directional(A,B,Q,R,Qf,H,delta[:,:n],delta[:,n:])
        D[:,:,j] = np.array([k.reshape(-1,order='F') for k in dk])
    out = sum(2*dt.T@np.kron(x,mt)@dt for dt,x,mt in zip(D,X,M))
    return (out+out.T)/2
