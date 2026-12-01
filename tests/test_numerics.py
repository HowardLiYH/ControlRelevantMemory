import pickle
import numpy as np
import pytest
from crm.lqr import lqr,evaluate,value_cost,performance_difference,directional,geometry
from crm.identification import PackedStats,RecursiveRidge,Estimator,inventory


def test_scalar_and_diagonal():
    for q in (0.,1.,100.):
        one=np.ones((1,1)); Q=np.zeros((1,1)); qf=q*one
        k,_,_=lqr(one,one,Q,one,qf,1)
        assert k.item()==pytest.approx(-q/(1+q))
        kh,_,_=lqr(1.1*one,one,Q,one,qf,1)
        delta=evaluate(one,one,kh,Q,one,qf,one,Q)[0]-evaluate(one,one,k,Q,one,qf,one,Q)[0]
        assert delta==pytest.approx(q*q*.01/(1+q),abs=1e-12)
    I=np.eye(2); Q=np.zeros((2,2)); Qf=np.diag([100.,1.])
    star=lqr(I,I,Q,I,Qf,1)[0]; costs=[]
    for coordinate in range(2):
        ah=I.copy(); ah[coordinate,coordinate]+=.1
        kh=lqr(ah,I,Q,I,Qf,1)[0]
        costs.append(evaluate(I,I,kh,Q,I,Qf,I,Q)[0]-evaluate(I,I,star,Q,I,Qf,I,Q)[0])
        assert np.linalg.norm(ah-I,'fro')**2==pytest.approx(.01)
    np.testing.assert_allclose(costs,[.9900990099009901,.005],rtol=1e-9)
    assert costs[0]/costs[1]==pytest.approx(198.01980198)


@pytest.mark.parametrize('deficient',[False,True])
def test_rls_batch_packed_every_sample(deficient):
    gen=np.random.default_rng(41); Z=gen.normal(size=(50,4)); Y=gen.normal(size=(50,2))
    if deficient: Z[:,3]=Z[:,0]
    stats=PackedStats(2,4,.01); rls=RecursiveRidge(2,4,.01)
    for t,(z,y) in enumerate(zip(Z,Y)):
        stats.update(z[None],y[None]); rls.update(z,y)
        expected=np.linalg.solve(.01*np.eye(4)+Z[:t+1].T@Z[:t+1],Z[:t+1].T@Y[:t+1]).T
        np.testing.assert_allclose(stats.model(),expected,rtol=1e-9,atol=1e-10)
        np.testing.assert_allclose(rls.theta,expected,rtol=1e-9,atol=1e-10)
        np.testing.assert_allclose(pickle.loads(pickle.dumps(stats)).model(),expected,rtol=1e-9,atol=1e-10)
    assert np.linalg.matrix_rank(Z)==(3 if deficient else 4)


def fixture():
    return np.array([[.8,.1],[-.1,.6]]),np.array([[.2],[1.]]),np.diag([2.,1.]),np.array([[.7]])


def test_stacked_quadratic_and_cost_identity():
    A,B,Q,R=fixture(); H=4; n,m=B.shape; Qf=2*Q
    K,_,_=lqr(A,B,Q,R,Qf,H)
    # Independent deterministic open-loop quadratic solve for each basis x0.
    T=np.zeros(((H+1)*n,H*m)); S=np.vstack([np.linalg.matrix_power(A,t) for t in range(H+1)])
    for t in range(1,H+1):
        for j in range(t): T[t*n:(t+1)*n,j*m:(j+1)*m]=np.linalg.matrix_power(A,t-1-j)@B
    QB=np.zeros(((H+1)*n,(H+1)*n))
    for t in range(H+1): QB[t*n:(t+1)*n,t*n:(t+1)*n]=Q if t<H else Qf
    U=-np.linalg.solve(T.T@QB@T+np.kron(np.eye(H),R),T.T@QB@S)
    X=np.eye(n)
    for t in range(H):
        np.testing.assert_allclose(K[t]@X,U[t*m:(t+1)*m],rtol=1e-9,atol=1e-10)
        X=(A+B@K[t])@X
    X0=np.array([[1.,.2],[.2,.5]]); W=.01*np.eye(n)
    for gains in (K,K+.1):
        jf=evaluate(A,B,gains,Q,R,Qf,X0,W)[0]
        assert jf==pytest.approx(value_cost(A,B,gains,Q,R,Qf,X0,W),rel=1e-12)
        js=evaluate(A,B,K,Q,R,Qf,X0,W)[0]
        assert jf-js==pytest.approx(performance_difference(A,B,gains,Q,R,Qf,X0,W),rel=1e-9,abs=1e-10)


def test_directional_psd_and_anchor_gradient():
    A,B,Q,R=fixture(); H=5; gen=np.random.default_rng(19)
    dA=gen.normal(size=A.shape); dB=gen.normal(size=B.shape)
    dk,dp=directional(A,B,Q,R,Q,H,dA,dB)
    errors=[]; perrors=[]
    for eps in (1e-3,1e-4,1e-5):
        kp,pp,_=lqr(A+eps*dA,B+eps*dB,Q,R,Q,H)
        km,pm,_=lqr(A-eps*dA,B-eps*dB,Q,R,Q,H)
        errors.append(np.linalg.norm((kp-km)/(2*eps)-dk)/np.linalg.norm(dk))
        perrors.append(np.linalg.norm((pp-pm)/(2*eps)-dp)/np.linalg.norm(dp))
    np.testing.assert_allclose((pp-pm)/(2*eps),dp,rtol=1e-5,atol=1e-7)
    assert perrors[-1]<perrors[0]
    assert errors[-1]<1e-5 and errors[-1]<errors[0]
    h=geometry(A,B,Q,R,Q,H,np.eye(2),.01*np.eye(2))
    np.testing.assert_allclose(h,h.T,atol=1e-12)
    assert np.linalg.eigvalsh(h).min()>-1e-10
    e=np.c_[dA,dB].reshape(-1,order='F'); e/=np.linalg.norm(e)
    delta=e.reshape((2,3),order='F'); eps=1e-4
    star=lqr(A,B,Q,R,Q,H)[0]; js=evaluate(A,B,star,Q,R,Q,np.eye(2),.01*np.eye(2))[0]
    kh=lqr(A+eps*delta[:,:2],B+eps*delta[:,2:],Q,R,Q,H)[0]
    regret=evaluate(A,B,kh,Q,R,Q,np.eye(2),.01*np.eye(2))[0]-js
    assert regret/(.5*eps**2*(e@h@e))==pytest.approx(1,rel=1e-3)
    def f(offset):
        k=lqr(A+offset*dA,B,Q,R,Q,H)[0]
        return evaluate(A,B,k,Q,R,Q,np.eye(2),.01*np.eye(2))[0]
    assert abs((f(1e-5)-f(-1e-5))/(2e-5))<1e-7
    assert abs((f(.1+1e-5)-f(.1-1e-5))/(2e-5))>1e-3


@pytest.mark.parametrize('method',['Reset','Pooled','CtxStats','RLSBank','ModelBank','GainBank'])
def test_causal_checkpoint_and_inventory(method):
    e=Estimator(method,2,1,4,.01,[np.eye(2),np.diag([4.,1.])]); e.start(0,-1)
    gen=np.random.default_rng(32); Z=gen.normal(size=(10,3)); Y=gen.normal(size=(10,2))
    before=e.snapshot(); pred=e.predict(Z)
    # Prediction and evaluator-like control queries are read-only; targets not inputs.
    e.gains(np.eye(2),0); assert e.snapshot()==before
    Yfuture=Y+100
    np.testing.assert_array_equal(e.predict(Z),pred)
    e.update(Z,Y); e.end(); e.start(1,0); e.update(Z,Yfuture); e.end(); e.start(0,-1)
    other=pickle.loads(e.snapshot())
    np.testing.assert_array_equal(e.predict(Z),other.predict(Z))
    e.update(Z,Y); other.update(Z,Y)
    assert e.snapshot()==other.snapshot()
    counts=inventory(e)
    assert counts['serialized_bytes']==len(e.snapshot())
    assert counts['numeric_bytes']>0 and counts['python_heap_bytes']>=counts['numeric_bytes']
    assert not any(k in vars(e) for k in ('tape','generator','evaluator','schedule','history'))
    if method=='GainBank': assert e.gains(np.eye(2),2) is None


def test_monte_carlo_sanity():
    A,B,Q,R=fixture(); H=4; K=lqr(A,B,Q,R,Q,H)[0]
    gen=np.random.default_rng(91); X=gen.normal(size=(20000,2)); costs=np.zeros(len(X))
    for k in K:
        U=X@k.T; costs+=np.einsum('ij,jk,ik->i',X,Q,X)+np.einsum('ij,jk,ik->i',U,R,U)
        X=X@(A+B@k).T+gen.normal(scale=.1,size=X.shape)
    costs+=np.einsum('ij,jk,ik->i',X,Q,X)
    truth=evaluate(A,B,K,Q,R,Q,np.eye(2),.01*np.eye(2))[0]
    assert abs(costs.mean()-truth)<5*costs.std(ddof=1)/np.sqrt(len(X))


def test_recall_is_exact_and_buffer_bounded():
    gen=np.random.default_rng(47); Z=gen.normal(size=(200,3)); Y=gen.normal(size=(200,2))
    for method in ('RLSBank','ModelBank','GainBank'):
        e=Estimator(method,2,1,4,.01,[np.eye(2),2*np.eye(2)]); e.start(0,-1); e.update(Z,Y)
        acquired=e.gains(np.eye(2),0); e.end()
        for r in (1,2): e.start(r,r-1); e.update(Z,Y); e.end()
        e.start(0,-1)
        np.testing.assert_array_equal(e.gains(np.eye(2),0),acquired)
        before=inventory(e)['numeric_bytes']; e.update(Z,Y)
        assert inventory(e)['numeric_bytes']==before
