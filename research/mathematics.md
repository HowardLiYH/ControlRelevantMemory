# A1 mathematical foundations and limitations

Evidence label: DERIVED/VERIFIED classical mathematics, not claimed original. Numerical checks are in `tests/test_numerics.py`; relevant prior work is in `prior_art.md`.

## 1. Ridge, exact memory and recursive updates

For one regime, x in R^n, u in R^m, z=[x;u] in R^p, p=n+m, y in R^n and Theta in R^(n x p). Matrices A,B and costs are fixed parameters of that regime; observed states/actions/noise are random. The objective is

L(Theta)=1/2 sum_i ||y_i-Theta z_i||² + beta/2 ||Theta||_F², beta>0.

Differentiation gives

∇L = sum_i (Theta z_i-y_i)z_i' + beta Theta
    = Theta(beta I + sum_i z_i z_i') - sum_i y_i z_i'.

Define G=beta I+sum zz', S=sum yz'. Setting ∇L=0 gives Theta_hat G=S. Because G is positive definite, the unique estimator is the solution of G Theta_hat'=S'. We solve this system; no explicit inverse is formed. G and S summarize all past data relevant to this fixed quadratic objective, even if the unregularized design is rank deficient. Ridge invertibility is not proof of excitation; inspect eigenvalues of G-beta I separately.

For one new observation, G+=G+zz'. Sherman–Morrison gives

P+=(G+zz')^-1 = P - Pzz'P/(1+z'Pz), P=G^-1.

Write k=Pz/(1+z'Pz). Since S+=S+yz',

Theta+ = (S+yz')(P-kz'P)
       = Theta - Theta z k' + y k'
       = Theta + (y-Theta z)k'.

The equality uses z'P/(1+z'Pz)=k' for symmetric P. The estimator therefore matches batch ridge after every sample, not only asymptotically. Packed G uses p(p+1)/2 numbers; S uses np. The bank updates only the observed regime. Its previous estimates cannot change while other regimes are visited. Exact recall preserves acquired quality; it does not remove acquisition error or guarantee improvement under every new noisy sample.

Predictable trajectory regressors include past noise. Fresh w_t is independent of the current causal history, but conditioning on a complete trajectory can expose future consequences of w_t. No fixed-design Gaussian confidence theorem is asserted for these tapes.

A model snapshot alone preserves acquired zero-shot behavior for any supplied goal. It does not preserve the old information matrix for exact future cumulative ridge. Our ModelBank uses the explicitly declared proximal prior on return; RLSBank is the exact cumulative reference.

## 2. Bellman completion of the square

Let V_{t+1}(x)=x'P_{t+1}x+c_{t+1}. With zero-mean independent w of covariance W,

E[(Ax+Bu+w)'P(Ax+Bu+w)]
 = (Ax+Bu)'P(Ax+Bu) + tr(PW).

The cross terms vanish because E[w|x,u]=0. The identity E[w'Pw]=tr(P E[ww']) uses linearity and the cyclic trace rule; here E[ww']=Cov(w) because E[w]=0. Initial X0 is E[x0x0'], not necessarily Cov(x0) unless its mean is zero.

The Bellman expression is

x'(Q+A'PA)x + 2u'B'PAx + u'(R+B'PB)u + c_{t+1}+tr(PW).

Set M=R+B'PB>0, N=B'PA, K=-solve(M,N). Completing the square gives

(u-Kx)'M(u-Kx) + x'[Q+A'PA-N'M^-1 N]x + c_{t+1}+tr(PW).

Thus u*=Kx (the sign is inside K), P_t=Q+K'RK+(A+BK)'P_{t+1}(A+BK), and c_t=c_{t+1}+tr(P_{t+1}W), with P_H=Qf,c_H=0. The optimum is J*=tr(P0 X0)+c0.

For arbitrary fixed gains, X_{t+1}=(A+BK_t)X_t(A+BK_t)'+W. Therefore J is the sum of tr((Q+K_t'RK_t)X_t), plus tr(Qf X_H). The independent backward value recursion and stacked deterministic quadratic solve check cost, gain sign and time order. A Monte Carlo fixture is only a sanity check. Finite horizon does not imply infinite-horizon stability.

## 3. Performance difference, not a surrogate assertion

The true optimal Bellman residual at any x,u is

ell(x,u)+E[V*_{t+1}(x_next)|x,u]-V*_t(x)=(u-K*_t x)'M*_t(u-K*_t x).

Substitute u=K_t x, take expectation under that evaluated controller, and sum t=0,...,H-1. The V* terms telescope, including the identical terminal cost, yielding

J(K)-J(K*) = sum_t tr((K_t-K*_t)'M*_t(K_t-K*_t) X_t^K).

It is X^K, not X^{K*}, in this exact identity. Each term is nonnegative. Evaluation on a fitted plant would answer a different question.

## 4. Riccati differentiation and local geometry

Let theta=vec(Theta) column-major, dimension d=np. K_t is m x n and D_t=∂vec(K_t)/∂theta is mn x d. The coordinate convention matters: vec(U)'(X tensor M)vec(U)=tr(U'MUX).

Differentiate M K=-N:

(dot M)K + M(dot K) = -dot N,

dot K = -solve(M,dot N + dot M K),

dot M=dot B'PB+B'dot P B+B'P dot B,

dot N=dot B'PA+B'dot P A+B'P dot A.

Differentiate P_t=Q+K'RK+F'P_{t+1}F with F=A+BK. Terms involving dot K have coefficient RK+B'P F=0 by optimality. The remainder is

dot P_t=(dot A+dot B K)'P F + F'dot P_{t+1}F + F'P(dot A+dot B K),

dot P_H=0.

At the true optimum K(theta*+h)-K*=D h+O(||h||²). In the exact performance difference identity, replacing X^K by X^{K*} incurs cubic order locally, because the gain difference already appears twice. Consequently

H_task=2 sum_t D_t'(X_t^{K*} tensor M*_t)D_t >=0,

J(K(theta*+h))-J(K*)=1/2 h'H_task h+O(||h||³).

Finite H, R>0 and bounded local derivatives justify this smooth local expansion. PSD does not imply low rank, nor that the retained eigenvectors are cheap to store. A dense rank-k basis and projected anchor require k(d+1) float64 numbers before any shared estimator or metadata.

At an acquired estimate theta_bar, f(theta)=J_true(K(theta)) need not be stationary. Taylor expansion is instead

f(theta_bar+h)-f(theta_bar)=g'h+1/2 h'H_anchor h+O(||h||³).

The plug-in PSD geometry is the curvature of a different objective: control cost on the estimated plant at its own optimum. It is not automatically H_anchor. Ignoring g can even predict positive degradation when the actual perturbation improves true cost. We measure this discrepancy, without training a memory scheme.

## 5. Hand-computable distinction between prediction and control

In one step with a=b=1,Q=0,R=1,Qf=q,X0=1, completing the square gives K*=-q/(1+q). Fitting a_hat=1+delta gives K_hat=-q(1+delta)/(1+q). Thus

J(K_hat)-J(K*)=(1+q)(K_hat-K*)²=q² delta²/(1+q).

For independent coordinates q1=100,q2=1, delta=.1 along either coordinate, both squared-vector prediction errors equal .01. The excess costs are 10000*.01/101=.9900990099 and .01/2=.005; ratio=198.01980198. This establishes task anisotropy, not the usefulness of a retention algorithm.

## 6. Exact storage arithmetic and conditional spectral bound

At n=4,m=2, p=6, a dynamics snapshot needs 24*8=192 bytes. Packed statistics require (21+24)*8=360. One H=30 finite-horizon gain sequence needs 30*2*4*8=1920; two goals need 3840. A rank-one dense sketch for d=24 needs (24+1)*8=200; d=48 affine context needs 392. Rank four costs 800 or 1568 respectively. These are numeric object costs, not total learner bytes. A current estimator, public goals, IDs, counters, Python objects and serialization metadata are measured separately. There is no positive integer k for which k(d+1)<24 when d>=24. This argument concerns the specified dense per-regime sketch; it does not rule out every compressed representation.

If ||H-Hhat||op<=epsilon and Hhat is PSD, expand h in its orthonormal eigenbasis. The top k terms equal ||Ch||². The remaining terms are <=lambda_{k+1}||h||²; the difference h'(H-Hhat)h is <=epsilon||h||². Hence

h'Hh <= ||Ch||² + (lambda_{k+1}+epsilon)||h||².

This standard spectral inequality is not a novel finite-data guarantee. A valid retention theorem still requires bounds on geometry estimation, true anchor gradient/curvature, higher-order remainder, cumulative drift, byte feasibility and the goal family. None is claimed proved by our local diagnostics.
