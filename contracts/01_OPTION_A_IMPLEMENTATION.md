# Option A — Control-Relevant Memory for Continual System Identification

**Implementation specification and research contract**  
Suggested repository: `ControlRelevantMemory` · Version 1.0 · 1 December 2026  
Status: proposed, no new experiments performed by this document  
Companion: [Research Lifecycle](00_RESEARCH_LIFECYCLE.md) · [Codex launch prompt](PROMPT_A.md)

## 0. Executive decision and authorized scope

This is the preferred successor to GAUSE **if a real memory or retention bottleneck survives the classical baseline checks**. The research is not an extension of the old affinity allocator. Use simple models first. The central novelty hypothesis is about which historical dynamics information should be retained for a downstream control task, not about creating specialists or adding a neural architecture.

**Research question:** Can data-estimated control-sensitive retention reduce zero-shot control regret on recurring physical regimes relative to prediction-sensitive retention, under the same learner-memory and observation budgets?

**Candidate contribution:** a mathematically justified, data-estimated control-relevant retention representation, a finite-data/finite-memory analysis connecting retained information to realized control cost, and a controlled comparison to exact sufficient statistics, compact model/controller banks, replay and matched prediction geometry. Neither the local task Hessian nor eigenvalue truncation is itself new.

**Start now only with A0–A2:** targeted literature, proof/derivation work, classical implementations and bounded development-only feasibility tests (including a small external simulator engineering/development check). The sketch method in A3, reporting conditions, and manuscript-level empirical claims are conditional future work. Do not train a new candidate or run reporting data before a separate go/no-go review. Initial cap: 1,800 CPU-seconds including verification/analysis, one numerical thread; see §12. If the central question is redundant or the classical bank suffices, stop and explain. A no-go is a successful scientific milestone.

This specification expands sections 4–17 and 24–27 of the supplied *Control-Relevant Memory and Control-Oriented World Models* roadmap (PDF pp. 6–19, 26–29). The original roadmap proposes choosing one principal paper; parallel launch here means bounded feasibility work, not four full research programs.

## 1. Claims, assumptions and falsifiers

| Component | Initial contract |
|---|---|
| Plant | Fully observed discrete-time linear dynamics within stationary, labeled regimes |
| Regime interface | Current regime identifier visible; no future schedule; true matrices never provided to learner |
| Observation | Current state, exogenous applied action, then successor; fixed common identification tapes |
| Control | Unconstrained finite-horizon LQR; known costs, declared initial-state/noise moments |
| Recurrence | Previously encountered transition law returns; new cost objectives separately labeled |
| Memory | Exact bytes of all persistent learner state; historical models/statistics/gains/sketches count |
| Primary outcome | True-plant normalized excess finite-horizon cost at return before new regime data |
| Competing explanation | Classical exact statistics, model retrieval or a stored controller already solve recurrence |
| Excluded | Unknown-regime detection, task discovery, deep MoE, learned exploration, differentiable MPC, full nonlinear guarantees, hardware safety claims |

Hypotheses to test separately:

- H-A1 (problem existence): under a justified resource constraint, there is a nontrivial loss of useful return-time control information in competitive classical memory methods.
- H-A2 (mechanism): the data-estimated task metric has a useful geometry that differs from ordinary prediction sensitivity and predicts realized local control degradation.
- H-A3 (conditional empirical claim): a matched-budget control-sensitive retention method yields a practically meaningful control advantage, rather than merely a lower surrogate penalty.

**Falsifiers:** no plausible memory limit beyond a model/statistics bank; controller-bank recall solves the fixed-goal version; shared representation cannot represent the regimes; the estimated task metric has no useful spectral separation or is too noisy; equivalent prior art already resolves the exact question; simple prediction retention is equally good under an appropriately powered comparison. Do not manufacture a memory budget or recurrence schedule just to force H-A1 to hold.

## 2. Closest-literature work package (A0)

Read the relevant definitions, theorems, assumptions and algorithms; do not stop at abstracts. Fill the lifecycle's literature matrix. Start with these primary references (entry pages/abstracts screened, not a complete proof or novelty audit):

| Reference | Specific issue to investigate |
|---|---|
| [Mania, Tu & Recht, Certainty Equivalence is Efficient for Linear Quadratic Control, 2019](https://arxiv.org/abs/1902.07826) | Quadratic control-cost perturbation and Riccati sensitivity. Distinguish finite and infinite horizon assumptions. |
| [Wagenmaker, Simchowitz & Jamieson, Task-Optimal Exploration in Linear Dynamical Systems, ICML 2021](https://proceedings.mlr.press/v139/wagenmaker21a.html) | Model-task Hessian, task-specific information acquisition, sample complexity. Determine what would actually differ for historical retention. |
| [Farahmand, Barreto & Nikovski, Value-Aware Loss Function, AISTATS 2017](https://proceedings.mlr.press/v54/farahmand17a.html) | Decision-aware model estimation; do not claim control relevance itself is new. |
| [Voelcker et al., Value Gradient weighted Model-Based RL, 2022](https://arxiv.org/abs/2204.01464) | Value-gradient geometry, function-approximation trade-offs. |
| [Liu et al., Continual Reinforcement Learning by Planning with Online World Models, ICML 2025](https://proceedings.mlr.press/v267/liu25p.html) | Online model/planning framework and nonforgetting under its assumptions; check whether transition laws, tasks and state retention differ. |
| [Orthogonal Gradient Descent, AISTATS 2020](https://proceedings.mlr.press/v108/farajtabar20a.html), [Gradient Projection Memory, ICLR 2021](https://openreview.net/forum?id=3AOj0RCNC2), EWC (Kirkpatrick et al., 2017) | Subspace/importance memory and parameter consolidation; search for low-rank, task-aware, Bayesian and compressed variants. |
| [Lee, Rantzer & Matni, Adaptive LQ control with model misspecification, L4DC 2024](https://proceedings.mlr.press/v242/lee24a.html) | Shared basis, estimation versus misspecification; relevant to avoiding a dense per-regime sketch. |

Search additionally for multiple-model adaptive control, switching system identification, task-oriented experiment design, compressed/streaming least squares, goal-oriented information compression, memory-bounded online system identification and control-aware continual learning. Search exact combinations of known regimes, recurrence, different goals, sufficient statistics and control regret. Review recent work and relevant references in the papers above. Record reading depth and equivalent formulations. If the candidate is already known, recommend a narrowed theorem question or no-go; do not relabel it.

**Required A0 output:** 1–2 page question brief, claim-to-prior-art matrix, source links, explicit unknowns, and list of the three closest methods with a reason for each proposed comparator.

## 3. Mathematical contract and known foundations (A1)

### 3.1 Identification and sufficient statistics

For regime $r$, state $x_t\in\mathbb R^n$, action $u_t\in\mathbb R^m$,

$$x_{t+1}=A_rx_t+B_ru_t+w_t,\quad z_t=[x_t;u_t]\in\mathbb R^p,\quad p=n+m,\quad \Theta_r=[A_r\;B_r].$$

Set $y_t=x_{t+1}$. Independent zero-mean disturbances have declared covariance $W_r\succeq0$; for finite-sample theory specify whether regressor design is exogenous independent or predictable with martingale noise. Do not condition on an entire closed-loop trajectory and use a fixed-design Gaussian regression formula without justification.

Ridge objective $\frac12\sum\|y_t-\Theta z_t\|^2+\frac\beta2\|\Theta\|_F^2$, $\beta>0$, yields

$$G_r=\beta I_p+\sum z_tz_t^\top,\quad S_r=\sum y_tz_t^\top,\quad \widehat\Theta_rG_r=S_r.$$

Store only $G_r,S_r$ for the exact bank. Update on new transitions of the same regime; no discounting for an exactly stationary regime. Solve with a Cholesky or stable linear solve. Check the unregularized information spectrum and excitation, not just invertibility from ridge.

For RLS with $P=G^{-1}$,

$$k=\frac{Pz}{1+z^\top Pz},\quad P^+=P-kz^\top P,\quad \widehat\Theta^+=\widehat\Theta+(y-\widehat\Theta z)k^\top.$$

Derive from Sherman–Morrison and verify against batch ridge after every sample. A forgetting factor or sliding window is a separate specified reference chosen on development, not an uncounted store.

### 3.2 Finite-horizon LQR and realized cost

Use the signed gain convention $u_t=K_tx_t$ throughout (the minus sign is part of $K_t$). Known $Q,Q_f\succeq0$, $R\succ0$, horizon $H$ and initial second moment $X_0=E[x_0x_0^\top]$ define

$$J_r(K)=E[\sum_{t=0}^{H-1}(x_t^\top Qx_t+u_t^\top Ru_t)+x_H^\top Q_fx_H].$$

Backward Bellman recursion starts at $P_H=Q_f,c_H=0$. With $M_t=R+B^\top P_{t+1}B$,

$$K_t=-M_t^{-1}B^\top P_{t+1}A,$$
$$P_t=Q+K_t^\top RK_t+(A+BK_t)^\top P_{t+1}(A+BK_t),$$
$$c_t=c_{t+1}+\operatorname{tr}(P_{t+1}W).$$

Complete the square to derive these formulas. On the true system, $J_r(K^*)=\operatorname{tr}(P_0X_0)+c_0$. The learner synthesizes gains using only its estimated matrices. The evaluator uses the true matrices and the same initial/noise laws, with moment recursion

$$X_{t+1}^K=(A+BK_t)X_t^K(A+BK_t)^\top+W.$$

Sum $\operatorname{tr}((Q+K_t^\top RK_t)X_t^K)$ plus terminal cost; no Monte Carlo required for the linear expected-cost primary metric. Verify via independent value recursion and a small Monte Carlo sanity check. A finite horizon permits evaluating even an expansive finite-cost controller; do not claim infinite-horizon stability. Infinite-horizon LQR, if later used, requires its own stabilizability/detectability and cost convention.

### 3.3 Performance-difference identity and task geometry

Completing the square in the true Bellman equation gives for any finite-cost gain sequence

$$J_r(K)-J_r(K^*)=\sum_{t=0}^{H-1}\operatorname{tr}[(K_t-K_t^*)^\top M_t^*(K_t-K_t^*)X_t^K].$$

Derive by telescoping values; the state distribution is that induced by the evaluated controller, not automatically the optimal one. Let $\theta=\operatorname{vec}(\Theta)$ in column-major order, and $D_t=\partial\operatorname{vec}(K_t)/\partial\theta$ at the true-model optimum. Smoothness yields the local Hessian of control cost

$$\mathcal H=2\sum_t D_t^\top(X_t^{K^*}\otimes M_t^*)D_t,$$
$$J_r(K(\theta^*+h))-J_r(K^*)=\tfrac12h^\top\mathcal H h+O(\|h\|^3).$$

This is PSD at the optimum, not necessarily low rank. The cubic remainder requires sufficient bounded local derivatives. For a finite horizon use Riccati sensitivity, not unsupported infinite-horizon bounds.

Differentiate $M K=-N$ with $N=B^\top P A$:

$$\dot M=\dot B^\top PB+B^\top\dot P B+B^\top P\dot B,\quad \dot N=\dot B^\top PA+B^\top\dot P A+B^\top P\dot A,$$
$$\dot K=-M^{-1}(\dot N+\dot M K).$$

With $F=A+BK$, optimality cancels the $\dot K$ terms in $\dot P_t$:

$$\dot P_t=(\dot A+\dot B K)^\top P_{t+1}F+F^\top\dot P_{t+1}F+F^\top P_{t+1}(\dot A+\dot B K),\quad \dot P_H=0.$$

Verify derivatives directionally using centered finite differences on a decreasing step-size grid and scale-aware tolerances. Derivatives must be with respect to the chosen shared parameterization via chain rule if the eventual model is context-conditioned.

### 3.4 Hand-computable fixtures (mandatory)

- Scalar one-step: $a=b=1$, $Q=0$, $Q_f=q\ge0$, $R=1$, $E[x_0^2]=1$. Then $K^*=-q/(1+q)$; replacing $a$ by $1+\delta$ with exact $b$ yields excess cost $q^2\delta^2/(1+q)$.
- Two-dimensional diagonal fixture with $q_1=100,q_2=1$, $\delta=.1$: equal expected squared-vector prediction error $.01$, excess costs $0.990099$ and $0.005$, ratio about 198.02. This is analytic, not evidence that the memory method works.
- Exact ridge/RLS agreement and packed-statistics reload for a nonsingular known design; separately check rank-deficient designs and legitimate ridge behavior.
- Check direct Bellman solution against an independently constructed stacked finite-horizon quadratic problem (small dimensions). Verify gain sign and time order.
- Verify regret identity and symmetric PSD task matrix at a true optimum, then show the gradient need not vanish at a suboptimal acquired model.

## 4. A2 development pilot: prove the problem exists before implementing a candidate

### 4.1 Initial reproducible development defaults

These defaults are proposed development choices, not final reporting assumptions. Resolve any feasibility ambiguity before use and log changes. Small sizes deliberately make strong bank baselines inexpensive.

| Setting | Default |
|---|---|
| Dimensions | $n=4,m=2,p=6,d_0=24$; float64 |
| Horizon | $H=30$; $X_0=I_n$; $W=.01 I_n$ (variance .01) |
| Regime order | A,B,C,A,B,C (stationary within each), current ID supplied only upon arrival |
| Data | 200 transitions/visit = 20 independent reset segments of length 10; reset $x_0\sim N(0,I_n)$; actions iid Uniform[-1,1] in each coordinate, independent of estimator; noise as above |
| Incoming batch | 10 transitions; record pre-update predictions; same order for all methods |
| Goals | G0 $Q=Q_f=I,R=I$; G1 $Q=Q_f=\operatorname{diag}(4,1,1,1),R=I$; held-out goal e.g. $\operatorname{diag}(1,1,4,1)$ supplied at evaluation/return, not used for training metric selection |
| Ridge | $.01$ as engineering default, small development grid {.001,.01,.1} only if needed; count tuning |
| Suites | Four independent development suites, 2 related and 2 weakly related, root seeds 110101–110104; simulator and noise streams from separate SeedSequence spawn keys |
| Confirmation | Reserve namespace 111xxx and external 112xxx; do not generate until protocol approved; sample size via precision/power, not automatically 12 |

Suggested generator for development: draw base $G$ with iid normal entries, set $A=0.75G/\max(\|G\|_2,10^{-12})$, draw $B$ with iid $N(0,1/n)$ entries. For related regimes use public descriptors $s=-1,0,1$ and $A_s=A+sE_A$, $B_s=B+sE_B$ with independently drawn perturbations scaled to operator norm .08 for $E_A$ and Frobenius norm .2 for $E_B$. Thus $\|A_s\|_2\le.83$; descriptors are public, true coefficient matrices are not. For weakly related regimes draw independent stable $A_r,B_r$; use same public descriptors as labels but no implied smoothness. Keep all accepted generator draws, log metadata and any predeclared controllability/excitation check failures; do not choose draws according to regret. Do not secretly use true $A,B$ to design the behavior actions. A stable open-loop behavior and resets are intentional, not a full online exploration problem.

Provide an ID-only classical baseline track and a public-descriptor track (all arms in that track get the same descriptor). The initial recurrence question may be answered without shared parameters. If the related descriptor-conditioned model is exactly specified, compare its **pooled exact statistics** too, not only independent banks. If weakly related regimes cannot be represented by the affine shared model, record model bias explicitly, do not call it purely forgetting. No unknown-regime or future-goal inference is tested.

### 4.2 Required early baselines

| ID | Baseline | What is retained / what it tests |
|---|---|---|
| A-Reset | Ridge for current visit only; retain no old records | How much reacquisition without retention costs |
| A-Pooled | Pooled ridge/RLS, ID-agnostic | Simple shared dynamics; intentionally misses incompatible context changes, not a sole comparator |
| A-CtxStats | Exact pooled statistics of fixed context-conditioned features $[1,s]\otimes z$ | Strong shared model when descriptors represent the actual dynamics family |
| A-RLSBank | Per-regime packed $G_r,S_r$; exact ridge across all observations of that regime | No forgetting of quadratic sufficient statistics if budget fits |
| A-ModelBank | Compact acquired $\widehat\Theta_r$ snapshots; update on return via a declared batch proximal ridge prior, or report fixed zero-shot retrieval separately | Old dynamics can synthesize control for changed goals; count estimator state if also retaining statistics |
| A-GainBank | Store full $H$-step gain sequence per regime and fixed goal; on known-goal return retrieve it; on new goal report unsupported or predeclared current-model fallback, never silently recompute from hidden dynamics | Tests whether model retention is necessary at all |
| A-Oracle | True plant LQR | Evaluator-only reference, not a deployable method |

A-ModelBank/GainBank require a declared current-visit estimator and its memory charge. Use the same acquisition data and comparable regularization. Distinguish a stationary gain (different control contract) from finite-horizon gain sequence. A model bank may use fewer bytes than an importance sketch even when its estimator uses more temporary work.

Implement only these baselines and diagnostic task geometry in the first pilot; no candidate consolidation training. A full-data reference, if useful, can be evaluated as an explicitly resource-unmatched diagnostic. Store raw per-suite cost, acquisition/return values, one-step held-out MSE, goal-change results, bytes and CPU. Derive and plot memory cost versus regime count using actual formula, not only the small pilot. For initial diagnostic task metric, use estimator weights and data-only information; oracle geometry may be compared offline, never feed it to learner.

### 4.3 Kill test: exact accounting

For the default dimensions:

| Per-regime object | Float64 scalars | Bytes excluding metadata |
|---|---:|---:|
| Full dynamics snapshot | 24 | 192 |
| Packed ridge statistics | 21+24=45 | 360 |
| Full finite-horizon gain sequence, one goal | $30\times2\times4=240$ | 1,920 |
| Stationary gain, different contract | 8 | 64 |
| Dense rank-1 sketch plus projected anchor with $d=24$ | 25 | 200 |
| Dense rank-4 sketch plus anchor | 100 | 800 |

The actual shared parameter dimension may be larger (affine descriptor model has $d=48$); dense sketch cost rises accordingly. A live shared model, historical record identifiers, goals, current-visit sufficient stats, RNG/counters and transient decompositions must also be counted. **Do not claim per-regime low-rank sketch compression merely because rank is small.** A meaningful budget must be justified by deployment or scaling; do not select a tiny budget only because it excludes the bank. Report memory–cost frontier including full feasible bank and resource-unmatched reference. If the best compact classical solution already provides acceptable normalized return regret across goals at plausible bytes, recommend stopping Option A. No arbitrary additional memory architecture to rescue it.

### 4.4 Development-only independent physical check (within A2 cap)

Inspect and pin [Gymnasium Pendulum-v1](https://gymnasium.farama.org/environments/classic_control/pendulum/), package and source version. It exposes angle through cosine/sine, angular velocity, bounded torque/speed and a gravity parameter. Proposed near-upright development resets use documented reset bounds with $|\phi|\le.12$ rad, $|\omega|\le.15$ (verify exact source semantics); short exogenous segments, fixed bounded actions e.g. ±0.5 torque. Decode angle using `atan2(sin, cos)`, wrap differences. Use two development gravity regimes (e.g. 8 and 12) and return; fresh reporting gravities/seeds remain reserved. No claim of official swing-up score. Verify actual integration order and clipping. Use true environment to evaluate estimated-gain controllers on common reset/seed tapes, applying identical actuator limits. Record time spent outside local operating region and any saturation; finite-horizon linear optimality identity does not apply to nonlinear clipped dynamics.

Compare local LS/RLS banks with a physics-feature regression on observed state/action (e.g. known $\sin\phi$ dependence if supplied equally) and appropriate simulator oracle/reference. A simulator-provided gravity value is withheld unless common public feature. If a two-coefficient physical fit solves it cheaply, this is another reason not to force a complex memory method. If dependency cannot be pinned or budget cannot support even a small pilot, report BLOCKED, not an external negative result; propose exact intake before confirmation. No physical hardware actuation.

### 4.5 Prospective pilot decision preferences (freeze before running)

For development only, a useful provisional absolute control target is normalized excess LQR cost $e=(J-J^*)/\max(J^*,10^{-8})$, using the known positive cost scale in these engineering fixtures. Report absolute cost and justify any different physical scale. Use .05 as an illustrative acceptable excess-cost target, inspect the worst return and goal separately, and treat four suites as descriptive. If a feasible classical bank reaches this target across declared returns/goals and the claimed budget has no natural deployment basis, recommend no-go. If acquisition itself is poor, diagnose estimation/excitation rather than call it memory failure; measure zero-shot return relative to acquisition and the full-data reference. A larger return regret alone does not justify a sketch. Require a nontrivial gap in retention at an application-justified byte budget, an estimated (non-oracle) geometry with useful diagnostic fidelity, and a candidate feasible at those bytes. Do not change the target, budgets, or family after observing pilot performance. The eventual confirmatory margin needs separate rationale and approval.

## 5. Conditional candidate A3 — matched control-sensitive retention

Only after A0–A2 demonstrate a real gap and receive approval, investigate **one** candidate. Do not automatically implement it now.

Use the same affine context-conditioned model for both sketch variants:

$$\Theta(r;\theta)=M_0+\sum_{j=1}^{s}\psi_j(r)M_j,\quad \theta=\operatorname{vec}(M_0,\ldots,M_s).$$

$\psi$ is fixed and public; in related scalar-descriptor pilot $\psi_1=s_r$. No hidden learned basis or task-family labels. An independent model bank remains a stronger capacity/representation alternative. Let $D$ be the stacked design for vectorized transitions; for one observation of a single plant, $D=z^\top\otimes I_n$. Incorporate $\psi$ into that design for the shared parameterization. Current loss $\ell=\|D\theta-y\|^2/(2N)$ where $N$ is number of transitions, not scalar output coordinates.

At observed visit completion, let $\bar\theta_r$ be the acquired model. Construct the estimated PSD control metric via finite-horizon gain sensitivity on the **estimated** plant, with declared training goals, common initial/noise moments and consistent parameter scaling. If noise moments are estimated, count state and use identical access for controls. Aggregate over known training goals with a fixed probability distribution. Do not include the held-out goal. Compute the prediction metric from the same allowed design information $\widehat H_{pred}=D_r^\top D_r/N_r$. For both metrics, specify exactly how visit Gram matrices are accumulated, what can be retained transiently and what is discarded. No reading a complete external trajectory after the visit. Count those stats at peak and include an exact-statistics comparator.

For top $k$ eigenpairs of either PSD metric, use

$$C_r=\Lambda_{r,k}^{1/2}U_{r,k}^\top,\quad a_r=C_r\bar\theta_r.$$

Use the same fixed trace normalization (if nonzero) for penalties, but preserve the unnormalized physical metric for the analysis; define zero-matrix convention, deterministic eigenspace handling at ties, and rank/capacity feasibility before runs. Store projected anchor only, no hidden historical full model. Equal quotas over maximum declared registry, deterministic eviction; compare against equally budgeted compact banks and replay. The current regime's record is excluded from the old penalty during its reacquisition.

One batch update:

$$\theta^+=\arg\min_\theta \frac1{2N}\|D\theta-y\|^2+\frac\mu2\|\theta-\theta^-\|^2+\frac\lambda2\sum_{r\ne r_{current}}w_r\|C_r\theta-a_r\|^2,$$

$$[D^\top D/N+\mu I+\lambda\sum w_r C_r^\top C_r]\theta^+=D^\top y/N+\mu\theta^-+\lambda\sum w_r C_r^\top a_r.$$

$\mu>0,\lambda\ge0$, fixed nonnegative regime weights; solve SPD system (not inversion). If no old records use current proximal solve. Set any penalty scale and hyperparameter grid on development before reporting; rank constrained by actual bytes. A sketch method is not automatically a memory improvement. If no useful rank fits the same plausible memory contract, do not proceed. A common basis across regimes is a separate Option C question, not an unapproved A3 repair.

```text
on context transition:
  finalize the previous observed visit (no schedule/evaluator access)
  estimate the chosen geometry from permitted visit state
  create/replace its bounded sketch; discard unpermitted history
before feedback:
  predict with current shared estimate and observed context
  if recurrence: evaluator snapshots actual controller cost, no feedback to learner
after feedback:
  solve the same proximal system for each matched method
  account for bytes, data and solve work
  update allowed visit sufficient stats
```

Matched controls: same shared model and optimizer with no history, random/isotropic rank-$k$ sketch, prediction sketch, control sketch. Strong references from A2 plus experience replay using same memory ceiling and replay cap. Compare full bank if feasible. A true task metric is evaluator-only. Do not test multiple regularization families to salvage a negative result.

## 6. Theory target and limitations

For a true PSD local metric $H$, estimated PSD $\widehat H$ with $\|H-\widehat H\|_{op}\le\epsilon$, top-$k$ sketch $C$, and $\|h\|\le\rho$,

$$h^\top Hh\le\|Ch\|^2+[\lambda_{k+1}(\widehat H)+\epsilon]\rho^2.$$

Proof: decompose estimated metric in its orthonormal eigenbasis; retained terms give sketch energy, discarded terms bounded by largest discarded eigenvalue, estimation term by operator norm. Standard spectral bound, not new theory. For arbitrary acquisition anchor $\bar\theta$, true control cost $f(\theta)$ may have nonzero gradient $g$ and indefinite Hessian $H_{anchor}$. With $L_H$-Lipschitz Hessian on a radius-$\rho$ ball and a valid PSD approximation error bound,

$$f(\bar\theta+h)-f(\bar\theta)\le\|g\|\rho+\tfrac12\|Ch\|^2+\tfrac12(\lambda_{k+1}+\epsilon)\rho^2+L_H\rho^3/6.$$

Add initial regret to get absolute return regret. A learned anchor is not automatically optimal; ignore neither the first-order term nor accumulated drift. Prove or bound estimated geometry error, including plant estimation error and difference between plug-in optimal curvature and true anchor curvature. A one-step trust region only yields a sum of step lengths for cumulative drift unless a tighter argument is proved. A meaningful new result might relate finite-data estimation and a justified byte budget to control degradation across recurrence and a *declared* goal family; do not claim it until proof and prior-art checks are complete. Test the rank and estimation assumptions empirically, including cases where the bound is loose or invalid.

## 7. Prospective confirmatory plan (A4, not authorized now)

If A3 is justified after review, draft one frozen study with one primary comparison control-sketch versus prediction-sketch; one predefined comparison to strongest feasible classical bank and one resource-matched replay reference if necessary. Other controls descriptive unless declared in primary family. Use same data, model class for matched variants, observed context, initialization, solver and memory budget. Justify $N$ independent system suites from pilot variability and target meaningful effect; reserve fresh confirmation and external system namespaces, two paired initializations only if stochastic; no pseudoreplication across visits.

Primary metric: average over returning regimes and declared goals of $(J(K)-J^*)/\max(J^*,s_{min})$ evaluated before new regime transitions, with $s_{min}>0$ defined in fixed cost units before reporting. Also absolute $J$ and oracle cost. A predeclared primary claim could require a mean reduction of 0.05 normalized cost units (or another application-justified margin locked before reporting), interval and adjusted test appropriate to meaningful superiority; distinct noninferiority + byte saving if claiming compression. Do not demand percentages on nearly zero regret. Operational harm guard: define allowed per-regime/new-goal/current-regime cost increase and instability/failure policy *before* reporting. Sample size, $s_{min}$, margin, memory budget and fallback penalties need review; none estimated from reporting outcomes. Report acquisition cost, return before feedback, 10/50/100-transition recovery, forgetting delta, MSE, horizon sensitivity, spectrum/tail, byte and CPU frontier. Negative, mixed, and inconclusive outcomes remain visible. Hold external nonlinear conditions untouched until method freeze. No claim that one small simulator is real-world validation.

## 8. Repository and engineering contract

```text
ControlRelevantMemory/
  README.md, AGENTS.md, pyproject.toml, requirements.lock
  research/{question,prior_art,mathematics,baseline_feasibility,decisions}.md
  src/crm/{systems,tapes,identification,lqr,metrics,resource,runner}.py
  tests/{test_lqr,test_rls,test_sensitivity,test_causality,test_budget,test_stats}.py
  configs/development.yaml
  protocols/{A2_development,A4_proposal}.md
  results/A2/{manifest.json,raw.csv,summary.json,resource_ledger.jsonl,figures/}
```

Suggested interfaces: `PlantEvaluator` contains true matrices; `TransitionTape` yields `(r,x,u,y)` causally (learner must not retain generator or future tape); `Estimator.predict(r,x,u)` and `.update(batch)`; `.model_for(r)` retrieves permitted estimate; `lqr(A,B,Q,R,Qf,H)` returns gains/cost matrices; `evaluate_gains(true_plant,gains,cost,X0,W)` evaluator only; `.snapshot_state()` for byte inventory and continuation. Use NumPy/SciPy and pytest; do not require PyTorch or GPU. Record Python, BLAS, versions, source hashes and CPU threads. Define numerical tolerances for deterministic fixtures: relative residual/identity agreement around `1e-9` for well-conditioned float64 solves, finite-difference convergence to `1e-5` relative or scale-aware absolute tolerance; justify condition-dependent exceptions in advance. Tests include exact RLS/batch parity, PSD/symmetry and gain derivatives, no evaluator/future reads, buffer bound, checkpoint continuation, resource ledger and independently verified metrics.

## 9. Required figures and outputs

Analytic vs measured figures must be labeled. Produce: (1) known LQR regret example; (2) exact bytes versus regime count; (3) acquisition/return normalized cost and prediction error for all classical baselines; (4) estimated versus evaluator-only geometry eigenvalues, principal angles or tail and actual local perturbation cost; (5) external development pilot trajectory/control-effort plot if performed. Do not report pilot confidence intervals as independent confirmation. Keep failures visible. No fabricated candidate curves.

## 10. A0–A2 completion criteria

- [ ] Closest literature methods and assumptions compared; novelty still explicitly open if uncertain.
- [ ] Exact information/model/goal contract and analytic derivations reproduced by independent fixtures.
- [ ] RLS/statistics, model bank, controller bank and pooled/context baselines run on all four development suites, or a justified early no-go from analytic dominance.
- [ ] Actual memory arithmetic, measured CPU and plausible application budget documented; no contrived cap.
- [ ] Data-only vs oracle task metric diagnostic and limits assessed where meaningful.
- [ ] Early external simulator development check run or exact blocker documented.
- [ ] Stop memo says CONTINUE, REFORMULATE, DEFER or STOP, with strongest opposing evidence and next required approval.

If the classical bank solves the declared problem, submit the result and recommend Option B or a genuinely different scientific question. Do not invent A3 by changing the assumptions after the fact.

## 11. What would a successful paper establish?

At minimum, a precise mathematical problem not already solved by ordinary identification; a nontrivial new retention or finite-data control result; a specific method following from that result; matched prediction geometry and strong banks; a useful control/memory trade-off beyond development on an external dynamics family. A negative feasibility study is valid but not automatically a novel paper. No world-model, control-safety or theorem claim beyond tested assumptions.

## 12. Shared startup execution and stop contract

This file and `PROMPT_A.md` authorize nothing by themselves until the researcher supplies them as a directive. When supplied, first implement and run only the A0–A2 bounded baseline program. Initial **1,800 CPU-second cap** including failed runs, tests, code-driven diagnostics, analysis and a declared routine-work allowance (e.g. 120 seconds); reserve 300 CPU-seconds for final verification and report. One numerical thread per process, one scientific worker for this project, no more than two overall across A–D; coordinate or run serially if aggregate tracking is unavailable. No paid cloud or GPU. Proposed process RSS cap 2 GiB and 128 MiB numerical scratch for the initial small linear pilot, measured separately from actual persistent learner bytes; adjust only by review. Profile on development; if planned work cannot fit with reserve, stop rather than drop the strongest baseline. Charge cumulative ledger; no resets. A future reporting allocation (e.g. up to 7,200 CPU-seconds) is separate and **not** authorized.

Read [the lifecycle](00_RESEARCH_LIFECYCLE.md), preserve GAUSE's existing repository and manuscript evidence, use isolated workspaces and shared immutable numerical utilities only when verified. Commit or deliver files with exact paths and reproducibility commands; push to a remote only if the researcher explicitly approves repository/location and publication scope. Do not delete existing user work. No unauthorized benchmark substitution, test access, model expansion, MoE, or post-failure sweep. Submit the bounded feasibility package for human scientific review before the candidate or reporting study. Use the separate launch prompt for a concise copy-ready directive.
