# A2 classical feasibility findings

Evidence: exploratory development only, four independent generated suites. Related suites: 110101–110102; weakly related suites: 110103–110104. Each has three labeled regimes visited twice, 200 identification transitions per visit and fixed common exogenous tapes. All seven declared references ran. No draws were discarded, no hyperparameters were tuned, and no candidate was implemented.

## Return before feedback is already solved by small banks

The engineering target was normalized excess expected LQR cost e=(J−J*)/max(J*,1e−8) ≤ 0.05 on **every** return/goal condition. The table averages over 36 conditions (four suites × three regimes × three goals), except GainBank's 24 supported conditions. Units of J are synthetic quadratic cost units. The oracle three-goal mean is 9.478818514031207. Means of ratios are reported directly, not ratios of mean costs.

| Method | Mean return J | Mean return e | Worst return e | Conditions above .05 | Maximum serialized bytes |
|---|---:|---:|---:|---:|---:|
| Reset | 10.2112790461 | .0751567686 | .2360409448 | 23/36 | 1,136 |
| Pooled | 9.8115153755 | .0339744606 | .2080287241 | 9/36 | 1,138 |
| CtxStats | 9.8031734964 | .0324481716 | .1825511405 | 9/36 | 1,788 |
| RLSBank | 9.4827799095 | .0004022161 | .0016460121 | 0/36 | 2,049 |
| ModelBank | 9.4827799095 | .0004022161 | .0016460121 | 0/36 | 1,805 |
| GainBank (G0/G1 only) | 8.7270638151 | .0004099029 | .0016460121 | 0/24 | 12,847 |
| Oracle, evaluator only | 9.4788185140 | 0 | 0 | 0/36 | Not a deployable learner |

GainBank's corresponding two-goal oracle mean is 8.723292024160191; its raw J must not be compared against the three-goal means as though the tasks were identical. G2 is explicitly unsupported at all 120 corresponding checkpoint rows. Oracle's CSV zero bytes means no learner object exists, not that true dynamics are free deployable information.

ModelBank and RLSBank have **zero acquisition-to-return cost change** on every return/goal row. Their mean e is 0.04022%, worst 0.16460%, against the 5% threshold. Their small positive gap is acquired estimation error, not forgetting. Four suite means range from .000260369 to .000542455, sample SD .000115714. The 36 conditions are correlated within suites; they do not provide 36 independent replications or a confirmatory confidence interval.

| Method | Mean acquisition e | Mean return held-out squared-vector prediction error | Worst return minus acquisition J |
|---|---:|---:|---:|
| Reset | .0004022161 | 1.064232516 | 2.571425707 |
| Pooled | .0164085851 | .368956775 | 1.229930132 |
| CtxStats | .0053575262 | .201158822 | 1.986954983 |
| RLSBank | .0004022161 | .041025216 | 0 |
| ModelBank | .0004022161 | .041025216 | 0 |
| GainBank (two goals) | .0004099029 | 1.064232516 | 0 |
| Oracle | 0 | .039865107 | 0 |

GainBank's prediction is intentionally from an empty current estimator at return: it retained gains, not dynamics. Its excellent fixed-goal control and poor prediction are compatible. Model snapshots retain both dynamics prediction and synthesis for G2. Exact statistics additionally retain historical information for cumulative updates; ModelBank's declared return proximal fit does not claim exact historical-ridge equivalence.

CtxStats has mean return e=.000289118 on related suites but .064607225 on weakly related suites; maxima .001500106 and .182551140. The latter affine model cannot generally represent three independent plants. This is representation bias/interference, not evidence that even an adequate bank forgets. Pooled fitting also ignores conflicting regime identities. Weak comparators alone would have created a misleading research opportunity.

All 0/10/50/100/200-transition recovery checkpoints, per-goal results and absolute costs remain in [raw.csv](../results/A2/linear/raw.csv); [suite_summary.csv](../results/A2/suite_summary.csv) and [retention.csv](../results/A2/retention.csv) expose the aggregation. No recovery curve was used to select a variant.

## Persistent memory and the proposed dense-sketch crossover

| Method | Maximum distinct numeric bytes | Maximum complete serialized checkpoint | Maximum primary-run Python heap bytes |
|---|---:|---:|---:|
| Reset | 648 | 1,136 | 3,215 |
| Pooled | 648 | 1,138 | 3,216 |
| CtxStats | 1,296 | 1,788 | 3,866 |
| RLSBank | 1,368 | 2,049 | 5,065 |
| ModelBank | 1,224 | 1,805 | 4,255 |
| GainBank | 12,168 | 12,847 | 15,846 |

All serialized learner fields count: two public goal matrices and R (288 numeric bytes), current estimator, retained bank, IDs, counters, descriptors and configuration. No RNG, evaluator or external checkpoint handle is retained. Python code/interpreter and transient factorization arrays are process/scratch resources, not hidden persistent learning state. Pickle protocol 5 sizes are exact for this implementation and pinned runtime, not universal minimum encodings. Live heap accounting is context-dependent; the instrumentation check exposed this explicitly for Pendulum.

For R labeled regimes, numeric storage is 192R+360+288 for ModelBank, 360R+288 for RLSBank, and 3840R+360+288 for the two-goal finite-horizon GainBank. These formulas include a current estimator where needed. At three regimes they reproduce the numeric inventory. They exclude metadata and are labeled analytic in the scaling figure.

A full dynamics snapshot has 24 float64 parameters, 192 bytes. A dense rank-k basis plus projected anchor requires k(d+1) numbers per regime: rank one costs 200 bytes at d=24, or 392 at the affine d=48, before shared-model/current-estimator/configuration overhead. Rank four costs 800 or 1,568. There is no positive integer k with k(d+1)<24 for d≥24. The plotted sketch curves are optimistic lower bounds, not a trained candidate or a measured memory/performance frontier. This rules out a claimed per-regime dense-sketch advantage in this setting, not all possible compression.

No deployment device, admissible regime population or natural byte ceiling was supplied. Selecting a budget just below the bank after seeing these numbers would manufacture the problem. Larger populations or other model classes may pose different questions, but they are not tested here.

## Geometry supports anisotropy, not a retention advantage

The hand-computable two-coordinate fixture has equal prediction error .01 and excess control costs .9900990099 versus .005, a ratio of 198.0198. This is a classical analytic illustration, not evidence from a new method.

Across 12 regime diagnostics, plug-in versus evaluator task-geometry relative operator error averages .06159 (range .01742–.10831). The leading eigenvector angle averages 4.31° (worst 11.75°). Positive evidence: data-only curvature captures the main local direction reasonably well on these small, well-excited systems.

The largest rank-four principal angle reaches **88.49°**, at seed 110102, regime 2. At that cutoff the oracle fourth/fifth eigenvalues are approximately 4.00670/3.98398, a small gap; this is a post-run explanation of sensitivity, not a rank-selection rule. Estimated values are 4.09850/4.01742. Rank-four discarded trace fractions range from 18.45% to 35.24%. PSD and a small rank do not establish negligible loss.

True acquired-anchor gradient norms range .06805–.43334. **87 of 192 perturbations improve true-plant cost relative to the learned anchor**, even though the plug-in quadratic increment is nonnegative. The omitted first-order term and difference in curvature objectives matter. At the true optimum, the smallest-radius quadratic approximation behaves well (mean relative error .000338, worst .00448 for qualifying nonzero quadratic predictions). These statements concern different expansion points and must not be conflated.

No training update, consolidated sketch, retained candidate state, or oracle-guided learning was executed. The full perturbation evidence, including poor angles and negative increments, is retained.

## Pinned external simulator: simple estimators again suffice locally

Gymnasium 1.2.3 `Pendulum-v1` passed source/interface checks. The exact installed source hash and integration/observation conventions are in [source_pin.json](../results/A2/pendulum/source_pin.json). True gravity was hidden from learners; fitting used only observed transitions and declared physics features. The known local reference is an evaluator, **not a nonlinear optimum**.

| Method | Mean return actual simulator cost | Worst return cost | Mean sum of squared torque | Serialized estimator-bank bytes |
|---|---:|---:|---:|---:|
| LocalLS bank | .039084215337 | .103030773057 | 2.280309891 | 622 |
| Physics-feature bank | .039082123275 | .103030693074 | 2.272377875 | 510 |
| True local-linear reference | .039082123275 | .103030693074 | 2.272377873 | Evaluator only |

Each row summarizes 40 return rollouts (two gravities × 20 common resets); acquisition records bring the complete pilot to 360 rollouts. Reset reuse across phases/methods is paired, not independent replication. The local LS mean cost exceeds the local reference by approximately 2.0921e−6; the physics fit agrees to approximately 5e−14 in mean. These are raw simulator cost differences, not normalized nonlinear optimal-control regret.

All methods have zero outside-region return steps and 10 saturated return steps over 1,200 return steps each. **68 of 800 identification steps leave the declared local region**; no speed clipping occurred. These observations remain visible rather than filtering the training tape. Evaluation is near upright, with finite H=30 and clipped torque; no swing-up, safety or global nonlinear-control claim is supported.

The physical inventory measures the complete estimator bank (80 numeric bytes for Physics; 192 for LocalLS). Public Q/R/H and synthesized gains live in the evaluator's common control routine, so these figures are **not** full deployed-controller bytes and must not be compared directly with the linear table's complete learner/controller configuration. Process/scratch accounting includes that work.

## Verification and limits

Independent mathematical reconstruction (same collaborator, different formulas) checks every supported linear cost/gain/model row and all pre-update predictions using only permitted data prefixes. Maximum cost discrepancy is 2.84e−14; maximum model discrepancy 4.36e−13. All 360 physical costs were reconstructed from saved trajectories, with maximum discrepancy 8.60e−13. Numerical fixtures cover ridge/RLS, rank deficiency, signed LQR, cost identity, derivatives, anchor gradients, PSD, continuation, observation access and descriptive statistics.

These are software/engineering checks, not external academic replication. Isolation is a logical API boundary in one Python process, not an adversarial security boundary. Runtime instrumentation reuses the same seeds and adds no scientific units. No confirmatory inference, new theorem, universal memory lower bound or candidate advantage follows from the pilot.
