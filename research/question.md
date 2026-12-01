# Question brief — Option A, A0–A2

Status: exploratory feasibility. No candidate method has been trained. The scientific question is whether a data-estimated control-sensitive memory can deliver useful zero-shot return control beyond ordinary identification under a justified storage constraint. The initial decision is whether this problem exists in the supplied contract, not which sketch variant wins.

The proposed mechanism is sensible in one limited respect: two model errors of equal prediction magnitude can have very different decision costs. That fact alone does not imply that a specialized memory is needed. A compact model snapshot can retain the entire acquired dynamics, synthesize controllers for new goals, and avoid any cross-regime interference. Exact per-regime sufficient statistics additionally preserve the quadratic information required for future ridge updates. Fixed-goal controllers can be recalled directly, although finite-horizon gain sequences are substantially larger here.

## Information and model contract

The plant is fully observed, linear, stationary within labeled regimes, with exogenous action tapes and independent zero-mean Gaussian disturbances. State x is in R^4, action u in R^2, dynamics Theta=[A B] in R^(4x6). The learner receives only the current ID and descriptor, public costs, then state/action and successor in causal batches. It never receives true matrices, future regimes, held-out outcomes, or oracle geometry. The evaluator owns those objects. Software interfaces and mutation checks enforce logical separation; this is not an adversarial operating-system security sandbox.

ID-only methods include reset, pooled ridge, per-ID statistics, model snapshots and gains. The descriptor baseline uses [z;s z] with 12 features, exactly specified for related regimes. On the two independent-regime suites it is generally misspecified; its residual bias must not be called forgetting. Pooled ID-agnostic ridge is also misspecified across incompatible regimes and is not the sole comparator.

Control is unconstrained, signed-gain finite-horizon LQR (u=Kx), H=30, known goals and moments. Expected cost is evaluated on the actual linear plant. G0 and G1 are known training goals; G2 is supplied only for diagnostic controller synthesis. No inference of an unknown goal, exploration policy, hidden regime, nonlinear guarantee or infinite-horizon stability is tested. Pendulum has separate saturation/nonlinearity limitations.

## Hypotheses and falsifiers

- H-A1: competitive classical memory leaves a material return-time information loss under an application-justified byte budget. Falsifier in this contract: compact banks meet every declared return/goal target, with no natural reason to exclude their storage.
- H-A2: the estimated task metric differs from prediction geometry and approximates relevant local control costs. Test plug-in spectra, angles, perturbations and true anchor gradients. A positive diagnostic does not establish a memory advantage.
- H-A3: a matched-budget retention algorithm improves realized control cost. NOT TESTED; A3 is not authorized.

The primary outcome is normalized excess expected cost immediately on return, before new feedback: (J-J*)/max(J*,1e-8). All absolute costs are retained. The provisional .05 engineering target was fixed before performance inspection; four independent system suites are descriptive development units. Goals, visits, perturbations and rollouts are not independent replications. There are no hypothesis tests or confirmatory confidence intervals.

## Resources and significance

Persistent state is measured as distinct numeric buffer bytes, full serialized checkpoint bytes (including metadata/configuration), and recursive live Python heap bytes. Process RSS and transient allocations are separate. No deployment device, population of regimes or justified memory ceiling was supplied. We will not choose a cap retrospectively to defeat exact banks. A valid no-go resolves whether the proposed initial program has a reason to proceed; it is not automatically a novel negative-results paper.

The full package must preserve positive, negative, mixed and unsupported outcomes. The strongest contrary evidence and open novelty questions will appear in the final decision. Next authorized action after this package: scientific review only. No candidate, follow-on sweep or Option B execution is implicit.
