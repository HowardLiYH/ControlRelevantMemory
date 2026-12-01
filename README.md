# Control-Relevant Memory — A0–A2 feasibility

**COMPLETE — STOP for scientific review.** Research date: 2026-12-01. Development evidence only; no candidate method or reporting runs.

The proposed question does not survive its initial feasibility gate in this contract. A compact model bank preserves acquired control on every tested return and goal, with a worst normalized cost gap of **0.001646 (0.1646%)**, below the fixed **0.05 (5%)** target. Its complete serialized learner state is **1,805 bytes**. No natural deployment memory constraint was supplied. A dense rank-one historical record already exceeds the numeric size of the complete small dynamics snapshot.

Start with the [scientific decision](decision.md), [full baseline findings and limitations](research/baseline_feasibility.md), and [reproduction/evidence map](REPRODUCE.md). The [machine-readable review memo](decision.json) follows the shared cross-project schema. Positive, negative, mixed and unsupported outcomes are all retained.

| Deliverable | Location |
|---|---|
| Question and falsifiers | [research/question.md](research/question.md) |
| Primary-literature matrix and search record | [research/prior_art.md](research/prior_art.md), [research/search_log.md](research/search_log.md) |
| Classical derivations and open proof obligations | [research/mathematics.md](research/mathematics.md) |
| Prospective experiment contract | [configs/development.json](configs/development.json), [protocols/A2_development.md](protocols/A2_development.md) |
| Implementations and verification | [src/crm](src/crm), [tests](tests), [independent reconstruction](results/A2/verification.json) |
| Complete linear and simulator evidence | [linear](results/A2/linear), [Pendulum](results/A2/pendulum), [figures](results/A2/figures) |
| Resource and provenance records | [ledger](results/A2/resource_ledger.jsonl), [resources](results/A2/resources.json), [manifest](results/A2/manifest.json) |
| Coordination records | [progress](PROGRESS.md), [decisions](research/decisions.md), [claim boundaries](research/claim_matrix.md) |

The geometry diagnostic is mixed: useful leading directions coexist with unstable larger subspaces and nonzero true acquired-anchor gradients. The Gymnasium 1.2.3 near-upright Pendulum development check ran successfully and favors simple physical/local estimators; it is not nonlinear optimality or safety validation. There are four independent linear suites, 2,520 checkpoint rows (120 explicitly unsupported), 2,880 pre-update prediction records, and 360 physical rollouts. All 18 final tests pass. Failed attempts and same-seed accounting replays are preserved and charged, not counted as new scientific units.

Authorization hierarchy: the [lifecycle](contracts/00_RESEARCH_LIFECYCLE.md) governs methodology, the [portfolio README](contracts/README_START_HERE.md) coordinates resources, the [implementation document](contracts/01_OPTION_A_IMPLEMENTATION.md) supplies the roadmap, and [PROMPT_A](contracts/PROMPT_A.md) authorizes only A0–A2. The four supplied files are preserved verbatim under normalized filenames. The original roadmap PDF was not supplied. Future roadmap stages are not execution authorization.

Resources: cumulative cap **1,800 CPU seconds**, including a **120-second routine-work allowance** and all measured scientific/test/analysis/failure work; a 300-second reserve was included in the prospective gate. One scientific process and one numerical thread, with a shared local lock. No GPU/cloud spending. Exact final charges and memory limits are in [resources.json](results/A2/resources.json). Runtime, complete persistent learner state and scratch memory are separate quantities.

Final charged total: **263.062541 CPU seconds**. Maximum observed process RSS: **104,480,768 bytes**. The complete results commit is [1262f368231130ba0a27431645f8cf34bb3b69f8](https://github.com/HowardLiYH/ControlRelevantMemory/commit/1262f368231130ba0a27431645f8cf34bb3b69f8); subsequent administrative documentation closes the publication record without changing scientific results.

Publication destination explicitly authorized by the researcher: public [HowardLiYH/ControlRelevantMemory](https://github.com/HowardLiYH/ControlRelevantMemory). This isolated repository does not modify or reuse GAUSE or other project results. General utilities may only be reused through the published immutable commit with their tests; no cross-project execution or messaging was performed.

**Stopped:** no A3 candidate, A4 reporting study, alternative algorithm, or Option B fallback has been initiated. Scientific review is the next action.
