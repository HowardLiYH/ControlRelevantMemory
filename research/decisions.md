# Research decision record

## 2026-12-01 D001 — scope and resources, before scientific runs

Follow the supplied hierarchy; execute only A0–A2. Preserve all outcomes. Isolate this repository; no GAUSE reuse. Use the proposed numerical defaults without tuning. No application-specific memory ceiling is supplied: report actual bytes and scaling, do not invent one to exclude banks. A3/A4 depend on a surviving gap and separate review.

Routine setup, file operations, source reading/acquisition and publication allowance: 120 CPU seconds, charged once. Scientific processes, diagnostics, analysis and tests are measured separately by `scripts/charged.py`, including failures and child CPU. One process/thread; shared lock serializes cooperating scientific workers. System-wide `ps` access was denied by the sandbox; no claim of visibility into unrelated external projects. No other A–D worker is launched by this project.

## 2026-12-01 D002 — destination

Researcher explicitly approved creation of public `HowardLiYH/ControlRelevantMemory`. Publish only this bounded scientific package after verification, then stop.

## 2026-12-01 D003 — fixture correction before performance inspection

First numerical test run: 12 passed, 1 failed. The derivative test incorrectly required final accuracy at every finite-difference step, including the coarse 1e-3 step (observed truncation error 1.01e-5 absolute). The contract requires convergence on a decreasing grid. Corrected the test to require decreasing gain AND Riccati errors and the same original tolerance at the finest 1e-5 step; no numerical formula or tolerance changed. Preserved first failure log and CPU charge. No baseline performance has been inspected.

Gymnasium 1.2.3 installed after network-restricted attempt failed. Source inspected in full: reset x_init/y_init are symmetric bounds; velocity updated then clipped, then angle updated with new velocity; torque clipped before cost and integration. Installed docstring example has stale low/high names, so executable source and documented x_init/y_init are authoritative. No simulator replacement.

## 2026-12-01 D004 — final accounting instrumentation

The primary runs retained CPU/RSS and all outcomes but did not count individual solver operations. Before publication, replay the unchanged programs once with counting wrappers around NumPy linear-algebra entry points. Charge the replay, preserve its artifacts and require exact equality of all primary rows. This closes an accounting omission, not a new experiment or independent replication. No seeds, estimators, margins or scientific code change. Figure label positions may be corrected without changing data. Final documentation will distinguish explicit solver calls from internal BLAS/LAPACK operations and partial per-method timings from complete process CPU.

First instrumentation attempt reproduced all linear primary rows exactly, then failed during Pendulum checkpoint serialization: runpy did not bind the executed module as `__main__`, so pickle could not locate its learner class. Preserve that partial output and failed charge. Set runpy's `alter_sys=True` to match ordinary `python -m` module execution, save counts after each completed component, and rerun into a new directory. This is an instrumentation harness fix only; primary scientific results remain untouched.

Second attempt saved complete linear counts and exact row parity. Pendulum completed but the strict CSV comparison rejected 240 live Python heap byte fields (for example 1933 versus 1765 bytes). Inspection found no other changed field: scientific metrics, serialized bytes and numeric bytes were identical. Python shared-key dictionary allocation depends on earlier class instantiations/import context, so live heap is not a portable checkpoint size. Preserve this failed assertion and all artifacts. Refine accounting comparison to allow only `python_heap_bytes` differences and record them; rerun only the missing Pendulum count component. This correction does not relax any scientific tolerance or change primary-run memory measurements.

The isolated Pendulum accounting replay passed with every CSV field identical, including heap bytes. The combined-process discrepancy remains evidence that live heap depends on execution context. Explicit solver counts are now available for both unchanged programs.

## 2026-12-01 D005 — scientific gate and stopping decision

Preflight passed with a conservative 746.079345 CPU-second bound against 1,800. All four suites and the pinned external pilot completed. ModelBank and RLSBank pass all 36 return/goal conditions with exact acquired-control recall; ModelBank needs 1,805 serialized bytes. No natural smaller byte cap exists. Dense per-regime rank-one storage exceeds a full small model snapshot. Recommend STOP as formulated, while retaining mixed geometry evidence and all weaker-baseline failures. Do not specify/train an A3 candidate because the conditional gap did not survive. No A4 protocol, reporting seeds, alternative mechanism or Option B begins.

Final fixtures: 18 passed. Independent reconstruction passed all supported linear rows, pre-update predictions and physical costs. Six figures visually reviewed; only label positions changed. Documentation distinguishes development from confirmation, code verification from external replication, and physical estimator bytes from complete controller state. Dependency metadata and file hashes are finalized for reproducibility without changing the experiment environment. Publication to the explicitly approved public repository is the remaining administrative action.

## 2026-12-01 D006 — publication verified and work stopped

Created public `HowardLiYH/ControlRelevantMemory` under explicit user authorization. The connector lacks repository creation, so authenticated GitHub CLI created it. First push failed with HTTP 400 and the GitHub API confirmed the repository remained empty. Retrying with per-command `http.postBuffer=524288000` succeeded; no global Git configuration changed. GitHub's commit API then verified results commit `1262f368231130ba0a27431645f8cf34bb3b69f8`. Standard CSV CRLF records are preserved byte-for-byte; Git attributes identify them explicitly. Publication/setup work falls under the original routine allowance.

Final charged CPU is 263.062541 seconds, peak observed RSS 104,480,768 bytes. This final administrative update closes the checklist and refreshes hashes, with no additional scientific execution. Stop for review. No hypothesis rescue, candidate modification, reporting run or next stage is authorized or initiated.
