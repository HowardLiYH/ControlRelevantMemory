# Research decision record

## 2026-12-01 D001 — scope and resources, before scientific runs

Follow the supplied hierarchy; execute only A0–A2. Preserve all outcomes. Isolate this repository; no GAUSE reuse. Use the proposed numerical defaults without tuning. No application-specific memory ceiling is supplied: report actual bytes and scaling, do not invent one to exclude banks. A3/A4 depend on a surviving gap and separate review.

Routine setup, file operations, source reading/acquisition and publication allowance: 120 CPU seconds, charged once. Scientific processes, diagnostics, analysis and tests are measured separately by `scripts/charged.py`, including failures and child CPU. One process/thread; shared lock serializes cooperating scientific workers. System-wide `ps` access was denied by the sandbox; no claim of visibility into unrelated external projects. No other A–D worker is launched by this project.

## 2026-12-01 D002 — destination

Researcher explicitly approved creation of public `HowardLiYH/ControlRelevantMemory`. Publish only this bounded scientific package after verification, then stop.

## 2026-12-01 D003 — fixture correction before performance inspection

First numerical test run: 12 passed, 1 failed. The derivative test incorrectly required final accuracy at every finite-difference step, including the coarse 1e-3 step (observed truncation error 1.01e-5 absolute). The contract requires convergence on a decreasing grid. Corrected the test to require decreasing gain AND Riccati errors and the same original tolerance at the finest 1e-5 step; no numerical formula or tolerance changed. Preserved first failure log and CPU charge. No baseline performance has been inspected.

Gymnasium 1.2.3 installed after network-restricted attempt failed. Source inspected in full: reset x_init/y_init are symmetric bounds; velocity updated then clipped, then angle updated with new velocity; torque clipped before cost and integration. Installed docstring example has stale low/high names, so executable source and documented x_init/y_init are authoritative. No simulator replacement.
