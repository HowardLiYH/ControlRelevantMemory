# Reproduction and evidence map

Use a fresh clone and Python 3.11.1 for the closest reproduction. Exact dependency versions, BLAS configuration, platform and acquired source hashes are recorded in [environment.json](results/A2/environment.json). Floating-point/library-build differences may prevent bitwise equality; scientific comparisons use the declared float64 tolerances. The retained instrumentation replay reproduced all linear primary CSV rows exactly; Pendulum scientific metrics, serialized bytes and numeric bytes also match, but live Python heap measurements differ with execution context (see D004).

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python scripts/charged.py --label reproduce-fixtures --final -- .venv/bin/python -m pytest -q
.venv/bin/python scripts/charged.py --label reproduce-audit --final -- .venv/bin/python scripts/verify_results.py
```

`charged.py` reads the retained cumulative ledger, obtains the shared local lock, fixes numerical thread counts at one, sets `PYTHONPATH=src`, measures child and observer CPU, and preserves separate logs for failures and successes. `--final` permits verification to use the reserved allowance; it does not increase the 1,800-second cap. Dependency installation in a new environment also consumes resources and should be charged if counting a new investigation. Original dependency attempts are already in the ledger. Do not reset the original ledger to hide work.

To rerun the same development programs (not required merely to inspect results), use fresh output paths. No new seeds are generated:

```sh
.venv/bin/python scripts/charged.py --label reproduce-linear --final -- .venv/bin/python -m crm.runner --out results/reproduction/linear
.venv/bin/python scripts/charged.py --label reproduce-pendulum --final -- .venv/bin/python -m crm.pendulum --out results/reproduction/pendulum
.venv/bin/python scripts/charged.py --label reproduce-compare --final -- .venv/bin/python scripts/compare_saved.py results/A2 results/reproduction
```

Output directories must not exist. Repeated commands intentionally fail rather than overwrite a run. Select another clearly named path if a reproduction is intentionally repeated. The comparison script checks scientific rows at rtol=1e-9/atol=1e-10 and excludes interpreter-dependent byte metadata. The original independent reconstruction checks saved models/gains from permitted tape prefixes, not merely equality with a rerun. Its Pendulum checks use the declared 2e-6 observation tolerance.

Regenerate summary tables and figures from the archived raw evidence:

```sh
.venv/bin/python scripts/charged.py --label reproduce-analysis --final -- .venv/bin/python scripts/analyze.py
```

This overwrites only derived tables/figures/summary, not raw runs. Matplotlib/PNG metadata may differ across environments. Resource instrumentation is available through `scripts/count_operations.py --out NEW_PATH --only both`; inspect retained outputs unless deliberately repeating the accounting check, and charge any repeat. It permits only live Python heap metadata differences, with exact scientific/serialized/numeric-byte equality.

| Artifact | Contents / role |
|---|---|
| `contracts/` | All four user-supplied files, byte-preserved with normalized names. |
| `configs/development.json`, `protocols/A2_development.md` | Prospective defaults, seeds, information access, margins, failure rules and scope. |
| `results/A2/preflight.json` | Measured conservative resource bound and pre-run source/config/test hashes. |
| `src/crm/`, `tests/` | Classical implementations, geometry diagnostics, tests and analysis helpers. |
| `results/A2/linear/raw.csv` | All 2,520 suite/visit/checkpoint/method/goal rows; 120 unsupported cases explicit. |
| `results/A2/linear/prequential.csv` | All 2,880 predictions before feedback batches. |
| `results/A2/linear/audit_arrays.npz` | Evaluator-only truth, observed training/held-out tapes, reconstructed models and gain sequences. Never a learner cache. |
| `results/A2/linear/geometry.json` | All 12 geometry diagnostics and 192 perturbations, including unfavorable signs/angles. |
| `results/A2/linear/generator_metadata.json` | Every plant's stability/controllability diagnostics; no performance rejection. |
| `results/A2/pendulum/` | Source pin, all 800 training transitions, 360 rollouts, 10,800 trajectory steps, fit spectra and audit arrays. |
| `results/A2/profile-linear/`, `profile_external.json` | Charged engineering profiles; reused seeds are not extra statistical units. |
| `results/A2/accounting-replay*/` | Failed partial and verified operation-count replays; never independent replications. |
| `results/A2/verification.json` | Independent mathematical reconstruction outcomes by the same collaborator. |
| `results/A2/{summary.json,suite_summary.csv,retention.csv}` | Descriptive results, suite/goal breakdown and acquisition-to-return differences. |
| `results/A2/figures/` | Analytic or development figures, each explicitly labeled. |
| `results/A2/resource_ledger.jsonl`, `logs/`, `resources.json` | Complete measured charges plus routine allowance, commands and failed attempts. |
| `results/A2/manifest.json` | SHA-256/size inventory of publication files, excluding itself and Git/environment/cache files. |
| `decision.md`, `decision.json`, `research/` | Review memo, shared report schema, scientific derivations, literature audit and decision history. |

Pickle is used only to measure and unit-test locally created learner checkpoints. Publication audit arrays use NumPy's non-object arrays; do not load untrusted pickle files. No large external dataset, paid service, GPU or GAUSE dependency is required. Gymnasium is an external MIT-licensed dependency; its source is pinned, not vendored. New code was written for this isolated investigation; no repository-wide license grant is inferred for user-supplied contracts.

Review-only stopping point: these commands document reproducibility; they do not authorize another research stage, new seeds, new mechanisms or reporting runs.
