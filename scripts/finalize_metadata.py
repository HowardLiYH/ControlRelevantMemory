"""Publication metadata only: aggregate measured ledger and hash existing artifacts.

Run after charged scientific work finishes. Its routine file/metadata work is
covered by the precharged 120-second routine allowance. Never resets the ledger.
"""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/A2'
ledger=[json.loads(x) for x in (OUT/'resource_ledger.jsonl').read_text().splitlines()]
cpu=sum(x['cpu_seconds'] for x in ledger)
linear=json.loads((OUT/'linear/run_summary.json').read_text())
physical=json.loads((OUT/'pendulum/summary.json').read_text())
counts={
    'linear':json.loads((OUT/'accounting-replay-verified/operation_counts.json').read_text())['linear'],
    'pendulum':json.loads((OUT/'accounting-pendulum/operation_counts.json').read_text())['pendulum']}
resources=dict(cpu_charged_seconds=cpu,cap_seconds=1800,routine_allowance_seconds=120,
    measured_seconds=cpu-120,remaining_seconds=1800-cpu,
    measured_wall_seconds=sum(x.get('wall_seconds',0) for x in ledger),
    peak_rss_bytes=max(x.get('peak_rss_bytes',0) for x in ledger),rss_cap_bytes=2147483648,
    primary_linear_traced_peak_bytes=linear['traced_peak_bytes'],
    primary_pendulum_traced_peak_bytes=physical['traced_peak_bytes'],scratch_cap_bytes=134217728,
    scientific_processes=1,numerical_threads=1,gpu_cloud_spend=0,
    ledger_events=len(ledger),failed_process_attempts=[{'event':x['event'],'attempt':x['attempt'],'log':x['log']} for x in ledger if x.get('exit_code',0)!=0],
    explicit_solver_operations_per_full_program=counts,
    linear_unique_identification_transitions=4800,linear_heldout_transitions=2400,
    linear_checkpoint_rows=2520,linear_supported_cost_rows=2400,linear_preupdate_records=2880,
    physical_unique_identification_transitions=800,physical_primary_rollouts=360,physical_primary_steps=10800,
    four_independent_linear_suites=4,reporting_runs=0,
    timing_limitations=[
      'CPU includes all measured subprocess user/system and observer CPU plus routine allowance; wall excludes interactive/source-reading wait time.',
      'ru_maxrss is measured at process exit, not a continuously enforced RSS hard limit. CPU has a per-child hard limit; calls are serialized.',
      'tracemalloc covers managed/NumPy allocations in the primary programs, including evaluator artifacts; it does not certify every native-library workspace. Process RSS independently remains below the scratch cap.',
      'Per-method CPU in linear/run_summary.json times start, pre-update predict/update and gain queries only; it excludes end/checkpoint inventory/evaluator prediction and is not a complete method runtime.',
      'Operation counts replay identical frozen programs; explicit NumPy entry calls are counted, not hidden LAPACK/BLAS internals. They apply to the primary scientific programs and same-program replays, not all tests/analysis/dependency commands.',
      'Profiles and accounting replays consume CPU but provide no independent scientific units. Failed partial replay counts are incomplete; their entire CPU is charged.',
      'Complete linear serialized/numeric bytes and physical estimator-only bytes have different boundaries; see baseline_feasibility.md.',
      'No global visibility into unrelated external processes; sandbox denied ps. This project launches one worker and serializes through the shared lock.'
    ])
assert cpu<1800 and resources['peak_rss_bytes']<resources['rss_cap_bytes']
(OUT/'resources.json').write_text(json.dumps(resources,indent=2)+'\n')
decision=dict(project='A',stage='A0-A2',status='COMPLETE',hypothesis_status='NOT_SUPPORTED',
    current_question='Does control-sensitive historical retention address a real gap beyond compact classical banks under a justified memory constraint?',
    closest_prior_art=[
      dict(source='https://proceedings.mlr.press/v139/wagenmaker21a.html',exact_overlap='Task Hessian and task-weighted information geometry',remaining_gap='Retention rather than exploration, under exact byte accounting'),
      dict(source='https://proceedings.mlr.press/v267/liu25p.html',exact_overlap='Online quadratic fitting and retained sufficient statistics',remaining_gap='Labeled recurring dynamics and actual control costs'),
      dict(source='https://arxiv.org/html/2507.21479v1',exact_overlap='Capacity-constrained retention for quadratic prediction',remaining_gap='Unknown plants, exact bytes and downstream control')],
    mathematics=dict(established='Classical ridge/RLS, LQR, performance difference and local task curvature',verified_derivations='research/mathematics.md; 18 final tests',open_proof_obligation='Finite-data geometry, imperfect-anchor terms, cumulative drift, higher-order remainder, goal family and byte feasibility'),
    strongest_baseline=dict(method='ModelBank',mean_J=9.482779909544192,mean_J_star=9.478818514031207,mean_normalized_gap=.00040221605847485874,worst_normalized_gap=.0016460121209555332,target=.05,all_return_goals_passed=36,serialized_bytes=1805,numeric_bytes=1224,limitations='Development only; known IDs, stationary regimes; snapshot is not exact cumulative information on later updates'),
    nontrivial_problem_exists='NO',nontrivial_problem_scope='Within supplied small linear contract; other deployments remain uncertain',candidate_needed='NO',
    external_development_check=dict(status='COMPLETE',source_and_version='Gymnasium 1.2.3 Pendulum-v1',finding_or_blocker='Simple local/physical estimators closely match true local-linear reference; not a nonlinear optimum; 68/800 training steps outside declared local region'),
    verification=dict(passed='18 tests; independent reconstruction of 2400 supported cost rows, 2880 pre-update records and 360 physical costs; operation replay',failures=resources['failed_process_attempts'],artifacts=['results/A2/verification.json','results/A2/logs','results/A2/integrity.json']),
    resources=resources,
    claims_supported=['Classical banks meet every fixed development target without retention loss','Task anisotropy exists; estimated geometry evidence is mixed','Dense rank-one per-regime record is larger than small model snapshot','Pinned simulator development route works'],
    claims_not_supported=['A new memory algorithm is needed in this contract','Novel finite-data retention theorem','Candidate control or compression superiority','Confirmatory effect, safety, nonlinear optimality or real-world generalization'],
    recommendation='STOP',next_single_hypothesis_and_gate='None authorized. Scientific review only; any distinct application contract needs separate approval.',
    source_and_reproduction_paths=['README.md','REPRODUCE.md','research/','src/crm/','tests/','results/A2/'],
    reporting_runs_executed=0,publication=dict(destination='https://github.com/HowardLiYH/ControlRelevantMemory',visibility='public',authorization='Explicit researcher reply'))
if (OUT/'publication.json').exists():
    decision['publication']['verification']=json.loads((OUT/'publication.json').read_text())
(ROOT/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
# Git enumerates only intended publication files, excluding local environments/caches.
names=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard','-z'],cwd=ROOT).decode().split('\0')
files={}
for name in sorted(set(names)-{'','results/A2/manifest.json'}):
    path=ROOT/name
    if path.is_file():
        data=path.read_bytes(); files[name]={'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}
(OUT/'manifest.json').write_text(json.dumps(dict(format=1,algorithm='SHA-256',scope='Publication files; excludes self, .git and ignored environments/caches',files=files),indent=2)+'\n')
print(json.dumps(dict(cpu_charged_seconds=cpu,peak_rss_bytes=resources['peak_rss_bytes'],publication_files=len(files),publication_bytes=sum(x['bytes'] for x in files.values())),indent=2))
