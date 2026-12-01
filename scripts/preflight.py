import hashlib
import json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
rows=[json.loads(x) for x in (root/'results/A2/resource_ledger.jsonl').read_text().splitlines()]
used=sum(x['cpu_seconds'] for x in rows)
profile=[x for x in rows if x['event']=='linear-profile'][-1]['cpu_seconds']
external=json.loads((root/'results/A2/profile_external.json').read_text())['projected_full_external_seconds']
# Repeat all four suites once, preserving profiling evidence without treating it as replication.
# 120 seconds for independent audit/analysis is >100 fixture runs; reserve is additional.
remaining=4*profile+external+120
bound=used+2*remaining+300
result={'cpu_charged_before_preflight':used,'measured_one_suite_seconds':profile,
    'projected_four_suite_seconds':4*profile,'projected_external_seconds':external,
    'analysis_verification_allowance_seconds':120,'projected_remaining_seconds':remaining,
    'conservative_bound_seconds':bound,'cap_seconds':1800,'passed':bound<=1800,
    'formula':'charged + 2*projected_remaining + 300',
    'profile_peak_rss_bytes':max(x.get('peak_rss_bytes',0) for x in rows),
    'profile_traced_peak_bytes':json.loads((root/'results/A2/profile-linear/run_summary.json').read_text())['traced_peak_bytes'],
    'files':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ('src','configs','protocols','tests') for p in sorted((root/folder).rglob('*')) if p.is_file() and '__pycache__' not in str(p)},
    'reporting_runs':0}
(root/'results/A2/preflight.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!='files'},indent=2))
assert result['passed']
