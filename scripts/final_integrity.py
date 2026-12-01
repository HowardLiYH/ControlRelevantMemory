"""Final provenance and artifact checks; no new experiment or selection."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results/A2'
pre=json.loads((OUT/'preflight.json').read_text())
for path,digest in pre['files'].items():
    assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest,path
summary=json.loads((OUT/'linear/run_summary.json').read_text())
arrays=np.load(OUT/'linear/audit_arrays.npz')
for item in summary['tape_hashes']:
    p=f"s{item['seed']}_v{item['visit']}"
    digest=hashlib.sha256(arrays[p+'_Z'].tobytes()+arrays[p+'_Y'].tobytes()).hexdigest()
    assert digest==item['sha256']
contracts=Path('/Users/yuhaoli/Desktop/PhD 方向🧭/Option A')
mapping={'00_RESEARCH_LIFECYCLE copy.md':'00_RESEARCH_LIFECYCLE.md','01_OPTION_A_IMPLEMENTATION.md':'01_OPTION_A_IMPLEMENTATION.md','PROMPT_A.md':'PROMPT_A.md','README_START_HERE copy 2.md':'README_START_HERE.md'}
originals='not available on this machine'
if contracts.exists():
    for source,target in mapping.items(): assert (contracts/source).read_bytes()==(ROOT/'contracts'/target).read_bytes()
    originals='all four byte-identical'
for path in [ROOT/'README.md',ROOT/'REPRODUCE.md',ROOT/'decision.md',*sorted((ROOT/'research').glob('*.md'))]:
    for target in re.findall(r'\]\(([^)]+)\)',path.read_text()):
        if target.startswith(('http:','https:','#')): continue
        assert (path.parent/target.split('#')[0]).exists(),(path,target)
manifest=json.loads((OUT/'manifest.json').read_text())
# The active log/ledger will change after this process exits; final metadata refresh follows.
for path,item in manifest['files'].items():
    if path.startswith('results/A2/logs/final-integrity-'): continue
    assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==item['sha256'],path
subprocess.run([sys.executable,'scripts/compare_saved.py','results/A2','results/A2/accounting-replay-verified'],cwd=ROOT,check=True)
result=dict(status='PASS',frozen_files_verified=len(pre['files']),primary_tape_hashes_verified=len(summary['tape_hashes']),original_contracts=originals,documentation_links='PASS',manifest='PASS before final ledger/metadata refresh',scientific_programs_unchanged_since_preflight=True)
(OUT/'integrity.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
