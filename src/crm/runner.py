"""Development runner. All truth/tapes/audit artifacts remain evaluator-side."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import tracemalloc
import numpy as np
from .systems import rng,plants,tape
from .identification import Estimator,inventory
from .lqr import lqr,evaluate,value_cost
from .diagnostics import geometry_diagnostic

ROOT=Path(__file__).resolve().parents[2]


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def run(config,seeds,out):
    out.mkdir(parents=True,exist_ok=False)
    tracemalloc.start(); t0=time.process_time()
    rows=[]; pre=[]; diag=[]; metadata=[]; arrays={}; tapehashes=[]; method_cpu={}
    n,m,H=config['n'],config['m'],config['horizon']; X0=np.eye(n); W=.01*np.eye(n); R=np.eye(m)
    goals=[np.diag(x).astype(float) for x in config['goal_diagonals']]
    for seed in seeds:
        related=seed in config['related_suites']; systems=plants(seed,related,n,m)
        learners={name:Estimator(name,n,m,H,config['beta'],goals) for name in config['methods'] if name!='Oracle'}
        validation={r:tape(A,B,rng(seed,2,r)) for r,(A,B) in enumerate(systems)}
        for r,(A,B) in enumerate(systems):
            arrays[f's{seed}_r{r}_A']=A; arrays[f's{seed}_r{r}_B']=B
            zz,yy=validation[r]; arrays[f's{seed}_r{r}_eval_Z']=zz; arrays[f's{seed}_r{r}_eval_Y']=yy
            ctr=np.concatenate([np.linalg.matrix_power(A,j)@B for j in range(n)],axis=1)
            metadata.append(dict(seed=seed,regime=r,related=related,operator_norm_A=float(np.linalg.norm(A,2)),controllability_min_singular=float(np.linalg.svd(ctr,compute_uv=False)[-1])))
        for visit,r in enumerate(config['schedule']):
            A,B=systems[r]; Z,Y=tape(A,B,rng(seed,1,visit)); evz,evy=validation[r]
            arrays[f's{seed}_v{visit}_Z']=Z; arrays[f's{seed}_v{visit}_Y']=Y
            tapehashes.append(dict(seed=seed,visit=visit,sha256=hashlib.sha256(Z.tobytes()+Y.tobytes()).hexdigest()))
            for name,e in learners.items():
                t=time.process_time(); e.start(r,config['descriptors'][r]); method_cpu[name]=method_cpu.get(name,0)+time.process_time()-t
            for count in range(0,len(Z)+1,10):
                if count in config['checkpoints']:
                    for name in config['methods']:
                        e=learners.get(name); prefix=f's{seed}_v{visit}_c{count}_{name}'
                        if e is None:
                            pred=evz@np.c_[A,B].T; inv=dict(serialized_bytes=0,numeric_bytes=0,python_heap_bytes=0)
                        else:
                            pred=e.predict(evz); inv=inventory(e); arrays[prefix+'_theta']=e.model()
                        mse=float(np.mean(np.sum((pred-evy)**2,axis=1)))
                        noiseless=float(np.mean(np.sum((pred-evz@np.c_[A,B].T)**2,axis=1)))
                        for gi,q in enumerate(goals):
                            star=lqr(A,B,q,R,q,H)[0]; js=evaluate(A,B,star,q,R,q,X0,W)[0]
                            t=time.process_time(); gains=star if e is None else e.gains(q,gi)
                            method_cpu[name]=method_cpu.get(name,0)+time.process_time()-t
                            status='unsupported_goal' if gains is None else 'ok'
                            j=excess=''
                            if gains is not None:
                                j=evaluate(A,B,gains,q,R,q,X0,W)[0]
                                np.testing.assert_allclose(j,value_cost(A,B,gains,q,R,q,X0,W),rtol=1e-9,atol=1e-10)
                                excess=(j-js)/max(js,config['normalizer_floor'])
                                if excess < -1e-9: raise ValueError('negative regret')
                                arrays[prefix+f'_g{gi}']=gains
                            rows.append(dict(seed=seed,related=related,visit=visit,regime=r,count=count,method=name,goal=gi,status=status,J=j,J_star=js,excess=excess,mse=mse,noiseless_mse=noiseless,**inv))
                    if count==200 and visit<3:
                        bank=learners['RLSBank']; stat=bank.current
                        gd=geometry_diagnostic(A,B,bank.model(),stat,goals[:2],H,X0,W,rng(seed,3,r))
                        gd.update(seed=seed,regime=r,gram_eigenvalues=np.linalg.eigvalsh(stat.gram()-stat.beta*np.eye(n+m)).tolist())
                        diag.append(gd)
                if count==len(Z): break
                zb=Z[count:count+10]; yb=Y[count:count+10]
                for name,e in learners.items():
                    t=time.process_time(); predictions=e.predict(zb.copy())
                    pre.append(dict(seed=seed,visit=visit,batch=count//10,method=name,mse=float(np.mean(np.sum((predictions-yb)**2,axis=1)))))
                    e.update(zb.copy(),yb.copy()); method_cpu[name]=method_cpu.get(name,0)+time.process_time()-t
            for e in learners.values(): e.end()
        print(f'completed development suite {seed}',flush=True)
    # Array files are evaluator-only and never passed to learners.
    np.savez_compressed(out/'audit_arrays.npz',**arrays)
    write_csv(out/'raw.csv',rows); write_csv(out/'prequential.csv',pre)
    (out/'geometry.json').write_text(json.dumps(diag,indent=2))
    (out/'generator_metadata.json').write_text(json.dumps(metadata,indent=2))
    peak=tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    if peak>config['scratch_cap_bytes']: raise MemoryError('numerical/managed scratch cap')
    summary=dict(suites=seeds,rows=len(rows),prequential_rows=len(pre),geometry_records=len(diag),
                 inner_cpu_seconds=time.process_time()-t0,method_cpu_seconds=method_cpu,
                 traced_peak_bytes=peak,tape_hashes=tapehashes,
                 evidence='exploratory development; no confidence intervals',reporting_runs=0)
    (out/'run_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!='tape_hashes'},indent=2))


def main():
    p=argparse.ArgumentParser(); p.add_argument('--profile',action='store_true'); p.add_argument('--out',required=True)
    a=p.parse_args(); config=json.loads((ROOT/'configs/development.json').read_text())
    run(config,config['suite_seeds'][:1] if a.profile else config['suite_seeds'],ROOT/a.out)

if __name__=='__main__': main()
