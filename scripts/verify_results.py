"""Independent audit: no crm imports. Reconstruct from permitted tape prefixes.

This is a second implementation by the same collaborator, not external reproduction.
"""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/A2'


def solve_lqr(A,B,Q,R,H):
    # Alternative Riccati form; production uses closed-loop quadratic expression.
    P=Q.copy(); gains=[]
    for _ in range(H):
        N=B.T@P@A; M=R+B.T@P@B
        K=-np.linalg.solve(M,N)
        P=Q+A.T@P@A+N.T@K
        gains.append(K)
    return np.array(gains[::-1])


def backward(A,B,K,Q,R,W):
    P=Q.copy(); offset=0.
    for k in K[::-1]:
        offset+=np.trace(P@W)
        F=A+B@k; P=Q+k.T@R@k+F.T@P@F
    return float(np.trace(P)+offset)


def fit(Z,Y,prior=None):
    beta=.01
    right=Z.T@Y if prior is None else Z.T@Y+beta*prior.T
    return np.linalg.solve(Z.T@Z+beta*np.eye(Z.shape[1]),right).T


def verify_linear():
    data=np.load(OUT/'linear/audit_arrays.npz')
    cfg=json.loads((ROOT/'configs/development.json').read_text())
    rows=list(csv.DictReader((OUT/'linear/raw.csv').open()))
    assert len(rows)==2520
    keys=[tuple(r[k] for k in ('seed','visit','count','method','goal')) for r in rows]
    assert len(set(keys))==len(rows)
    costs=[]; theta_errors=[]; unsupported=0; gains_checked=0
    for row in rows:
        seed,v,c,r,g=map(int,(row['seed'],row['visit'],row['count'],row['regime'],row['goal']))
        name=row['method']; prefix=f's{seed}_v{v}_c{c}_{name}'
        A=data[f's{seed}_r{r}_A']; B=data[f's{seed}_r{r}_B']; Q=np.diag(cfg['goal_diagonals'][g]); R=np.eye(2)
        if name=='Oracle': theta=np.c_[A,B]
        elif name=='ModelBank' and v>=3:
            prior=data[f's{seed}_v{v-3}_c200_ModelBank_theta']
            theta=prior if c==0 else fit(data[f's{seed}_v{v}_Z'][:c],data[f's{seed}_v{v}_Y'][:c],prior)
        else:
            if name in ('Reset','ModelBank','GainBank'): visits=[v]
            elif name in ('Pooled','CtxStats'): visits=list(range(v+1))
            elif name=='RLSBank': visits=[j for j in range(v+1) if cfg['schedule'][j]==r]
            zs=[]; ys=[]
            for j in visits:
                z=data[f's{seed}_v{j}_Z'][:c if j==v else 200]
                if name=='CtxStats': z=np.c_[z,cfg['descriptors'][cfg['schedule'][j]]*z]
                zs.append(z); ys.append(data[f's{seed}_v{j}_Y'][:c if j==v else 200])
            theta=fit(np.concatenate(zs),np.concatenate(ys))
            if name=='CtxStats': theta=theta[:,:6]+cfg['descriptors'][r]*theta[:,6:]
        if name!='Oracle':
            err=float(np.max(np.abs(data[prefix+'_theta']-theta))); theta_errors.append(err)
            np.testing.assert_allclose(data[prefix+'_theta'],theta,rtol=1e-9,atol=1e-10)
        z=data[f's{seed}_r{r}_eval_Z']; y=data[f's{seed}_r{r}_eval_Y']
        mse=float(np.mean(np.sum((z@theta.T-y)**2,axis=1)))
        np.testing.assert_allclose(mse,float(row['mse']),rtol=1e-9,atol=1e-10)
        if row['status']=='unsupported_goal':
            assert name=='GainBank' and g==2 and row['J']==''; unsupported+=1; continue
        K=data[prefix+f'_g{g}']; gains_checked+=1
        if name=='GainBank' and v>=3 and c==0:
            expected=data[f's{seed}_v{v-3}_c200_GainBank_g{g}']
        else: expected=solve_lqr(theta[:,:4],theta[:,4:],Q,R,30)
        np.testing.assert_allclose(K,expected,rtol=1e-9,atol=1e-10)
        j=backward(A,B,K,Q,R,.01*np.eye(4)); js=backward(A,B,solve_lqr(A,B,Q,R,30),Q,R,.01*np.eye(4))
        costs.append(abs(j-float(row['J'])))
        np.testing.assert_allclose([j,js,(j-js)/js],[float(row['J']),float(row['J_star']),float(row['excess'])],rtol=1e-9,atol=1e-10)
    assert unsupported==120
    # The profile is the same suite, not another statistical unit.
    profile=list(csv.DictReader((OUT/'profile-linear/raw.csv').open()))
    selected=[x for x in rows if x['seed']=='110101']
    assert profile==selected
    # Verify pre-update predictions from saved prefix fits independently.
    pre=list(csv.DictReader((OUT/'linear/prequential.csv').open()))
    assert len(pre)==2880
    for item in pre:
        seed,v,b=map(int,(item['seed'],item['visit'],item['batch'])); name=item['method']; c=b*10; r=cfg['schedule'][v]
        prior=None
        if name in ('Reset','ModelBank','GainBank'): visits=[v]
        elif name in ('Pooled','CtxStats'): visits=list(range(v+1))
        else: visits=[j for j in range(v+1) if cfg['schedule'][j]==r]
        zs=[]; ys=[]
        for j in visits:
            z=data[f's{seed}_v{j}_Z'][:c if j==v else 200]
            if name=='CtxStats': z=np.c_[z,cfg['descriptors'][cfg['schedule'][j]]*z]
            zs.append(z); ys.append(data[f's{seed}_v{j}_Y'][:c if j==v else 200])
        if name=='ModelBank' and v>=3: prior=data[f's{seed}_v{v-3}_c200_ModelBank_theta']
        theta=fit(np.concatenate(zs),np.concatenate(ys),prior)
        if name=='CtxStats': theta=theta[:,:6]+cfg['descriptors'][r]*theta[:,6:]
        z=data[f's{seed}_v{v}_Z'][c:c+10]; y=data[f's{seed}_v{v}_Y'][c:c+10]
        np.testing.assert_allclose(np.mean(np.sum((z@theta.T-y)**2,axis=1)),float(item['mse']),rtol=1e-9,atol=1e-10)
    return dict(rows=len(rows),unsupported_rows=unsupported,gain_sequences=gains_checked,preupdate_predictions=len(pre),
                max_absolute_cost_discrepancy=max(costs),max_absolute_model_discrepancy=max(theta_errors),profile_exact_reproduction=True)


def verify_physical():
    raw=list(csv.DictReader((OUT/'pendulum/raw.csv').open())); traj=list(csv.DictReader((OUT/'pendulum/trajectories.csv').open()))
    grouped={}
    for row in traj:
        key=tuple(row[k] for k in ('visit','phase','method','reset'))
        grouped.setdefault(key,[]).append(row)
    worst=0.
    for row in raw:
        key=tuple(row[k] for k in ('visit','phase','method','reset')); path=grouped[key]; assert len(path)==30
        total=0.; effort=0.; outside=0; g=float(row['gravity'])
        for point in path:
            x,w,u=map(float,(point['phi'],point['omega'],point['u']))
            expected=x*x+.1*w*w+.001*u*u
            np.testing.assert_allclose(expected,float(point['cost']),rtol=2e-6,atol=2e-6)
            total+=float(point['cost']); effort+=u*u; outside+=(abs(x)>.25 or abs(w)>1)
        # Independently propagate final recorded transition for the terminal cost.
        wf=np.clip(w+(1.5*g*np.sin(x)+3*u)*.05,-8,8); xf=(x+.05*wf+np.pi)%(2*np.pi)-np.pi
        total+=xf*xf+.1*wf*wf
        worst=max(worst,abs(total-float(row['cost'])))
        np.testing.assert_allclose([total,effort],[float(row['cost']),float(row['effort'])],rtol=2e-6,atol=2e-6)
        assert outside==int(row['outside_steps'])
    assert len(raw)==360 and len(traj)==10800
    training=list(csv.DictReader((OUT/'pendulum/training.csv').open())); assert len(training)==800
    return dict(rollouts=len(raw),trajectory_steps=len(traj),identification_transitions=len(training),max_cost_reconstruction_error=worst)


def main():
    result=dict(linear=verify_linear(),pendulum=verify_physical(),status='PASS',
                independence='separate mathematical implementation by the same collaborator; not external replication')
    (OUT/'verification.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))

if __name__=='__main__': main()
