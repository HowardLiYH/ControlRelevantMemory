"""Pinned simulator engineering check. No nonlinear-optimality claim."""
import argparse
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import pickle
import time
import tracemalloc
import gymnasium as gym
import numpy as np
from gymnasium.envs.classic_control.pendulum import PendulumEnv
from .identification import PackedStats,inventory
from .lqr import lqr
from .systems import rng
from .runner import write_csv

ROOT=Path(__file__).resolve().parents[2]


def decode(obs):
    return np.array([np.arctan2(obs[1],obs[0]),obs[2]],dtype=float)


def wrap(x):
    return (x+np.pi)%(2*np.pi)-np.pi


class PendulumLearner:
    def __init__(self,kind):
        self.kind=kind; self.bank={}; self.dt=.05
    def update(self,r,Z,Y):
        if r not in self.bank:
            self.bank[r]=PackedStats(1,2,1e-8) if self.kind=='Physics' else PackedStats(2,3,1e-8)
        if self.kind=='Physics':
            features=np.c_[np.sin(Z[:,0]),Z[:,2]]
            self.bank[r].update(features,(Y[:,1]-Z[:,1])[:,None])
        else:
            self.bank[r].update(Z,Y)
    def model(self,r):
        t=self.bank[r].model()
        if self.kind=='LocalLS': return t[:,:2],t[:,2:]
        a,b=t[0]; dt=self.dt
        return np.array([[1+dt*a,dt],[a,1.]]),np.array([[dt*b],[b]])
    def snapshot(self): return pickle.dumps(self,protocol=5)


def source_check():
    version=importlib.metadata.version('gymnasium')
    assert version=='1.2.3'
    path=Path(inspect.getfile(PendulumEnv)); data=path.read_bytes()
    env=gym.make('Pendulum-v1',g=10.)
    obs,_=env.reset(seed=110105,options={'x_init':.12,'y_init':.15}); x=decode(obs)
    assert abs(x[0])<=.12 and abs(x[1])<=.15
    u=.3; obs,reward,_,_,_=env.step(np.array([u],dtype=np.float64)); y=decode(obs)
    omega=np.clip(x[1]+(15*np.sin(x[0])+3*u)*.05,-8,8)
    expected=np.array([wrap(x[0]+omega*.05),omega])
    np.testing.assert_allclose(y,expected,rtol=2e-6,atol=2e-6)
    np.testing.assert_allclose(-reward,x[0]**2+.1*x[1]**2+.001*u*u,rtol=2e-6,atol=2e-6)
    env.close()
    # License digest is evidence about the acquired package, not a publisher checksum.
    dist=importlib.metadata.distribution('gymnasium')
    licenses=[x for x in dist.files if str(x).endswith('LICENSE')]
    return dict(package='gymnasium',version=version,source='gymnasium/envs/classic_control/pendulum.py',
                source_sha256=hashlib.sha256(data).hexdigest(),license='MIT',
                license_sha256=hashlib.sha256(Path(dist.locate_file(licenses[0])).read_bytes()).hexdigest() if licenses else None,
                url='https://github.com/Farama-Foundation/Gymnasium/blob/v1.2.3/gymnasium/envs/classic_control/pendulum.py',
                reset_bounds='symmetric x_init/y_init',integration='clip torque; update and clip velocity; update angle',
                max_torque=2.,max_speed=8.,dt=.05,observations='float32 cos(phi),sin(phi),omega',source_fixture='PASS')


def rollout(g,A,B,seed,H):
    Q=np.diag([1.,.1]); R=np.array([[.001]])
    K=lqr(A,B,Q,R,Q,H)[0]
    env=gym.make('Pendulum-v1',g=g)
    obs,_=env.reset(seed=seed,options={'x_init':.12,'y_init':.15})
    x=decode(obs); rows=[]; cost=0.; effort=0.; outside=0; saturation=0
    for t,k in enumerate(K):
        requested=float((k@x).item()); u=float(np.clip(requested,-2,2))
        saturation+=abs(requested)>2; outside+=(abs(x[0])>.25 or abs(x[1])>1)
        obs,reward,_,_,_=env.step(np.array([u],dtype=np.float64))
        # Actual simulator reward is the primary physical cost; no model evaluator.
        cost-=reward; effort+=u*u
        rows.append(dict(t=t,phi=float(x[0]),omega=float(x[1]),u=u,cost=float(-reward)))
        x=decode(obs)
    cost+=x@Q@x; env.close()
    return dict(cost=float(cost),effort=float(effort),outside_steps=int(outside),saturation_steps=int(saturation)),rows


def main():
    p=argparse.ArgumentParser(); p.add_argument('--check-only',action='store_true'); p.add_argument('--out',required=True)
    a=p.parse_args(); out=ROOT/a.out; out.mkdir(parents=True,exist_ok=False)
    tracemalloc.start(); started=time.process_time(); pin=source_check()
    (out/'source_pin.json').write_text(json.dumps(pin,indent=2))
    if a.check_only:
        print(json.dumps(pin,indent=2)); return
    cfg=json.loads((ROOT/'configs/development.json').read_text())['pendulum']; seed=cfg['seed']
    learners={kind:PendulumLearner(kind) for kind in ('LocalLS','Physics')}
    metrics=[]; trajectories=[]; training=[]; fits=[]; arrays={}
    eval_seeds={r:[int(rng(seed,2,r,j).integers(0,2**31)) for j in range(cfg['evaluation_resets'])] for r in (0,1)}
    for visit,r in enumerate(cfg['schedule']):
        g=cfg['gravities'][r]
        def assess(phase):
            for kind in ('LocalLS','Physics','OracleLocalLinear'):
                if kind=='OracleLocalLinear':
                    aa=1.5*g*.05; bb=3*.05
                    A=np.array([[1+.05*aa,.05],[aa,1.]]); B=np.array([[.05*bb],[bb]])
                    inv=dict(serialized_bytes=0,numeric_bytes=0,python_heap_bytes=0)
                else:
                    A,B=learners[kind].model(r); inv=inventory(learners[kind])
                arrays[f'v{visit}_{phase}_{kind}_A']=A; arrays[f'v{visit}_{phase}_{kind}_B']=B
                for j,es in enumerate(eval_seeds[r]):
                    result,path=rollout(g,A,B,es,cfg['horizon'])
                    metrics.append(dict(visit=visit,regime=r,gravity=g,phase=phase,method=kind,reset=j,reset_seed=es,**result,**inv))
                    for point in path:
                        trajectories.append(dict(visit=visit,regime=r,phase=phase,method=kind,reset=j,**point))
        if visit>=2: assess('return')
        Z=[]; Y=[]; env=gym.make('Pendulum-v1',g=g)
        for segment in range(cfg['segments']):
            gen=rng(seed,1,visit,segment); rs=int(gen.integers(0,2**31))
            obs,_=env.reset(seed=rs,options={'x_init':.12,'y_init':.15}); x=decode(obs)
            for step in range(cfg['segment_length']):
                u=float(gen.uniform(-.5,.5)); obs,_,_,_,_=env.step(np.array([u],dtype=np.float64)); y=decode(obs)
                # Near-upright segment is recorded even if it leaves declared region.
                Z.append(np.r_[x,u]); Y.append(y)
                training.append(dict(visit=visit,regime=r,segment=segment,step=step,reset_seed=rs,
                    phi=float(x[0]),omega=float(x[1]),u=u,next_phi=float(y[0]),next_omega=float(y[1]),
                    outside=bool(abs(x[0])>.25 or abs(x[1])>1),speed_clipped=bool(abs(y[1])>=8)))
                x=y
        env.close(); Z=np.array(Z); Y=np.array(Y)
        arrays[f'v{visit}_Z']=Z; arrays[f'v{visit}_Y']=Y
        for kind,learner in learners.items():
            learner.update(r,Z.copy(),Y.copy())
            st=learner.bank[r]
            fits.append(dict(visit=visit,regime=r,method=kind,coefficients=st.model().tolist(),count=st.count,
                gram_eigenvalues=np.linalg.eigvalsh(st.gram()-st.beta*np.eye(st.p)).tolist(),**inventory(learner)))
        assess('acquisition')
    write_csv(out/'raw.csv',metrics); write_csv(out/'trajectories.csv',trajectories); write_csv(out/'training.csv',training)
    (out/'fits.json').write_text(json.dumps(fits,indent=2)); np.savez_compressed(out/'audit_arrays.npz',**arrays)
    peak=tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    assert peak<134217728
    summary=dict(status='COMPLETE',evidence='external development engineering check',rows=len(metrics),training_transitions=len(training),
                 inner_cpu_seconds=time.process_time()-started,traced_peak_bytes=peak,
                 reporting_runs=0,reference='true local linearization, NOT nonlinear optimal control')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
