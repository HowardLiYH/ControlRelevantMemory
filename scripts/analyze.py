import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from crm.analysis import describe
from crm.runner import write_csv
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results/A2'; FIG=OUT/'figures'
rows=list(csv.DictReader((OUT/'linear/raw.csv').open()))
methods=['Reset','Pooled','CtxStats','RLSBank','ModelBank','GainBank','Oracle']
summary={}; unitrows=[]; retention=[]
for method in methods:
    subset=[r for r in rows if r['method']==method]
    ret=[r for r in subset if int(r['visit'])>=3 and r['count']=='0' and r['status']=='ok']
    acq=[r for r in subset if int(r['visit'])<3 and r['count']=='200' and r['status']=='ok']
    suite_means=[]
    for seed in ('110101','110102','110103','110104'):
        rr=[r for r in ret if r['seed']==seed]
        suite_means.append(np.mean([float(r['excess']) for r in rr]))
        for phase,source in (('acquisition',acq),('return',ret)):
            for goal in (0,1,2):
                selected=[r for r in source if r['seed']==seed and int(r['goal'])==goal]
                unitrows.append(dict(seed=seed,method=method,phase=phase,goal=goal,status='ok' if selected else 'unsupported',
                    mean_J=np.mean([float(r['J']) for r in selected]) if selected else '',
                    mean_J_star=np.mean([float(r['J_star']) for r in selected]) if selected else '',
                    mean_excess=np.mean([float(r['excess']) for r in selected]) if selected else '',
                    worst_excess=max([float(r['excess']) for r in selected]) if selected else ''))
    for r in ret:
        a=next(x for x in acq if x['seed']==r['seed'] and x['regime']==r['regime'] and x['goal']==r['goal'])
        retention.append(dict(seed=r['seed'],regime=r['regime'],goal=r['goal'],method=method,
            acquisition_J=float(a['J']),return_J=float(r['J']),delta_J=float(r['J'])-float(a['J']),
            acquisition_excess=float(a['excess']),return_excess=float(r['excess'])))
    summary[method]=dict(goals=[0,1] if method=='GainBank' else [0,1,2],return_rows=len(ret),
        mean_J=float(np.mean([float(r['J']) for r in ret])),mean_J_star=float(np.mean([float(r['J_star']) for r in ret])),
        return_excess=describe([float(r['excess']) for r in ret]),suite_mean_excess=describe(suite_means),
        acquisition_excess=describe([float(r['excess']) for r in acq]),
        return_mse=float(np.mean([float(r['mse']) for r in ret])),
        max_return_minus_acquisition_J=max(x['delta_J'] for x in retention if x['method']==method),
        target_failures=sum(float(r['excess'])>.05 for r in ret),
        max_serialized_bytes=max(int(r['serialized_bytes']) for r in subset),
        max_numeric_bytes=max(int(r['numeric_bytes']) for r in subset),
        max_python_heap_bytes=max(int(r['python_heap_bytes']) for r in subset))
write_csv(OUT/'suite_summary.csv',unitrows); write_csv(OUT/'retention.csv',retention)
geo=json.loads((OUT/'linear/geometry.json').read_text()); perturb=[p for x in geo for p in x['perturbations']]
gs=dict(records=len(geo),relative_operator_error=describe([x['relative_operator_error'] for x in geo]),
    rank1_angle_degrees=describe([x['angle_rank1'][0] for x in geo]),
    rank4_max_angle_degrees=describe([max(x['angle_rank4']) for x in geo]),
    rank4_tail_fraction=describe([x['estimated_tail_rank4'] for x in geo]),
    gradient_norm=describe([x['gradient_norm'] for x in geo]),
    negative_anchor_deltas=sum(x['anchor_delta']<0 for x in perturb),perturbations=len(perturb),
    optimum_relative_quadratic_error_radius_1e4=describe([abs(x['optimum_regret']/x['oracle_quadratic']-1) for x in perturb if x['radius']==1e-4 and x['oracle_quadratic']>1e-14]))
physical=list(csv.DictReader((OUT/'pendulum/raw.csv').open())); ps={}
for method in ('LocalLS','Physics','OracleLocalLinear'):
    selected=[r for r in physical if r['method']==method and r['phase']=='return']
    ps[method]=dict(return_cost=describe([float(r['cost']) for r in selected]),mean_effort=float(np.mean([float(r['effort']) for r in selected])),
        outside_steps=sum(int(r['outside_steps']) for r in selected),saturation_steps=sum(int(r['saturation_steps']) for r in selected),
        max_serialized_bytes=max(int(r['serialized_bytes']) for r in physical if r['method']==method),
        max_numeric_bytes=max(int(r['numeric_bytes']) for r in physical if r['method']==method))
train=list(csv.DictReader((OUT/'pendulum/training.csv').open()))
result=dict(linear=summary,geometry=gs,pendulum=ps,pendulum_training=dict(transitions=len(train),outside_steps=sum(r['outside']=='True' for r in train),speed_clipped=sum(r['speed_clipped']=='True' for r in train)),
    scientific_units=4,evidence='exploratory; ranges and SD descriptive, no CI/p-values',reporting_runs=0)
result['return_subgroups']={}
for method in methods:
    result['return_subgroups'][method]={}
    for label,seeds in [('related',{'110101','110102'}),('weakly_related',{'110103','110104'})]:
        chosen=[r for r in rows if r['method']==method and r['seed'] in seeds and int(r['visit'])>=3 and r['count']=='0' and r['status']=='ok']
        result['return_subgroups'][method][label]=describe([float(r['excess']) for r in chosen])
worst_angle=max(geo,key=lambda x:max(x['angle_rank4']))
result['geometry']['worst_rank4_case']={k:worst_angle[k] for k in ('seed','regime','angle_rank4','estimated_eigenvalues','oracle_eigenvalues')}
(OUT/'summary.json').write_text(json.dumps(result,indent=2))
# All figures are generated from the saved raw observations or explicitly analytic formulas.
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})
fig,ax=plt.subplots(figsize=(6,3.6)); ax.bar(['q=100','q=1'],[.9900990099,.005],color=['#246b91','#d17b27']); ax.set_yscale('log'); ax.set_ylabel('Excess one-step cost'); ax.set_title('Analytic fixture: equal prediction error 0.01'); fig.tight_layout(); fig.savefig(FIG/'01_analytic_regret.png'); plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4)); counts=np.arange(1,101)
for label,values in [('Model bank + current stats',192*counts+360+288),('Statistics bank',360*counts+288),('Two-goal gain bank + stats',3840*counts+360+288),('Dense rank-1 d=24 (lower bound)',200*counts+192),('Dense rank-1 d=48 (lower bound)',392*counts+384)]:
    ax.plot(counts,values,label=label)
ax.set_yscale('log'); ax.set_xlabel('Number of regimes'); ax.set_ylabel('Numeric bytes; metadata excluded'); ax.set_title('Analytic storage scaling — sketches are untrained'); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG/'02_memory_scaling.png'); plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(11,4)); x=np.arange(len(methods)); width=.34
for off,phase,label in [(-width/2,'acquisition_excess','Acquisition'),(width/2,'return_excess','Return before feedback')]:
    axes[0].bar(x+off,[summary[m][phase]['mean'] for m in methods],width,label=label)
axes[0].axhline(.05,color='black',linestyle='--',label='Fixed 0.05 target'); axes[0].set_yscale('symlog',linthresh=.001); axes[0].set_ylabel('Mean normalized excess cost'); axes[0].legend(fontsize=8)
axes[1].bar(x,[summary[m]['return_mse'] for m in methods],color='#246b91'); axes[1].set_ylabel('Return squared-vector prediction error')
for ax in axes: ax.set_xticks(x,methods,rotation=35,ha='right')
fig.suptitle('Development: four suites; GainBank supports G0/G1 only'); fig.tight_layout(); fig.savefig(FIG/'03_acquisition_return.png'); plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(11,4))
for i,g in enumerate(geo):
    axes[0].plot(range(1,25),g['estimated_eigenvalues'][::-1],color='#246b91',alpha=.35,label='Data-estimated' if i==0 else None)
    axes[0].plot(range(1,25),g['oracle_eigenvalues'][::-1],color='#d17b27',alpha=.35,linestyle='--',label='Evaluator-only' if i==0 else None)
axes[0].set_yscale('symlog',linthresh=1e-6); axes[0].set_xlabel('Eigenvalue rank'); axes[0].set_ylabel('Task curvature'); axes[0].legend()
axes[1].scatter([p['plugin_quadratic'] for p in perturb],[p['anchor_delta'] for p in perturb],s=10,alpha=.5)
axes[1].set_xscale('log'); axes[1].set_yscale('symlog',linthresh=1e-6); axes[1].axhline(0,color='black',lw=.7); axes[1].set_xlabel('Plug-in quadratic increment'); axes[1].set_ylabel('Actual true-plant anchor increment')
fig.suptitle('Development geometry: curvature fidelity does not remove anchor gradient'); fig.tight_layout(); fig.savefig(FIG/'04_geometry.png'); plt.close(fig)
traj=list(csv.DictReader((OUT/'pendulum/trajectories.csv').open())); fig,axes=plt.subplots(2,2,figsize=(10,6))
for col,v in enumerate(('2','3')):
    for method in ps:
        path=[r for r in traj if r['visit']==v and r['phase']=='return' and r['method']==method and r['reset']=='0']
        axes[0,col].plot([int(r['t']) for r in path],[float(r['phi']) for r in path],label=method)
        axes[1,col].plot([int(r['t']) for r in path],[float(r['u']) for r in path],label=method)
    axes[0,col].set_title('Return, gravity '+('8' if v=='2' else '12')); axes[1,col].set_xlabel('Time step (0.05 s)')
axes[0,0].set_ylabel('Angle (rad)'); axes[1,0].set_ylabel('Torque'); axes[0,0].legend(fontsize=8)
fig.suptitle('Pendulum development: first declared reset; all resets in raw data'); fig.tight_layout(); fig.savefig(FIG/'05_pendulum.png'); plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4))
for m in methods[:-1]:
    offset={'ModelBank':(-38,10),'RLSBank':(4,24),'GainBank':(-40,10)}.get(m,(4,3))
    ax.scatter(summary[m]['max_serialized_bytes'],summary[m]['return_excess']['mean']); ax.annotate(m,(summary[m]['max_serialized_bytes'],summary[m]['return_excess']['mean']),xytext=offset,textcoords='offset points',fontsize=8)
ax.axhline(.05,linestyle='--',color='black'); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('Maximum complete serialized learner bytes'); ax.set_ylabel('Mean return normalized excess'); ax.set_title('Development memory/performance points; GainBank: two goals'); fig.tight_layout(); fig.savefig(FIG/'06_memory_performance.png'); plt.close(fig)
print(json.dumps(result,indent=2))
