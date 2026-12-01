import json
from pathlib import Path
import time
import numpy as np
from crm.pendulum import source_check,rollout
from crm.systems import rng
from crm.identification import PackedStats
root=Path(__file__).resolve().parents[1]
pin=source_check(); t=time.process_time()
A=np.array([[1.0375,.05],[.75,1.]]); B=np.array([[.0075],[.15]])
for j in range(10): rollout(10.,A,B,int(rng(110105,9,j).integers(0,2**31)),30)
elapsed=time.process_time()-t
# Full physical pilot: 6 phases * 3 methods * 20 resets = 360 rollouts.
# Double rollout workload also covers 800 identification steps and serialization.
projected=72*elapsed+2
out=dict(source_pin=pin,ten_rollouts_cpu_seconds=elapsed,projected_full_external_seconds=projected,
         evidence='engineering runtime only; g=10 fixture, no fitted-model performance')
(root/'results/A2/profile_external.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
