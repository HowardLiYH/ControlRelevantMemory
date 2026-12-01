import hashlib
import importlib.metadata as md
import json
from pathlib import Path
import platform
import numpy as np
from contextlib import redirect_stdout
import io
from crm.pendulum import source_check
root=Path(__file__).resolve().parents[1]
packages=['numpy','scipy','matplotlib','pytest','gymnasium','psutil','cloudpickle','farama-notifications','typing-extensions','iniconfig','packaging','pluggy','pygments']
versions={p:md.version(p) for p in packages}
s=io.StringIO()
with redirect_stdout(s): np.show_config()
pin=source_check()
manifest={'python':platform.python_version(),'platform':platform.platform(),'machine':platform.machine(),'packages':versions,'numpy_config':s.getvalue(),'numerical_threads':1,'simulator':pin,
    'config_sha256':hashlib.sha256((root/'configs/development.json').read_bytes()).hexdigest(),
    'protocol_sha256':hashlib.sha256((root/'protocols/A2_development.md').read_bytes()).hexdigest(),
    'contracts':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'contracts').glob('*.md')}}
(root/'results/A2/environment.json').write_text(json.dumps(manifest,indent=2))
(root/'requirements.lock').write_text('\n'.join(f'{p}=={v}' for p,v in versions.items())+'\n')
print(json.dumps({'packages':versions,'source_fixture':pin['source_fixture']},indent=2))
