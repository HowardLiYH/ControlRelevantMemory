"""Serial process runner; account successful and failed work, enforce remaining cap."""
import argparse
import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--label', required=True)
    p.add_argument('--final', action='store_true')
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    command = a.command[1:] if a.command[0] == '--' else a.command
    ledger = ROOT / 'results/A2/resource_ledger.jsonl'
    with open('/private/tmp/control-research-scientific.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        used = sum(json.loads(x)['cpu_seconds'] for x in ledger.read_text().splitlines())
        available = 1800 - used - (0 if a.final else 300)
        if available < 1:
            raise SystemExit('CPU gate blocked; preserve reserve')
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
                   PYTHONPATH=str(ROOT / 'src'), MPLCONFIGDIR=str(ROOT / '.local/mpl'))
        def limits():
            resource.setrlimit(resource.RLIMIT_CPU, (math.ceil(available), math.ceil(available)))
        self0 = time.process_time()
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        wall0 = time.monotonic()
        logs = ROOT / 'results/A2/logs'
        i = 1
        while (logs / f'{a.label}-{i}.log').exists():
            i += 1
        log = logs / f'{a.label}-{i}.log'
        with log.open('w') as output:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=output,
                                    stderr=subprocess.STDOUT, preexec_fn=limits)
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
        monitor_cpu = time.process_time() - self0
        peak = after.ru_maxrss * (1 if sys.platform == 'darwin' else 1024)
        row = dict(event=a.label, attempt=i, command=command, cpu_seconds=cpu+monitor_cpu,
                   child_cpu_seconds=cpu, monitor_cpu_seconds=monitor_cpu,
                   wall_seconds=time.monotonic()-wall0, peak_rss_bytes=peak,
                   exit_code=result.returncode, log=str(log.relative_to(ROOT)),
                   utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        with ledger.open('a') as f:
            f.write(json.dumps(row)+'\n')
        print(json.dumps(row, indent=2))
        print(log.read_text()[-12000:])
        if peak > 2*1024**3:
            raise SystemExit('RSS gate failed; see preserved log')
        raise SystemExit(result.returncode)

if __name__ == '__main__':
    main()
