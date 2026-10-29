"""Independent Linux available-RAM guard with explicit, user-supplied stop commands."""
import json
import math
import subprocess
import time
from pathlib import Path


def available_gib(meminfo='/proc/meminfo'):
    for line in Path(meminfo).read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1])*1024/2**30
    raise ValueError('MemAvailable is missing')


def monitor(output, stop_gib, stop_command, emergency_gib=None, emergency_command=None,
            interval=.25, duration=3600, read_memory=available_gib, clock=time.monotonic,
            sleep=time.sleep, run=subprocess.run):
    if not math.isfinite(stop_gib) or stop_gib<=0 or not math.isfinite(interval) or not .1<=interval<=60 or not math.isfinite(duration) or not 0<duration<=86400:
        raise ValueError('Invalid guard floor, interval, or duration')
    if not isinstance(stop_command,list) or not stop_command or not all(isinstance(v,str) and v for v in stop_command):
        raise ValueError('Supply an explicit argv stop command; shell command strings are refused')
    if emergency_gib is not None and (not math.isfinite(emergency_gib) or not 0<emergency_gib<stop_gib or not isinstance(emergency_command,list) or not emergency_command or not all(isinstance(v,str) and v for v in emergency_command)):
        raise ValueError('Emergency floor must be lower, with an explicit argv command')
    if emergency_gib is None and emergency_command is not None:
        raise ValueError('An emergency command needs an emergency floor')
    started=clock();stopped=False;emergency=False;minimum=None
    # Refuse to overwrite previous evidence. This process must run outside the model service cgroup.
    with Path(output).open('x') as handle:
        while clock()-started<duration:
            try:
                value=read_memory()
                if not math.isfinite(value) or value<0:
                    raise ValueError('Invalid memory reading')
            except Exception:
                handle.write(json.dumps({'event':'telemetry-unavailable','elapsed_s':clock()-started})+'\n');handle.flush()
                raise
            minimum=value if minimum is None else min(value,minimum)
            row={'elapsed_s':clock()-started,'available_gib':value}
            command=None
            if emergency_gib is not None and value<emergency_gib and not emergency:
                command=emergency_command;emergency=True;stopped=True;row['action']='emergency-stop'
            elif value<stop_gib and not stopped:
                command=stop_command;stopped=True;row['action']='stop'
            handle.write(json.dumps(row)+'\n');handle.flush()
            if command:
                # Never save command output or credentials in the evidence file.
                result=run(command,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=10,check=False)
                handle.write(json.dumps({'event':'command-complete','action':row['action'],'returncode':result.returncode})+'\n');handle.flush()
                if result.returncode:
                    raise RuntimeError('Guard stop command failed')
            sleep(interval)
    return {'minimum_available_gib':minimum,'stop_sent':stopped,'emergency_sent':emergency,'duration_s':clock()-started}
