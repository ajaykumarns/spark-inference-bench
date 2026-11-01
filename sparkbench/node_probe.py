"""Read-only Linux probe. This file can run over SSH without installation."""
import json
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SAFE_FLAGS = {'--tensor-parallel-size', '--max-model-len', '--max-num-seqs', '--max-num-batched-tokens',
              '--kv-cache-memory-bytes', '--gpu-memory-utilization', '--load-format', '--linear-backend',
              '--moe-backend', '--mamba-cache-mode', '--kv-cache-dtype', '--recurrent-checkpoint-policy',
              '--tp', '--context', '--parallel', '--rank', '--max-tokens', '--drafter'}


def runtime_identity(argv, flags, environment, structured):
    if all(k in flags for k in ('--context', '--parallel', '--tp')):
        drafter = flags.get('--drafter', 'none')
        method = ('dflash2' if drafter != 'none' else
                  'mtp' if environment.get('TF_GLM_MTP', '0') != '0' else None)
        return {'runtime_engine':'tensorfold',
                'speculative_method':None if '--no-drafts' in argv else method}
    if '--max-model-len' in flags:
        method = (structured.get('--speculative-config', {}).get('method', 'mtp')
                  if '--speculative-config' in argv else None)
        return {'runtime_engine':'vllm', 'speculative_method':method}
    return {}


def disk_inventory(path):
    root = Path(path).expanduser()
    result = {'path': str(root), 'exists': root.exists(), 'logical_bytes': 0, 'allocated_bytes': 0, 'files': 0}
    if not root.exists():
        return result
    if root.is_symlink():
        raise ValueError('Cache root is a symlink')
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [x for x in dirs if not (Path(directory)/x).is_symlink()]
        for name in files:
            p = Path(directory)/name
            if p.is_symlink():
                continue
            try:
                stat = p.stat()
            except FileNotFoundError:
                continue
            result['logical_bytes'] += stat.st_size
            result['allocated_bytes'] += stat.st_blocks*512
            result['files'] += 1
    return result


def probe(spec):
    mem = {l.split(':')[0]: int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines()
           if l.split(':')[0] in ('MemTotal', 'MemAvailable', 'MemFree', 'Cached', 'SwapFree', 'SwapTotal', 'Shmem')}
    vm = {l.split()[0]: int(l.split()[1]) for l in Path('/proc/vmstat').read_text().splitlines()
          if l.split()[0] in ('oom_kill', 'pswpin', 'pswpout')}
    d = {'time': time.time(), 'memory_bytes': mem, 'vmstat': vm,
         'memory_pressure': Path('/proc/pressure/memory').read_text(),
         'cpu_stat': Path('/proc/stat').read_text().splitlines()[0], 'load_average': list(os.getloadavg()),
         'diskstats': Path('/proc/diskstats').read_text().splitlines(), 'containers': {}, 'caches': {}}
    if spec.get('full'):
        for name in spec.get('containers', []):
            raw = subprocess.run(['sudo', '-n', 'docker', 'inspect', name], capture_output=True, text=True, timeout=10)
            if raw.returncode:
                d['containers'][name] = {'running': False}
                continue
            c = json.loads(raw.stdout)[0]; argv = c['Config'].get('Cmd') or []; flags = {}
            for i, part in enumerate(argv):
                if part in SAFE_FLAGS and i+1 < len(argv):
                    flags[part] = argv[i+1]
            structured = {}
            for flag in ('--kv-transfer-config', '--additional-config', '--compilation-config', '--speculative-config'):
                if flag in argv:
                    try:
                        value = json.loads(argv[argv.index(flag)+1])
                        if flag == '--kv-transfer-config':
                            extra = value.get('kv_connector_extra_config', {})
                            structured[flag] = {'kv_connector': value.get('kv_connector'),
                                                'spec_name': extra.get('spec_name'),
                                                'cpu_bytes_to_use': extra.get('cpu_bytes_to_use'),
                                                'block_size': extra.get('block_size'),
                                                'blocks_per_chunk': extra.get('blocks_per_chunk')}
                        elif flag == '--speculative-config':
                            structured[flag] = {k: value[k] for k in ('method', 'num_speculative_tokens', 'draft_sample_method', 'rejection_sample_method') if k in value}
                        elif flag == '--compilation-config':
                            structured[flag] = {k: value[k] for k in ('mode', 'cudagraph_mode', 'cudagraph_capture_sizes', 'max_cudagraph_capture_size') if k in value}
                        else:
                            structured[flag] = {k: value[k] for k in ('ple_table_memory', 'gdn_decode_kernel') if k in value}
                    except (ValueError, IndexError):
                        structured[flag] = {'parse_error': True}
            row = {'running': c['State']['Running'], 'started_at': c['State']['StartedAt'],
                   'image_id': c['Image'], 'restart_count': c['RestartCount'], 'runtime_flags': flags,
                   'speculative_config_present': '--speculative-config' in argv,
                   'enforce_eager': '--enforce-eager' in argv,
                   'pid': c['State']['Pid'], 'structured_runtime_options': structured}
            limits = c.get('HostConfig', {})
            row['host_limits'] = {k: limits.get(k) for k in ('Memory', 'MemorySwap', 'IpcMode', 'ShmSize')}
            allowed_env = {'PYTORCH_ALLOC_CONF', 'VLLM_SSM_CONV_STATE_LAYOUT', 'VLLM_PLE_TABLE_MEMORY',
                           'TF_GLM_KV', 'TF_GLM_DENSE', 'TF_GLM_KV_SHARD', 'TF_GLM_CACHE_GIB',
                           'TF_GLM_CACHE_ENTRIES', 'TF_GLM_MULTI_WINDOW', 'TF_GLM_MTP',
                           'TENSORFOLD_MEMORY_RESERVE_GIB'}
            row['memory_environment'] = dict(v.split('=', 1) for v in c['Config'].get('Env', [])
                                             if '=' in v and v.split('=', 1)[0] in allowed_env)
            row.update(runtime_identity(argv, flags, row['memory_environment'], structured))
            pid = c['State']['Pid']
            if pid:
                cg_lines = Path(f'/proc/{pid}/cgroup').read_text().splitlines()
                cg = next((l.split('::', 1)[1] for l in cg_lines if '::' in l), None)
                if cg:
                    root = Path('/sys/fs/cgroup')/cg.lstrip('/')
                    row['cgroup'] = {f: (root/f).read_text().strip() for f in
                                     ('memory.current', 'memory.peak', 'memory.swap.current', 'memory.events') if (root/f).exists()}
            d['containers'][name] = row
        for cache in spec.get('caches', []):
            d['caches'][cache['id']] = disk_inventory(cache['path'])
        disk_path = Path(spec.get('disk_path', str(Path.home()))).expanduser()
        d['filesystem_bytes'] = dict(zip(('total', 'used', 'free'), shutil.disk_usage(disk_path)))
        if spec.get('model_path'):
            model = Path(spec['model_path']).expanduser()
            d['model_file_fingerprints'] = {name: hashlib.sha256((model/name).read_bytes()).hexdigest()
                                            for name in ('config.json', 'model.safetensors.index.json') if (model/name).exists()}
    if spec.get('cache_metrics_url'):
        try:
            import urllib.request
            with urllib.request.urlopen(spec['cache_metrics_url'], timeout=5) as response:
                lines = response.read().decode().splitlines()
            d['cache_metrics'] = {line.rsplit(' ', 1)[0]: float(line.rsplit(' ', 1)[1])
                                  for line in lines if line and not line.startswith('#')}
        except Exception as error:
            d['cache_metrics_error'] = type(error).__name__
    try:
        p = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,temperature.gpu,power.draw,utilization.gpu',
                            '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5)
        d['gpu'] = p.stdout.strip() if p.returncode == 0 else None
    except OSError:
        d['gpu'] = None
    return d


if __name__ == '__main__':
    print(json.dumps(probe(json.load(sys.stdin))))
