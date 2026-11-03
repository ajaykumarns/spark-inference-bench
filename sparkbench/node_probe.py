"""Read-only Linux probe. This file can run over SSH without installation."""
import json
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

def gbx_effective_runtime(log_file, model_config, requested_limit, environment):
    """Read the effective settings; gbx can override a requested cache limit."""
    with Path(log_file).open() as handle:
        text = re.sub(r'\x1b\[[0-9;]*m', '', handle.read(262144))
    match = re.search(r'\{\s*"common"\s*:', text)
    if not match:
        raise ValueError('gbx effective startup configuration is missing')
    settings = json.JSONDecoder().raw_decode(text[match.start():])[0]['server']
    model = json.loads(Path(model_config).read_text())
    declared_context = model.get('text_config', model)['max_position_embeddings']
    context = min(declared_context, settings['max_kv_size'] or declared_context)
    return {'engine':'gbx-lm','context':context,'model_declared_context':declared_context,
            'context_source':'model capacity limited by effective cache retention limit',
            'requested_kv_limit':requested_limit,'effective_kv_limit':settings['max_kv_size'],
            'cache_quantization_configured':settings['quantize'],
            'prefill_step_size':settings['prefill_step_size'],'max_sequences':None,
            'mtp_configured':environment.get('GBX_QWEN35_MTP')=='on',
            'mtp_method':'mtp-head' if environment.get('GBX_QWEN35_MTP')=='on' else None, 'tp':1}


def process_snapshot(spec):
    """Read only the explicitly named trial process and its process group."""
    identity = json.loads(Path(spec['identity_file']).read_text())
    pid = identity['pid']
    root = Path('/proc')/str(pid)
    try:
        stat = (root/'stat').read_text().rsplit(')', 1)[1].split()
        if int(stat[19]) != identity['start_ticks']:
            raise ValueError('Trial PID identity changed')
        argv = (root/'cmdline').read_bytes().decode().strip('\0').split('\0')
        if str(Path(argv[0]).resolve()) != str(Path(identity['executable']).resolve()):
            raise ValueError('Trial executable changed')
        environment = dict(x.split('=',1) for x in (root/'environ').read_bytes().decode().split('\0')
                           if x.startswith(('GBX_QWEN35_MTP=', 'GBX_TERNARY_INT8=')))
        def value(flag):
            return argv[argv.index(flag)+1]
        engine = spec['engine']
        if engine == 'llama.cpp':
            slots = int(value('-np'))
            runtime = {'engine':engine, 'context':int(value('-c'))//slots,
                       'total_context':int(value('-c')), 'max_sequences':slots,
                       'model_file':Path(value('-m')).name,
                       'mtp_configured':'--spec-type' in argv, 'mtp_method':None, 'tp':1}
        elif engine == 'gbx-lm':
            identity_path=Path(spec['identity_file'])
            label=identity_path.name.removesuffix('-identity.json')
            runtime=gbx_effective_runtime(identity_path.parent/'logs'/(label+'-server.log'),
                    Path(value('--model'))/'config.json',int(value('--max_kv_size')),environment)
        else:
            raise ValueError('Unsupported trial runtime')
        runtime.update({k:identity[k] for k in ('executable_sha256','model_sha256') if k in identity})
        group=[]
        for path in Path('/proc').glob('[0-9]*'):
            try:
                parts=(path/'stat').read_text().rsplit(')',1)[1].split()
                if int(parts[2])!=pid: continue
                status={line.split(':')[0]:line.split(':',1)[1].strip()
                        for line in (path/'status').read_text().splitlines()}
                mem={key:int(status.get(key,'0 kB').split()[0])*1024 for key in ('VmRSS','VmHWM','VmSwap')}
                try:
                    mem['Pss']=next(int(l.split()[1])*1024 for l in (path/'smaps_rollup').read_text().splitlines() if l.startswith('Pss:'))
                except (OSError,StopIteration):pass
                group.append({'pid':int(path.name), **mem})
            except (OSError,ValueError,IndexError):continue
        return {'running':True, 'pid':pid, 'start_ticks':identity['start_ticks'],
                'environment':environment, 'runtime':runtime, 'process_group':group}
    except FileNotFoundError:
        return {'running':False, 'pid':pid}

SAFE_FLAGS = {'--tensor-parallel-size', '--max-model-len', '--max-num-seqs', '--max-num-batched-tokens',
              '--kv-cache-memory-bytes', '--gpu-memory-utilization', '--load-format', '--linear-backend',
              '--moe-backend', '--mamba-cache-mode', '--kv-cache-dtype', '--recurrent-checkpoint-policy'}


def tensorfold_runtime(argv, environment):
    """Read native flags without treating them as vLLM flags."""
    def value(flag):
        return int(argv[argv.index(flag)+1])
    if not argv:
        return None
    binary = Path(argv[0]).name
    if binary == 'tensorfold-native' and len(argv)>1 and argv[1] == 'serve':
        return {'engine':'tensorfold-native','role':'head','context':value('--context'),
                'tp':int(environment.get('TF_TP_WORLD','1')),'max_sequences':value('--parallel'),
                'mtp_configured':'--no-drafts' not in argv,'mtp_method':'dspark',
                'draft_token_count':None}
    if binary == 'tf-dsv41-lanes':
        return {'engine':'tensorfold-native','role':'worker','context':value('--pool'),
                'tp':int(argv[4]),'rank':int(argv[3]),'max_sequences':value('--streams'),
                'mtp_configured':bool(value('--drafts')),'mtp_method':'dspark',
                'draft_token_count':None}
    return None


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
    d['processes'] = {p['id']:process_snapshot(p) for p in spec.get('processes', [])}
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
            environment = dict(v.split('=',1) for v in c['Config'].get('Env',[]) if '=' in v)
            row['native_runtime'] = tensorfold_runtime(argv, environment)
            limits = c.get('HostConfig', {})
            row['host_limits'] = {k: limits.get(k) for k in ('Memory', 'MemorySwap', 'IpcMode', 'ShmSize')}
            allowed_env = {'PYTORCH_ALLOC_CONF', 'VLLM_SSM_CONV_STATE_LAYOUT', 'VLLM_PLE_TABLE_MEMORY'}
            row['memory_environment'] = dict(v.split('=', 1) for v in c['Config'].get('Env', [])
                                             if '=' in v and v.split('=', 1)[0] in allowed_env)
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
