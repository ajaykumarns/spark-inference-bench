import concurrent.futures
import datetime
import hashlib
import json
import math
import os
import subprocess
import threading
import time
import uuid
from pathlib import Path

from . import __version__
from .corpus import calibrated_synthetic, fit_private_body
from .metrics import counter_delta, family_sum, summarize
from .telemetry import Monitor, snapshot
from .transport import request_json, stream_request


def backend_key(profile):
    if profile.get('backend_key_env'):
        return os.environ.get(profile['backend_key_env'])
    if profile.get('backend_key_file'):
        for line in Path(profile['backend_key_file']).expanduser().read_text().splitlines():
            if line.startswith('VLLM_API_KEY='):
                return line.split('=', 1)[1].strip().strip('\"\'')
        raise ValueError('Backend key file has no VLLM_API_KEY entry')
    return None


def token_counter(profile, key):
    def count(body):
        payload = {k: v for k, v in body.items() if k in ('messages', 'tools', 'tool_choice')}
        if profile.get('tokenizer_api') == 'llama.cpp':
            options = profile.get('request_options',{}).get('chat_template_kwargs')
            payload['chat_template_kwargs'] = options if options is not None else {'enable_thinking':False}
            payload['add_generation_prompt'] = True
            rendered = request_json(profile['template_endpoint'],payload,key,timeout=60)
            data = request_json(profile['tokenize_endpoint'],{'content':rendered['prompt'],'add_special':False},key,timeout=60)
            return len(data['tokens'])
        payload.update(model=profile.get('tokenizer_model', profile['model'].split('/')[-1]), add_generation_prompt=True)
        data = request_json(profile['tokenize_endpoint'], payload, key, timeout=60)
        value = data.get('count')
        if value is None:
            value = len(data['tokens'])
        return value
    return count


def validate_live_runtime(profile, before, context_tokens):
    actual = []
    for node in before['nodes'].values():
        if node.get('error'):
            raise RuntimeError('A node could not be measured; no requests submitted')
        for process in node.get('processes', {}).values():
            if not process.get('running'):
                raise ValueError('The named trial process is not running')
            runtime = process['runtime']
            if profile.get('expected_model_file') and runtime.get('model_file') != profile['expected_model_file']:
                raise ValueError('The loaded model file does not match the profile')
            actual.append(runtime)
        for container in node.get('containers', {}).values():
            flags = container.get('runtime_flags', {})
            if container.get('running') and container.get('native_runtime'):
                runtime = container['native_runtime']
                if profile.get('expected_runtime_flags'):
                    raise ValueError('Use native runtime expectations for TensorFold, not vLLM flags')
                if profile.get('expected_image_id') and container['image_id'] != profile['expected_image_id']:
                    raise ValueError('Native image does not match profile')
                actual.append({**runtime,'image_id':container['image_id']})
            elif container.get('running') and flags.get('--max-model-len'):
                for flag, expected in profile.get('expected_runtime_flags',{}).items():
                    if str(flags.get(flag)) != str(expected):
                        raise ValueError('Live runtime flag does not match profile: '+flag)
                actual.append({'context': int(flags['--max-model-len']),
                               'tp': int(flags.get('--tensor-parallel-size', 1)),
                               'max_sequences': int(flags['--max-num-seqs']),
                               'image_id': container['image_id'],
                               'mtp_configured': container['speculative_config_present']})
    expected_mtp = profile.get('mtp_enabled', False)
    if type(expected_mtp) is not bool:
        raise ValueError('Profile mtp_enabled must be a boolean')
    if not actual or any(x['context'] < context_tokens or x['tp'] != profile['tensor_parallel_size'] or x['mtp_configured'] != expected_mtp for x in actual):
        raise ValueError('Live topology/context/MTP settings do not match this profile')
    native = [x for x in actual if x.get('engine') == 'tensorfold-native']
    if native and (len(native) != profile['tensor_parallel_size'] or
                   sum(x['role']=='head' for x in native)!=1 or
                   len({x['max_sequences'] for x in native}) != 1):
        raise ValueError('Incomplete or inconsistent native tensor-parallel group')
    for node in profile['nodes']:
        mem = before['nodes'][node['id']]['memory_bytes']['MemAvailable']/2**30
        if mem < node.get('minimum_available_gib', 10):
            raise RuntimeError('Available RAM is below the profile floor; no requests submitted')
    return actual


def execute(profile, clients, context_tokens, prompt_tokens, output_tokens, repeats, directory,
            corpus_path=None, cache_mode='fresh-namespace', restart=False, seed=17, with_image=False, history_fit='recent-turns',
            synthetic_workload='numbers', min_prompt_tokens=0, min_output_tokens=0):
    if not clients or any(n < 1 or n > 128 for n in clients):
        raise ValueError('Client counts must be between 1 and 128')
    delays = {int(k): float(v) for k, v in profile.get('client_start_delays_s', {}).items()}
    if any(k < 1 or k > 128 or not math.isfinite(v) or not 0 <= v <= 300 for k, v in delays.items()):
        raise ValueError('Client start delays must be finite values from 0 to 300 seconds')
    output_limits = {int(k): v for k, v in profile.get('client_output_token_limits', {}).items()}
    if any(k < 1 or k > 128 or type(v) is not int or v < 1 or v+prompt_tokens > context_tokens for k, v in output_limits.items()):
        raise ValueError('Per-client output limits must be positive integers within the context budget')
    if repeats < 1 or output_tokens < 1 or prompt_tokens+output_tokens > context_tokens:
        raise ValueError('Invalid repeats or token budget')
    if not 0 <= min_prompt_tokens <= prompt_tokens or not 0 <= min_output_tokens <= output_tokens:
        raise ValueError('Minimum token counts must fit the requested budgets')
    options = profile.get('request_options', {})
    allowed = {'temperature','top_p','top_k','min_p','presence_penalty','repeat_penalty','seed','chat_template_kwargs'}
    if not isinstance(options,dict) or set(options)-allowed:
        raise ValueError('Unsupported request_options; only sampling and template controls are allowed')
    template_options = options.get('chat_template_kwargs',{})
    if not isinstance(template_options,dict) or set(template_options)-{'enable_thinking','reasoning_effort'}:
        raise ValueError('Unsupported chat template controls')
    if 'enable_thinking' in template_options and type(template_options['enable_thinking']) is not bool:
        raise ValueError('enable_thinking must be a boolean')
    if 'reasoning_effort' in template_options and template_options['reasoning_effort'] not in ('none','minimal','low','medium','high','xhigh','max'):
        raise ValueError('Unknown reasoning effort')
    if any(type(v) not in (int,float) for k,v in options.items() if k != 'chat_template_kwargs'):
        raise ValueError('Sampling controls must be numbers')
    json.dumps(options,allow_nan=False)
    if restart and not profile.get('restart_commands'):
        raise ValueError('Disk-restore test needs explicit restart commands; no requests submitted')
    if with_image and not (profile.get('image_command') and profile.get('image_endpoint')):
        raise ValueError('Mixed test needs an explicit safe image command and endpoint')
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
    key = backend_key(profile)
    before = snapshot(profile, key, full=True)
    actual = validate_live_runtime(profile, before, context_tokens)
    count = token_counter(profile, key)
    bodies = []; corpus = []
    if corpus_path is not None:
        source = corpus_path if isinstance(corpus_path, list) else json.loads(Path(corpus_path).read_text())
        if len(source) < max(clients):
            raise ValueError('The private corpus has fewer distinct clients than requested')
        if len({json.dumps(b.get('messages'), sort_keys=True) for b in source[:max(clients)]}) != max(clients):
            raise ValueError('The private corpus repeats a conversation')
        for body in source[:max(clients)]:
            b, metadata = fit_private_body(body, prompt_tokens, count, history_fit)
            metadata['prepared_sha256'] = hashlib.sha256(json.dumps(b, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            metadata['prepared_history_sha256'] = hashlib.sha256(json.dumps(
                {'messages': b['messages'], 'tools': b.get('tools')}, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            bodies.append(b); corpus.append(metadata)
        if len({m['prepared_history_sha256'] for m in corpus}) != len(corpus):
            raise ValueError('History fitting produced repeated conversations')
    else:
        for i in range(max(clients)):
            body, metadata = calibrated_synthetic(i, prompt_tokens, seed, count, synthetic_workload)
            bodies.append(body); corpus.append(metadata)
    for body, metadata in zip(bodies,corpus):
        actual_count = metadata.get('prepared_prompt_tokens',metadata.get('prompt_tokens_before_generation'))
        if actual_count is None or actual_count < min_prompt_tokens:
            raise ValueError('Prepared input is shorter than min_prompt_tokens; no requests submitted')
        metadata['prepared_sha256'] = hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    report = {'suite_version': __version__, 'started_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'profile': profile['name'], 'topology': profile['topology'], 'target_clients': clients,
              'context_tokens': context_tokens, 'prompt_token_budget': prompt_tokens, 'output_token_limit': output_tokens,
              'repeats': repeats, 'cache_mode': cache_mode, 'actual_runtime': actual, 'before': before,
              'with_image': with_image,
              'history_fit': history_fit,
              'synthetic_workload': synthetic_workload if corpus_path is None else None,
              'minimum_prompt_tokens':min_prompt_tokens, 'minimum_output_tokens':min_output_tokens,
              'request_options':options,
              'client_start_delays_s': delays,
              'client_output_token_limits': output_limits,
              'corpus_kind': 'private-external' if corpus_path else 'deterministic-synthetic',
              'corpus_metadata': corpus, 'rounds': [], 'restart': None}
    revision = subprocess.run(['git', '-C', str(Path(__file__).resolve().parent.parent), 'rev-parse', 'HEAD'],
                              capture_output=True, text=True)
    report['suite_git_commit'] = revision.stdout.strip() if revision.returncode == 0 else None
    dirty = subprocess.run(['git','-C',str(Path(__file__).resolve().parent.parent),'status','--porcelain','--untracked-files=no'],capture_output=True,text=True)
    report['suite_worktree_dirty'] = bool(dirty.stdout.strip()) if dirty.returncode == 0 else None
    def save():
        (directory/'results.json').write_text(json.dumps(report, indent=2)+'\n')
    save()
    with Monitor(profile, key, directory/'samples.jsonl', profile.get('sample_interval_s', 2)) as monitor:
        for concurrency in clients:
            namespace = uuid.uuid4().hex
            selected = []
            for i, body in enumerate(bodies[:concurrency]):
                b = {**body, 'model': profile['model'], 'stream': True,
                     'stream_options': {'include_usage': True}, 'max_tokens': output_limits.get(i+1, output_tokens), 'temperature': 0}
                if cache_mode == 'fresh-namespace':
                    b['cache_salt'] = namespace+'-'+str(i)
                if corpus_path is None:
                    b['chat_template_kwargs'] = {'enable_thinking': False}
                b.update(options)
                selected.append(b)
            phases = ['first-pass']+['repeat-'+str(i+1) for i in range(repeats)]
            if restart:
                phases.append('after-engine-restart')
            for phase in phases:
                if monitor.unsafe.is_set():
                    report['stopped_for_memory_or_missing_telemetry'] = True; save(); return report
                if phase == 'after-engine-restart':
                    commands = profile.get('restart_commands')
                    if not commands:
                        raise ValueError('No explicit restart commands configured')
                    t = time.monotonic()
                    for command in commands:
                        subprocess.run(command, check=True, timeout=1800, stdout=subprocess.DEVNULL)
                    request_json(profile['health_endpoint'], key=key, timeout=1800)
                    report['restart'] = {'seconds': time.monotonic()-t, 'not_included_in_request_latency': True}
                baseline = snapshot(profile, key, full=False)
                barrier = threading.Barrier(concurrency+int(with_image))
                def one(i):
                    barrier.wait()
                    delay = delays.get(i+1, 0)
                    if delay:
                        time.sleep(delay)
                    submitted_at = time.time()
                    row = stream_request(profile['endpoint'], selected[i], timeout=profile.get('request_timeout_s', 900))
                    usage = row.get('usage') or {}
                    invalid = []
                    for field, minimum in [('prompt_tokens',min_prompt_tokens),('completion_tokens',min_output_tokens)]:
                        n = usage.get(field)
                        if minimum and (type(n) is not int or n < minimum):
                            invalid.append(field+' is missing or below the minimum')
                    if invalid:
                        row.update(ok=False, measurement_errors=invalid)
                    return {'client': i+1, 'submitted_at': submitted_at, 'submission_delay_s': delay,
                            'output_token_limit': selected[i]['max_tokens'], **row}
                t = time.monotonic()
                image_result = None
                def image_job():
                    request_id = str(uuid.uuid4()); barrier.wait(); started = time.monotonic()
                    env = dict(os.environ, SPARKBENCH_IMAGE_REQUEST_ID=request_id)
                    try:
                        process = subprocess.run(profile['image_command'], env=env, capture_output=True,
                                                 text=True, timeout=profile.get('image_timeout_s', 420))
                        data = json.loads(process.stdout)
                        return {'ok': process.returncode == 0 and data.get('status') == 'success' and bool(data.get('outputs')),
                                'seconds': time.monotonic()-started, 'request_id': request_id,
                                'metrics': {k: data.get(k) for k in ('model', 'size', 'seconds', 'minimum_available_gib', 'outputs', 'prompt_id')}}
                    except Exception as error:
                        cancelled = False
                        try:
                            request_json(profile['image_endpoint']+'/api/jobs/'+request_id+'/cancel', {}, timeout=5)
                            cancelled = True
                        except Exception:
                            pass
                        return {'ok': False, 'error': type(error).__name__, 'request_id': request_id,
                                'targeted_cancel_sent': cancelled, 'seconds': time.monotonic()-started}
                with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency+int(with_image)) as pool:
                    future_image = pool.submit(image_job) if with_image else None
                    rows = list(pool.map(one, range(concurrency)))
                    wall = time.monotonic()-t
                    if future_image:
                        image_result = future_image.result()
                combined_wall = time.monotonic()-t
                end = snapshot(profile, key, full=False)
                sample_rows = [s for s in monitor.samples if baseline['time'] <= s['time'] <= end['time']]
                row = {'phase': phase, 'target_clients': concurrency, 'requests': rows, 'summary': summarize(rows, wall),
                       'image': image_result, 'combined_wall_s': combined_wall,
                       'metrics_before': baseline, 'metrics_after': end,
                       'engine_counter_change': counter_delta(baseline['engine_metrics'], end['engine_metrics']),
                       'peak_engine_running': max((family_sum(s['engine_metrics'], profile.get('running_metric','vllm:num_requests_running')) for s in sample_rows), default=None),
                       'peak_engine_waiting': max((family_sum(s['engine_metrics'], profile.get('waiting_metric','vllm:num_requests_waiting')) for s in sample_rows), default=None),
                       'minimum_available_gib': {node['id']: min((s['nodes'][node['id']]['memory_bytes']['MemAvailable']/2**30
                           for s in sample_rows if 'memory_bytes' in s['nodes'].get(node['id'], {})), default=None)
                           for node in profile['nodes']}}
                report['rounds'].append(row); save()
                print(json.dumps({'phase': phase, 'clients': concurrency, 'successes': row['summary']['successes'],
                                  'median_ttft_s': row['summary']['timings']['first_token_s']['median']}), flush=True)
                if any(r.get('measurement_errors') for r in rows):
                    report['stopped_for_invalid_measurement'] = True; save(); return report
                if image_result is not None and not image_result['ok']:
                    report['stopped_for_image_failure'] = True; save(); return report
    report['after'] = snapshot(profile, key, full=True)
    report['finished_at_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    save(); return report
