"""Normalize benchmark records for a portable comparison. Never export prompts or profiles."""
import csv
import hashlib
import io
import json
from pathlib import Path

GIB = 2**30
CONDITIONS = {'cold', 'cached', 'restored', 'initial', 'unknown'}
TIMINGS = ('first_token_s', 'first_visible_text_s', 'first_text_or_tool_s', 'total_s', 'estimated_generation_tps')
CAVEATS = [
    'First token can contain hidden reasoning. Visible text and tool calls have separate times and sample counts.',
    'Total response time excludes Hermes tool execution and UI delivery. Output lengths can differ.',
    'Repeat ranges describe separate round medians. They are not confidence intervals or pooled percentiles.',
    'Missing metrics remain unknown. A missing eviction counter does not mean zero eviction.',
    'Engine and cache counters can include other callers. Per-request times belong to the benchmark.',
    'Node-local cache tokens and evictions are not unique conversation totals. Do not add ranks together.',
    'Changing weights, runtime, cache policy, or memory budget prevents attribution to MTP or node count alone.',
    'Available RAM includes memory the OS can reclaim. It is not the same as unused RAM.',
]


def metric_sum(metrics, family, label=None):
    """Return None for an absent family. A measured zero remains zero."""
    values = [v for k, v in metrics.items() if k.split('{')[0] == family and (label is None or label in k)]
    return sum(values) if values else None


def cache_capacity(metrics):
    import re
    for key in metrics:
        if key.split('{')[0] == 'vllm:cache_config_info':
            match = re.search(r'(?:\{|,)kv_cache_size_tokens="(\d+)"', key)
            if match:
                return int(match[1])
    return None


def cache_changes(before, after):
    """LMCache counters remain separate for each node and counter family."""
    out = {}
    for node, end in after.get('nodes', {}).items():
        start = before.get('nodes', {}).get(node, {}).get('cache_metrics', {})
        changes = {}; resets = []
        for key, value in end.get('cache_metrics', {}).items():
            if key.startswith('lmcache_') and key.split('{')[0].endswith(('_total', '_count', '_sum')):
                delta = value-start.get(key, 0)
                if delta < 0:
                    resets.append(key.split('{')[0])
                else:
                    changes[key] = delta
        if changes or resets:
            # Export family totals, not label values that can contain private host names.
            out[node] = {'families': {name: metric_sum(changes, name) for name in sorted({k.split('{')[0] for k in changes})},
                         'reset_families': sorted(set(resets))}
    return out


def _safe_runtime(data):
    result = []
    for item in data.get('actual_runtime', []):
        result.append({k: item.get(k) for k in ('engine','model_file','executable_sha256','model_sha256','context', 'tp', 'max_sequences', 'image_id', 'mtp_configured')})
    for node, info in data.get('before',{}).get('nodes',{}).items():
        for container in info.get('containers',{}).values():
            if container.get('running') and '--max-model-len' in container.get('runtime_flags',{}):
                result.append({'node':node,'flags':container['runtime_flags'],
                               'structured_options':container.get('structured_runtime_options',{}),
                               'memory_environment':container.get('memory_environment',{}),
                               'container_limits':container.get('host_limits',{})})
    return result


def _disk_snapshot(data):
    result={}
    for phase in ('before','after'):
        result[phase]={}
        for node,info in data.get(phase,{}).get('nodes',{}).items():
            sizes=[c.get('allocated_bytes') for c in info.get('caches',{}).values() if c.get('allocated_bytes') is not None]
            result[phase][node]=sum(sizes)/GIB if sizes else None
    return result


def _condition(phase, overrides):
    if phase in overrides:
        value = overrides[phase]
    elif phase.startswith('repeat'):
        value = 'cached'
    elif phase == 'after-engine-restart':
        value = 'restored'
    else:
        # A first pass is not proof of a cold cache.
        value = 'initial'
    if value not in CONDITIONS:
        raise ValueError('Unknown comparison condition: '+str(value))
    return value


def normalize_suite(data, spec, run_id):
    rows = []
    for index, raw in enumerate(data['rounds']):
        summary = raw['summary']; timings = summary['timings']
        delta = raw.get('engine_counter_change', {}).get('delta', {})
        start = raw.get('metrics_before', {}); end = raw.get('metrics_after', {})
        drafted = metric_sum(delta, 'vllm:spec_decode_num_draft_tokens_total')
        accepted = metric_sum(delta, 'vllm:spec_decode_num_accepted_tokens_total')
        fs = metric_sum(delta, 'vllm:kv_offload_tiering_read_bytes_total', 'tier="1:fs"')
        failures = metric_sum(delta, 'vllm:kv_offload_tiering_promotion_allocation_failures_total')
        # Native cache counters are created lazily. Absent series still remain unknown.
        oom = {}
        for node, value in end.get('nodes', {}).items():
            a = start.get('nodes', {}).get(node, {}).get('vmstat', {}).get('oom_kill')
            b = value.get('vmstat', {}).get('oom_kill')
            oom[node] = b-a if a is not None and b is not None and b >= a else None
        metrics = {k: {x: timings.get(k, {}).get(x) for x in ('count','median','p90','p95','max')} for k in TIMINGS}
        requests = []
        for r in raw.get('requests', []):
            usage = r.get('usage') or {}
            requests.append({'client': r.get('client'), 'ok': r.get('ok'),
                             **{k:r.get(k) for k in TIMINGS},
                             'prompt_tokens': usage.get('prompt_tokens'), 'completion_tokens': usage.get('completion_tokens'),
                             'cached_prompt_tokens': (usage.get('prompt_tokens_details') or {}).get('cached_tokens'),
                             'error_type': r.get('error') if r.get('error') in ('HTTPError','TimeoutError','URLError') else None})
        inputs = [r['prompt_tokens'] for r in requests if type(r.get('prompt_tokens')) is int]
        reuse = summary.get('weighted_prompt_reuse_percent')
        observed_cache = 'unknown' if reuse is None else 'cold' if reuse<=1 else 'cached' if reuse>=90 else 'partial'
        claimed_cache = spec.get('conditions',{}).get(raw['phase'])
        if claimed_cache in ('cold','cached') and claimed_cache != observed_cache:
            raise ValueError('Claimed cache condition is not supported by measured token reuse')
        rows.append({'id': f'{run_id}:{index}', 'run_id': run_id, 'approach_id':spec['approach_id'],
                     'actual_input_tokens_min':min(inputs) if inputs else None,
                     'actual_input_tokens_max':max(inputs) if inputs else None,
                     'observed_cache_condition':observed_cache,
                     'workload_id':spec['workload_id'], 'phase':raw['phase'],
                     'condition':_condition(raw['phase'],spec.get('conditions',{})),
                     'clients':raw['target_clients'], 'successes':summary['successes'], 'failures':summary['failures'],
                     'metrics':metrics, 'prompt_tokens':summary.get('prompt_tokens'),
                     'completion_tokens':summary.get('completion_tokens'),
                     'cached_prompt_tokens':summary.get('cached_prompt_tokens'),
                     'prompt_reuse_percent':summary.get('weighted_prompt_reuse_percent'),
                     'aggregate_output_tps':summary.get('aggregate_output_tokens_per_wall_second'),
                     'minimum_available_gib':raw.get('minimum_available_gib',{}),
                     'peak_running':raw.get('peak_engine_running'), 'peak_waiting':raw.get('peak_engine_waiting'),
                     'engine_preemptions':metric_sum(delta,'vllm:num_preemptions_total'),
                     'gpu_eviction_events':metric_sum(delta,'vllm:kv_block_idle_before_evict_seconds_count'),
                     'checkpoint_eviction_events':None,
                     'filesystem_read_gib':fs/GIB if fs is not None else None,
                     'promotion_failures':failures,
                     'mtp_acceptance_percent':100*accepted/drafted if drafted and accepted is not None else None,
                     'host_oom_kill_delta':oom,'counter_reset_count':len(raw.get('engine_counter_change',{}).get('reset_series',[])),
                     'node_cache_changes':cache_changes(start,end), 'requests':requests,
                     'image':{k:(raw.get('image') or {}).get(k) for k in ('ok','seconds')},
                     'note':spec.get('note','')})
    return rows


def normalize_legacy(data, spec, run_id):
    """Import the older aggregate investigation without copying its private manifest."""
    rows = []
    for i, r in enumerate(data['rounds']):
        if r['engine'] != spec['legacy_engine']:
            continue
        mapping = {'first_token_s':('median_first_token_s','maximum_first_token_s'),
                   'first_text_or_tool_s':('median_first_text_or_tool_s','maximum_first_text_or_tool_s'),
                   'total_s':('median_complete_s','maximum_complete_s')}
        metrics = {k:{'median':None,'max':None,'count':None,'p90':None,'p95':None} for k in TIMINGS}
        for k, (med, maximum) in mapping.items():
            metrics[k].update(median=r.get(med),max=r.get(maximum))
        memory = r.get('memory_and_concurrency', {})
        rows.append({'id':f'{run_id}:{i}','run_id':run_id,'approach_id':spec['approach_id'],'workload_id':spec['workload_id'],
                     'phase':r['round'],'condition':_condition(r['round'],spec.get('conditions',{})),
                     'clients':r['clients'],'successes':r['successes'],'failures':r['clients']-r['successes'],
                     'metrics':metrics,'prompt_tokens':r.get('gateway_prompt_tokens'),'completion_tokens':None,
                     'cached_prompt_tokens':r.get('cached_tokens'),'prompt_reuse_percent':r.get('weighted_cache_reuse_percent'),
                     'aggregate_output_tps':None,'minimum_available_gib':memory.get('minimum_available_gib',spec.get('minimum_available_gib',{})),
                     'peak_running':memory.get('peak_engine_running'),'peak_waiting':memory.get('peak_engine_waiting'),
                     'engine_preemptions':None,'gpu_eviction_events':r.get('observed_gpu_block_eviction_counter'),
                     'checkpoint_eviction_events':r.get('checkpoint_cache_counter_delta',{}).get('evicted'),
                     'filesystem_read_gib':None,'promotion_failures':None,'mtp_acceptance_percent':None,
                     'host_oom_kill_delta':{},'counter_reset_count':None,'node_cache_changes':{},'legacy_node_cache':r.get('cache',{}),
                     'requests':[],'image':{},'note':spec.get('note','')})
    return rows


def build(manifest, base=Path('.')):
    """A manifest labels conditions explicitly; input files are read but never copied."""
    output = {k:manifest.get(k,default) for k,default in (
        ('title','Spark inference comparison'),('date',''),('default_workload',''),('default_condition','cached'),
        ('workloads',[]),('approaches',[]),('events',[]),('recommendations',[]))}
    output.update(schema_version=1,rows=[],runs=[],caveats=CAVEATS+manifest.get('caveats',[]))
    approaches = {x['id'] for x in output['approaches']}; workloads = {x['id'] for x in output['workloads']}
    if len(approaches)!=len(output['approaches']) or len(workloads)!=len(output['workloads']):
        raise ValueError('Approach and workload IDs must be unique')
    identities = {}; controls = {}
    for n, source in enumerate(manifest['sources']):
        if source['approach_id'] not in approaches or source['workload_id'] not in workloads:
            raise ValueError('Source references an unknown approach or workload')
        p = base/source['path']; raw = p.read_bytes(); data = json.loads(raw)
        run_id = source.get('id',f'run-{n+1}')
        if run_id in {r['id'] for r in output['runs']}:
            raise ValueError('Run IDs must be unique')
        legacy = source.get('format')=='legacy-investigation'
        rows = normalize_legacy(data,source,run_id) if legacy else normalize_suite(data,source,run_id)
        if not rows:
            raise ValueError('Source contains no matching rounds: '+p.name)
        # Compare private identity evidence in memory. Never export those hashes.
        identity = tuple(x.get('prepared_sha256') for x in data.get('corpus_metadata',[]))
        checked = None
        group = source.get('identity_group')
        if group:
            if not identity or any(not x for x in identity):
                raise ValueError('An identity group requires prepared history evidence')
            if group in identities and identities[group] != identity:
                raise ValueError('Prepared corpus differs within identity group: '+group)
            identities[group] = identity; checked = True
        control_group = source.get('controls_group')
        if control_group:
            evidence = {k:data.get(k) for k in ('context_tokens','prompt_token_budget','output_token_limit',
                        'target_clients','synthetic_workload','request_options')}
            if control_group in controls and controls[control_group] != evidence:
                raise ValueError('Request controls differ within controls group: '+control_group)
            controls[control_group] = evidence
        output['rows'].extend(rows)
        output['runs'].append({'id':run_id,'source_name':p.name,'source_file_sha256':hashlib.sha256(raw).hexdigest(),
                               'started_at_utc':data.get('started_at_utc'),'suite_git_commit':data.get('suite_git_commit'),
                               'runtime':_safe_runtime(data),'context_tokens':data.get('context_tokens'),
                               'prompt_token_budget':data.get('prompt_token_budget'),'output_token_limit':data.get('output_token_limit',source.get('output_token_limit')),
                               'history_identity_checked':checked,'startup_seconds':(data.get('restart') or {}).get('seconds'),
                               'startup_separate_from_requests':True,'registered_cache_disk_gib':_disk_snapshot(data)})
    # Reject non-finite values so the offline browser and CSV see the same numbers.
    json.dumps(output,allow_nan=False)
    return output


def export_csv(data):
    records = []
    for row in data['rows']:
        record = {k:row[k] for k in ('id','approach_id','workload_id','condition','phase','clients','successes','failures','prompt_tokens','completion_tokens','prompt_reuse_percent','aggregate_output_tps','peak_running','peak_waiting','engine_preemptions','gpu_eviction_events','checkpoint_eviction_events','filesystem_read_gib','promotion_failures','mtp_acceptance_percent')}
        record.update({k:row.get(k) for k in ('actual_input_tokens_min','actual_input_tokens_max','observed_cache_condition')})
        for name, values in row['metrics'].items():
            for stat, value in values.items():record[name+'_'+stat]=value
        record['minimum_available_gib'] = json.dumps(row['minimum_available_gib'],sort_keys=True)
        records.append(record)
    stream=io.StringIO()
    if records:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator='\n');writer.writeheader();writer.writerows(records)
    return stream.getvalue()
