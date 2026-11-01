import math
import statistics


def percentile(values, quantile):
    xs = sorted(x for x in values if x is not None)
    if not xs:
        return None
    offset = (len(xs)-1)*quantile
    lo = math.floor(offset); hi = math.ceil(offset)
    return xs[lo]+(xs[hi]-xs[lo])*(offset-lo)


def parse_prometheus(text):
    result = {}
    for line in text.splitlines():
        if not line or line.startswith('#'):
            continue
        try:
            key, number = line.rsplit(' ', 1)
            value = float(number)
            if math.isfinite(value):
                result[key] = value
        except ValueError:
            continue
    return result


def family_sum(metrics, family):
    # Exact family equality avoids counting *_by_reason a second time.
    return sum(v for k, v in metrics.items() if k.split('{')[0] == family)


def engine_requests(metrics, state):
    """Use a measured engine gauge; an absent gauge is unknown, not zero."""
    families = {'running': ('vllm:num_requests_running', 'tensorfold:requests_running'),
                'waiting': ('vllm:num_requests_waiting', 'tensorfold:requests_waiting')}
    for family in families[state]:
        values = [v for k, v in metrics.items() if k.split('{')[0] == family]
        if values:
            return sum(values)
    return None


def counter_delta(before, after):
    result = {}; resets = []
    for key, value in after.items():
        name = key.split('{')[0]
        if not name.endswith(('_total', '_sum', '_count')) or name.endswith('_created'):
            continue
        delta = value-before.get(key, 0)
        if delta < 0:
            resets.append(key)
        else:
            result[key] = delta
    return {'delta': result, 'reset_series': resets}


def summarize(rows, wall_s):
    good = [x for x in rows if x['ok']]
    fields = ('first_token_s', 'first_visible_text_s', 'first_text_or_tool_s', 'total_s',
              'estimated_generation_tps', 'estimated_time_per_output_token_s')
    timings = {}
    for field in fields:
        values = [x[field] for x in good if x.get(field) is not None]
        timings[field] = {'count': len(values), 'median': statistics.median(values) if values else None,
                          'p90': percentile(values, .90), 'p95': percentile(values, .95),
                          'max': max(values) if values else None}
    prompt = sum(x.get('usage', {}).get('prompt_tokens', 0) for x in good)
    reuse_reports = [(x.get('usage') or {}).get('prompt_tokens_details') or {} for x in good]
    reuse_complete = bool(good) and all('cached_tokens' in x for x in reuse_reports)
    cached = sum(x['cached_tokens'] for x in reuse_reports) if reuse_complete else None
    completion = sum(x.get('usage', {}).get('completion_tokens', 0) for x in good)
    return {'requests': len(rows), 'successes': len(good), 'failures': len(rows)-len(good),
            'wall_s': wall_s, 'timings': timings, 'prompt_tokens': prompt, 'completion_tokens': completion,
            'cached_prompt_tokens': cached, 'weighted_prompt_reuse_percent': 100*cached/prompt if prompt and cached is not None else None,
            'requests_reporting_cache_reuse': sum('cached_tokens' in x for x in reuse_reports),
            'aggregate_output_tokens_per_wall_second': completion/wall_s if wall_s > 0 else None,
            'percentile_warning': 'Small samples do not establish stable tail latency.' if len(good) < 100 else None}
