import csv
import io
import json
import statistics
from pathlib import Path


def rows(paths):
    output = []
    for path in paths:
        d = json.loads(Path(path).read_text())
        runtime = d['actual_runtime'][0]
        for r in d['rounds']:
            s = r['summary']; t = s['timings']
            usage = [x.get('usage') or {} for x in r.get('requests',[])]
            inputs = [x['prompt_tokens'] for x in usage if type(x.get('prompt_tokens')) is int]
            outputs = [x['completion_tokens'] for x in usage if type(x.get('completion_tokens')) is int]
            reuse = s.get('weighted_prompt_reuse_percent')
            observed_cache = 'unknown' if reuse is None else 'cold' if reuse<=1 else 'cached' if reuse>=90 else 'partial'
            output.append({'profile': d['profile'], 'topology': d['topology'], 'image_id': runtime.get('image_id'),
                           'engine':runtime.get('engine'),'model_file':runtime.get('model_file'),
                           'observed_cache_condition':observed_cache,
                           'prompt_token_budget':d.get('prompt_token_budget'),
                           'actual_input_tokens_min':min(inputs) if inputs else None,
                           'actual_input_tokens_median':statistics.median(inputs) if inputs else None,
                           'actual_input_tokens_max':max(inputs) if inputs else None,
                           'actual_output_tokens_min':min(outputs) if outputs else None,
                           'actual_output_tokens_max':max(outputs) if outputs else None,
                           'context_tokens_requested': d['context_tokens'], 'context_tokens_actual': runtime['context'],
                           'clients': r['target_clients'], 'peak_engine_running': r['peak_engine_running'],
                           'with_image': d.get('with_image', False),
                           'image_success': (r.get('image') or {}).get('ok'),
                           'image_seconds': (r.get('image') or {}).get('seconds'),
                           'peak_engine_waiting': r['peak_engine_waiting'], 'phase': r['phase'],
                           'successes': s['successes'], 'failures': s['failures'],
                           'median_first_token_s': t['first_token_s']['median'],
                           'p95_first_token_s': t['first_token_s']['p95'],
                           'median_visible_text_s': t['first_visible_text_s']['median'],
                           'visible_text_clients': t['first_visible_text_s']['count'],
                           'median_first_text_or_tool_s': t['first_text_or_tool_s']['median'],
                           'median_total_s': t['total_s']['median'], 'p95_total_s': t['total_s']['p95'],
                           'median_generation_tps_estimate': t['estimated_generation_tps']['median'],
                           'aggregate_output_tokens_per_wall_second': s['aggregate_output_tokens_per_wall_second'],
                           'prompt_reuse_percent': s['weighted_prompt_reuse_percent'],
                           'output_tokens': s['completion_tokens'],
                           'minimum_available_gib': json.dumps(r['minimum_available_gib'], sort_keys=True)})
    return output


def export_csv(paths):
    data = rows(paths)
    if not data:
        return ''
    output = io.StringIO(); writer = csv.DictWriter(output, fieldnames=list(data[0]))
    writer.writeheader(); writer.writerows(data)
    return output.getvalue()
