import csv
import io
import json
from pathlib import Path


def rows(paths):
    output = []
    for path in paths:
        d = json.loads(Path(path).read_text())
        runtime = d['actual_runtime'][0]
        for r in d['rounds']:
            s = r['summary']; t = s['timings']
            output.append({'profile': d['profile'], 'topology': d['topology'], 'image_id': runtime['image_id'],
                           'stopped_for_memory_or_missing_telemetry': bool(d.get('stopped_for_memory_or_missing_telemetry')),
                           'stopped_for_image_failure': bool(d.get('stopped_for_image_failure')),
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
