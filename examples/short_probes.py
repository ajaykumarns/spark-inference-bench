"""Real short-thread probes. Keep private bodies in memory, outside reports."""
import argparse
import copy
import json
import uuid
from pathlib import Path

from sparkbench.runner import execute


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', required=True)
    p.add_argument('--long-corpus', required=True)
    p.add_argument('--short-corpus', required=True)
    p.add_argument('--background-clients', type=int, default=8)
    p.add_argument('--prompt-budget', type=int, default=120000)
    p.add_argument('--short-budget', type=int, default=30000)
    p.add_argument('--background-output', type=int, default=256)
    p.add_argument('--probe-output', type=int, default=1024)
    p.add_argument('--probe-delay', type=float, default=2)
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    profile = json.loads(Path(a.profile).read_text())
    longs = json.loads(Path(a.long_corpus).read_text())
    shorts = json.loads(Path(a.short_corpus).read_text())
    if not 1 <= a.background_clients <= min(127, len(longs)) or not shorts:
        raise ValueError('Supply enough different background histories and at least one short history')
    out = Path(a.output); out.mkdir(parents=True, exist_ok=False)
    namespace = uuid.uuid4().hex
    (out/'protocol.json').write_text(json.dumps({
        'background_clients': a.background_clients, 'probe_client': a.background_clients+1,
        'short_threads': len(shorts), 'probe_delay_s': a.probe_delay,
        'background_output_limit': a.background_output, 'probe_output_limit': a.probe_output,
        'repeats': a.repeats, 'cache_namespace': namespace,
        'private_bodies_saved': False, 'scope': 'API timing; no returned tool is executed'}, indent=2))
    def run(name, config, bodies, clients, budget, output):
        d = execute(config, [clients], config['context_tokens'], budget, output,
                    a.repeats, out/name, bodies, cache_mode='observed')
        if d.get('stopped_for_memory_or_missing_telemetry') or any(r['summary']['failures'] for r in d['rounds']):
            raise RuntimeError('A probe group failed; stop further work')
    # Prime the different long histories before testing foreground latency.
    run('long-prime', profile, longs[:a.background_clients], a.background_clients, a.prompt_budget, 64)
    for i, short in enumerate(shorts):
        alone = copy.deepcopy(short); alone['cache_salt'] = namespace+'-alone-'+str(i)
        run('short-'+str(i+1)+'-alone', profile, [alone], 1, a.short_budget, a.probe_output)
        mixed = copy.deepcopy(short); mixed['cache_salt'] = namespace+'-mixed-'+str(i)
        config = copy.deepcopy(profile); probe = str(a.background_clients+1)
        config['client_start_delays_s'] = {probe: a.probe_delay}
        config['client_output_token_limits'] = {probe: a.probe_output}
        run('short-'+str(i+1)+'-under-load', config, longs[:a.background_clients]+[mixed],
            a.background_clients+1, a.prompt_budget, a.background_output)


if __name__ == '__main__':
    main()
