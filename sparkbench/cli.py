import argparse
import datetime
import json
import sys
from pathlib import Path

from . import cache
from .runner import backend_key, execute
from .telemetry import snapshot
from .report import export_csv


def main(argv=None):
    p = argparse.ArgumentParser(description='Measure Spark inference and inventory managed caches.')
    sub = p.add_subparsers(dest='command', required=True)
    run = sub.add_parser('run')
    run.add_argument('--profile', required=True)
    run.add_argument('--clients', default='8', help='Comma-separated concurrent client counts, e.g. 1,2,4,8')
    run.add_argument('--context-tokens', type=int)
    run.add_argument('--prompt-tokens', type=int, default=8192)
    run.add_argument('--output-tokens', type=int, default=256)
    run.add_argument('--repeats', type=int, default=3)
    run.add_argument('--seed', type=int, default=17)
    run.add_argument('--corpus', help='External private JSON payload list. Never copied into results.')
    run.add_argument('--history-fit', choices=('recent-turns', 'prefix'), default='recent-turns',
                     help='Keep recent whole turns, or an earlier complete point in the real thread')
    run.add_argument('--cache-mode', choices=('fresh-namespace', 'observed'), default='fresh-namespace')
    run.add_argument('--allow-restart', action='store_true', help='Run explicit profile restart commands and test disk reuse')
    run.add_argument('--with-image', action='store_true', help='Run one configured safe image job with each client group')
    run.add_argument('--output')
    inspect = sub.add_parser('inspect'); inspect.add_argument('--profile', required=True)
    canary = sub.add_parser('check'); canary.add_argument('--profile', required=True)
    canary.add_argument('--output')
    report = sub.add_parser('report'); report.add_argument('results', nargs='+'); report.add_argument('--output')
    caches = sub.add_parser('cache')
    caches.add_argument('action', choices=('inventory', 'plan', 'apply', 'maintain'))
    caches.add_argument('--registry', required=True)
    caches.add_argument('--plan-file')
    caches.add_argument('--output')
    caches.add_argument('--apply-inactive', action='store_true', help='Allow maintain to prune only stopped owners')
    args = p.parse_args(argv)
    try:
        if args.command == 'report':
            rendered = export_csv(args.results)
            if args.output:
                Path(args.output).write_text(rendered)
            else:
                print(rendered, end='')
        elif args.command == 'cache':
            registry, digest = cache.load_registry(args.registry)
            if args.action == 'inventory':
                data = cache.inventory(registry)
            elif args.action == 'plan':
                data = cache.plan(registry, digest)
            elif args.action == 'maintain':
                planned = cache.plan(registry, digest)
                data = {'time': planned['created_at'], 'inventory': planned['inventory'],
                        'planned_files': len(planned['delete']),
                        'planned_allocated_bytes': planned['planned_allocated_bytes'],
                        'unresolved_pressure_bytes': planned['unresolved_pressure_bytes'],
                        'apply_enabled': args.apply_inactive}
                if args.apply_inactive:
                    data['applied'] = cache.apply_plan(args.registry, planned)
            else:
                if not args.plan_file:
                    p.error('cache apply requires --plan-file from cache plan')
                data = cache.apply_plan(args.registry, json.loads(Path(args.plan_file).read_text()))
            rendered = json.dumps(data, indent=2)+'\n'
            if args.output:
                Path(args.output).write_text(rendered)
            else:
                print(rendered, end='')
        else:
            profile = json.loads(Path(args.profile).read_text())
            if args.command == 'check':
                from .canary import check
                data = check(profile)
                rendered = json.dumps(data, indent=2)+'\n'
                if args.output:
                    Path(args.output).write_text(rendered)
                else:
                    print(rendered, end='')
                return 0 if data['passed'] else 1
            elif args.command == 'inspect':
                print(json.dumps(snapshot(profile, backend_key(profile), full=True), indent=2))
            else:
                directory = args.output or 'runs/'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
                data = execute(profile, [int(x) for x in args.clients.split(',')],
                               args.context_tokens or profile['context_tokens'], args.prompt_tokens,
                               args.output_tokens, args.repeats, directory, args.corpus,
                               args.cache_mode, args.allow_restart, args.seed, args.with_image, args.history_fit)
                print(json.dumps({'results': str(Path(directory).resolve()), 'rounds': len(data['rounds'])}))
                if data.get('stopped_for_memory_or_missing_telemetry') or data.get('stopped_for_image_failure') or any(r['summary']['failures'] for r in data['rounds']):
                    return 1
    except Exception as error:
        print(json.dumps({'error': type(error).__name__, 'detail': str(error)}), file=sys.stderr)
        return 1
    return 0
