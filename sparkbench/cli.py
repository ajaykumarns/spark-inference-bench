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
    run.add_argument('--prompt-tokens', type=int, default=98304)
    run.add_argument('--min-prompt-tokens', type=int, default=0, help='Reject prepared or measured inputs below this count')
    run.add_argument('--min-output-tokens', type=int, default=0, help='Reject missing or shorter generated outputs')
    run.add_argument('--synthetic-workload', choices=('numbers','code-review'), default='code-review')
    run.add_argument('--output-tokens', type=int, default=512)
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
    compare = sub.add_parser('compare', help='Build JSON, CSV, and an offline dashboard from a labeled manifest')
    compare.add_argument('--manifest', required=True)
    compare.add_argument('--output', required=True)
    dashboard = sub.add_parser('dashboard', help='Render an existing portable comparison as one HTML file')
    dashboard.add_argument('comparison')
    dashboard.add_argument('--output', required=True)
    qualify = sub.add_parser('qualify', help='Check correctness, ramp load, and repeat distinct long histories')
    qualify.add_argument('--profile', required=True)
    qualify.add_argument('--corpus', required=True)
    qualify.add_argument('--output', required=True)
    qualify.add_argument('--clients', default='1,2,4,8')
    qualify.add_argument('--prompt-tokens', type=int, default=120000)
    qualify.add_argument('--output-tokens', type=int, default=256)
    qualify.add_argument('--repeats', type=int, default=2)
    qualify.add_argument('--ramp-prompt-tokens', type=int, default=8192)
    qualify.add_argument('--ramp-output-tokens', type=int, default=128)
    qualify.add_argument('--require-cache-fit', action='store_true')
    qualify.add_argument('--require-unmodified-histories', action='store_true')
    qualify.add_argument('--allow-restart', action='store_true')
    qualify.add_argument('--cache-mode', choices=('fresh-namespace','observed'), default='fresh-namespace')
    guard = sub.add_parser('guard', help='Independent local Linux RAM guard; explicit command required')
    guard.add_argument('--stop-gib', type=float, required=True)
    guard.add_argument('--stop-command', required=True, help='JSON argv array; no shell expansion')
    guard.add_argument('--emergency-gib', type=float)
    guard.add_argument('--emergency-command', help='JSON argv array')
    guard.add_argument('--interval', type=float, default=.25)
    guard.add_argument('--duration', type=float, default=3600)
    guard.add_argument('--output', required=True)
    caches = sub.add_parser('cache')
    caches.add_argument('action', choices=('inventory', 'plan', 'apply', 'maintain'))
    caches.add_argument('--registry', required=True)
    caches.add_argument('--plan-file')
    caches.add_argument('--output')
    caches.add_argument('--apply-inactive', action='store_true', help='Allow maintain to prune only stopped owners')
    args = p.parse_args(argv)
    try:
        if args.command == 'compare':
            from .comparison import build, export_csv as comparison_csv
            from .dashboard import render
            manifest_path = Path(args.manifest)
            data = build(json.loads(manifest_path.read_text()), manifest_path.parent)
            directory = Path(args.output); directory.mkdir(parents=True, exist_ok=True)
            (directory/'comparison.json').write_text(json.dumps(data,indent=2)+'\n')
            (directory/'comparison.csv').write_text(comparison_csv(data))
            (directory/'dashboard.html').write_text(render(data))
            print(json.dumps({'directory':str(directory.resolve()),'rounds':len(data['rows'])}))
        elif args.command == 'dashboard':
            from .dashboard import render
            Path(args.output).write_text(render(json.loads(Path(args.comparison).read_text())))
            print(json.dumps({'dashboard':str(Path(args.output).resolve())}))
        elif args.command == 'qualify':
            from .qualification import qualify as run_qualification
            data = run_qualification(json.loads(Path(args.profile).read_text()),json.loads(Path(args.corpus).read_text()),
                                     args.output,[int(n) for n in args.clients.split(',')],args.prompt_tokens,
                                     args.output_tokens,args.repeats,args.ramp_prompt_tokens,args.ramp_output_tokens,
                                     args.require_cache_fit,args.require_unmodified_histories,args.allow_restart,args.cache_mode)
            print(json.dumps(data))
            return 0 if data['ok'] else 1
        elif args.command == 'guard':
            from .guard import monitor
            data = monitor(args.output,args.stop_gib,json.loads(args.stop_command),args.emergency_gib,
                           json.loads(args.emergency_command) if args.emergency_command else None,args.interval,args.duration)
            print(json.dumps(data))
        elif args.command == 'report':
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
                               args.cache_mode, args.allow_restart, args.seed, args.with_image, args.history_fit,
                               args.synthetic_workload,args.min_prompt_tokens,args.min_output_tokens)
                print(json.dumps({'results': str(Path(directory).resolve()), 'rounds': len(data['rounds'])}))
                if data.get('stopped_for_memory_or_missing_telemetry') or data.get('stopped_for_image_failure') or any(r['summary']['failures'] for r in data['rounds']):
                    return 1
    except Exception as error:
        print(json.dumps({'error': type(error).__name__, 'detail': str(error)}), file=sys.stderr)
        return 1
    return 0
