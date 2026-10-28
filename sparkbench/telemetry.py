import concurrent.futures
import json
import shlex
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

from .metrics import parse_prometheus
from .node_probe import probe


def node_snapshot(node, full=False):
    spec = {**node, 'full': full}
    if node.get('local'):
        return probe(spec)
    source = Path(__file__).with_name('node_probe.py').read_text()
    p = subprocess.run(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
                        node['ssh'], 'python3 -c '+shlex.quote(source)], input=json.dumps(spec),
                       capture_output=True, text=True, timeout=30)
    if p.returncode:
        raise RuntimeError('Node probe failed: '+node['id'])
    return json.loads(p.stdout)


def snapshot(profile, key=None, full=False):
    d = {'time': time.time(), 'nodes': {}, 'engine_metrics': {}, 'cache_metrics': {}}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(profile.get('nodes', [])))) as pool:
        futures = {pool.submit(node_snapshot, n, full): n['id'] for n in profile.get('nodes', [])}
        for future, name in futures.items():
            try:
                d['nodes'][name] = future.result()
            except Exception as error:
                d['nodes'][name] = {'error': type(error).__name__}
    for group, urls in [('engine_metrics', [profile.get('metrics_endpoint')]),
                        ('cache_metrics', profile.get('cache_metrics_endpoints', []))]:
        for i, url in enumerate(urls):
            if not url:
                continue
            try:
                headers = {'Authorization': 'Bearer '+key} if key and group == 'engine_metrics' else {}
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=5) as response:
                    values = parse_prometheus(response.read().decode())
                if group == 'engine_metrics':
                    d[group] = values
                else:
                    d[group][str(i)] = values
            except Exception as error:
                d.setdefault('errors', []).append({'source': group, 'index': i, 'error': type(error).__name__})
    return d


class Monitor:
    def __init__(self, profile, key, output, interval=2):
        self.profile = profile; self.key = key; self.output = output; self.interval = interval
        self.stop = threading.Event(); self.unsafe = threading.Event(); self.samples = []
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def loop(self):
        while not self.stop.is_set():
            d = snapshot(self.profile, self.key)
            for node in self.profile.get('nodes', []):
                value = d['nodes'].get(node['id'], {}).get('memory_bytes', {}).get('MemAvailable')
                if value is None or value < node.get('minimum_available_gib', 10)*2**30:
                    self.unsafe.set()
            self.samples.append(d)
            with self.output.open('a') as handle:
                handle.write(json.dumps(d)+'\n')
            self.stop.wait(self.interval)

    def __enter__(self):
        self.thread.start(); return self

    def __exit__(self, *_):
        self.stop.set(); self.thread.join(35)
