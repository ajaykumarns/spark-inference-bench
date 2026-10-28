"""A local, allowlisted cache ledger. Model and compiler files are not pruned."""
import fnmatch
import hashlib
import json
import math
import os
import stat
import subprocess
import time
from pathlib import Path, PurePosixPath

from .node_probe import disk_inventory

PROTECTED_SUFFIXES = {'.safetensors', '.pt', '.pth', '.gguf', '.py', '.so', '.json', '.env'}
INACTIVE = {'inactive', 'failed'}


def unit_state(name):
    if not name.endswith('.service') or '/' in name or name.startswith('-'):
        raise ValueError('Invalid owner service')
    p = subprocess.run(['systemctl', 'show', name, '-p', 'LoadState', '-p', 'ActiveState'],
                       capture_output=True, text=True, timeout=10)
    values = dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    if p.returncode or values.get('LoadState') != 'loaded':
        return 'unknown'
    return values.get('ActiveState') or 'unknown'


def load_registry(path):
    path = Path(path)
    raw = path.read_bytes(); d = json.loads(raw)
    if d.get('version') != 1 or not 0 < d.get('low_watermark', .6) < d.get('high_watermark', .8) <= 1:
        raise ValueError('Invalid cache registry version or watermarks')
    for field, default, positive in [('budget_gib', 512, True), ('minimum_free_gib', 128, False), ('max_age_hours', 168, False)]:
        value = d.get(field, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or (positive and value == 0):
            raise ValueError('Invalid cache policy: '+field)
    base = Path(d['allowed_base']).expanduser().resolve(strict=True)
    ids = set(); paths = []
    for entry in d['entries']:
        root = Path(entry['path']).expanduser()
        if entry['id'] in ids or not root.is_absolute() or root.is_symlink():
            raise ValueError('Duplicate cache ID, relative path, or symlink root')
        ids.add(entry['id'])
        resolved = root.resolve(strict=True)
        if resolved == base or not resolved.is_relative_to(base) or any(x == 'models' for x in resolved.parts):
            raise ValueError('Cache root is outside the allowlist or contains model weights')
        if any(resolved.is_relative_to(p) or p.is_relative_to(resolved) for p in paths):
            raise ValueError('Overlapping cache roots would be counted twice')
        paths.append(resolved)
        if not entry.get('owner_units') or entry.get('kind') not in ('kv', 'compiler', 'packed-model'):
            raise ValueError('Every cache needs an owner and a kind')
        if entry['kind'] == 'kv' and not entry.get('file_globs'):
            raise ValueError('KV cache needs explicit data-file patterns')
        if entry.get('root_device') is not None:
            st = root.stat()
            if (st.st_dev, st.st_ino) != (entry['root_device'], entry['root_inode']):
                raise ValueError('Cache root identity changed')
    return d, hashlib.sha256(raw).hexdigest()


def inventory(registry, state=unit_state):
    rows = []
    for entry in registry['entries']:
        row = {**disk_inventory(entry['path']), 'id': entry['id'], 'kind': entry['kind']}
        row['owners'] = {u: state(u) for u in entry['owner_units']}
        row['cleanup_allowed_now'] = entry['kind'] == 'kv' and all(v in INACTIVE for v in row['owners'].values())
        row['cleanup_mode'] = entry.get('cleanup_mode', 'inactive_only')
        row['backend'] = entry.get('backend')
        row['active_backend_limit_gib'] = entry.get('active_backend_limit_gib')
        row['active_backend_eviction'] = entry.get('active_backend_eviction', 'unknown')
        rows.append(row)
    kv_bytes = sum(r['allocated_bytes'] for r in rows if r['kind'] == 'kv')
    return {'time': time.time(), 'entries': rows, 'managed_kv_allocated_bytes': kv_bytes,
            'managed_kv_budget_bytes': int(registry['budget_gib']*2**30),
            'filesystem_free_bytes': __import__('shutil').disk_usage(registry['allowed_base']).free}


def relative_safe(name):
    p = PurePosixPath(name)
    return bool(p.parts) and not p.is_absolute() and all(x not in ('..', '.', '') for x in p.parts)


def allowed_file(entry, relative):
    return (relative_safe(relative) and Path(relative).suffix.lower() not in PROTECTED_SUFFIXES
            and any(fnmatch.fnmatch(relative, pattern) or fnmatch.fnmatch(Path(relative).name, pattern)
                    for pattern in entry['file_globs']))


def file_parent(root, relative):
    if not relative_safe(relative):
        raise ValueError('Unsafe cache file path')
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(root, flags)
    try:
        for part in PurePosixPath(relative).parts[:-1]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd); fd = child
        return fd, PurePosixPath(relative).name
    except BaseException:
        os.close(fd); raise


def fingerprint(st):
    return {'device': st.st_dev, 'inode': st.st_ino, 'size': st.st_size,
            'allocated_bytes': st.st_blocks*512, 'mtime_ns': st.st_mtime_ns}


def plan(registry, digest, state=unit_state, now=None):
    now = time.time() if now is None else now
    info = inventory(registry, state)
    byid = {e['id']: e for e in registry['entries']}
    candidates = []
    for row in info['entries']:
        if not row['cleanup_allowed_now']:
            continue
        entry = byid[row['id']]; root = Path(entry['path'])
        for directory, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = [x for x in dirs if not (Path(directory)/x).is_symlink()]
            for name in files:
                p = Path(directory)/name; rel = p.relative_to(root).as_posix()
                if p.is_symlink() or not allowed_file(entry, rel):
                    continue
                try:
                    st = p.stat()
                except FileNotFoundError:
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                candidates.append({'cache_id': entry['id'], 'relative_path': rel,
                                   'last_access_ns': st.st_atime_ns, **fingerprint(st)})
    used = info['managed_kv_allocated_bytes']; budget = info['managed_kv_budget_bytes']
    low = int(budget*registry.get('low_watermark', .6))
    high = int(budget*registry.get('high_watermark', .8))
    reserve = int(registry.get('minimum_free_gib', 128)*2**30)
    need = max(used-low if used >= high else 0, reserve-info['filesystem_free_bytes'], 0)
    max_age = registry.get('max_age_hours', 168)*3600
    selected = []; freed = 0
    for row in sorted(candidates, key=lambda x: x['last_access_ns']):
        expired = now-row['last_access_ns']/1e9 >= max_age
        if expired or freed < need:
            selected.append(row); freed += row['allocated_bytes']
    return {'version': 1, 'created_at': now, 'registry_sha256': digest,
            'inventory': info, 'delete': selected, 'planned_allocated_bytes': freed,
            'unresolved_pressure_bytes': max(0, need-freed),
            'note': 'Active/unknown owners and compiler caches are never pruned.'}


def _apply_plan(registry_path, saved, state=unit_state):
    registry, digest = load_registry(registry_path)
    if digest != saved['registry_sha256'] or not 0 <= time.time()-saved['created_at'] <= 1800:
        raise ValueError('Registry changed or cleanup plan expired')
    entries = {e['id']: e for e in registry['entries']}
    def check(row, remove=False):
        entry = entries[row['cache_id']]
        if entry['kind'] != 'kv' or not allowed_file(entry, row['relative_path']):
            raise ValueError('Plan contains an unapproved file')
        if not all(state(u) in INACTIVE for u in entry['owner_units']):
            raise ValueError('Cache owner is active or unknown; no further deletion')
        fd, name = file_parent(entry['path'], row['relative_path'])
        try:
            st = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if not stat.S_ISREG(st.st_mode) or any(fingerprint(st)[k] != row[k] for k in fingerprint(st)):
                raise ValueError('Cache file changed after planning')
            if remove:
                os.unlink(name, dir_fd=fd)
        finally:
            os.close(fd)
    # Validate every candidate before the first deletion.
    for row in saved['delete']:
        check(row)
    deleted = []
    for row in saved['delete']:
        check(row, True); deleted.append(row)
    return {'deleted_files': len(deleted), 'freed_allocated_bytes': sum(r['allocated_bytes'] for r in deleted)}


def apply_plan(registry_path, saved, state=unit_state):
    import fcntl
    with Path(registry_path).open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _apply_plan(registry_path, saved, state)
