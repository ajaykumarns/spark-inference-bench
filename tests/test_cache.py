import json
import os
import tempfile
import time
import unittest
from unittest.mock import patch
from pathlib import Path
from sparkbench.cache import apply_plan, inventory, load_registry, plan, unit_state


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name); self.root = self.base/'kv'; self.root.mkdir()
        self.registry = self.base/'registry.json'
        self.data = {'version': 1, 'allowed_base': str(self.base), 'budget_gib': 1,
                     'high_watermark': .8, 'low_watermark': .6, 'max_age_hours': 1, 'minimum_free_gib': 0,
                     'entries': [{'id': 'test', 'kind': 'kv', 'path': str(self.root),
                                  'owner_units': ['engine.service'], 'file_globs': ['*.bin', '*']} ]}
        self.write()

    def write(self):
        self.registry.write_text(json.dumps(self.data))

    def old_file(self, name):
        p = self.root/name; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b'cache-data')
        os.utime(p, (time.time()-7200, time.time()-7200)); return p

    def make_plan(self, status='inactive'):
        r, digest = load_registry(self.registry)
        return plan(r, digest, lambda _: status)

    def test_plan_is_read_only(self):
        p = self.old_file('a.bin'); d = self.make_plan()
        self.assertEqual(len(d['delete']), 1); self.assertTrue(p.exists())

    def test_active_owner_prevents_deletion(self):
        p = self.old_file('a.bin'); self.assertFalse(self.make_plan('active')['delete'])
        d = self.make_plan()
        with self.assertRaises(ValueError):
            apply_plan(self.registry, d, lambda _: 'active')
        self.assertTrue(p.exists())

    def test_unknown_owner_prevents_deletion(self):
        self.old_file('a.bin'); self.assertFalse(self.make_plan('unknown')['delete'])

    def test_model_and_code_files_are_never_selected(self):
        for n in ('model.safetensors', 'model.gguf', 'weights.pt', 'config.json', 'code.py'):
            self.old_file(n)
        self.assertFalse(self.make_plan()['delete'])

    def test_symlink_tree_cannot_escape(self):
        outside = self.base/'models'; outside.mkdir(); target = outside/'weight.bin'; target.write_bytes(b'weights')
        (self.root/'link').symlink_to(outside, target_is_directory=True)
        self.assertFalse(self.make_plan()['delete']); self.assertTrue(target.exists())

    def test_changed_file_aborts_before_any_delete(self):
        a = self.old_file('a.bin'); b = self.old_file('b.bin'); d = self.make_plan(); b.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            apply_plan(self.registry, d, lambda _: 'inactive')
        self.assertTrue(a.exists()); self.assertTrue(b.exists())

    def test_changed_registry_invalidates_plan(self):
        p = self.old_file('a.bin'); d = self.make_plan(); self.data['budget_gib'] = 2; self.write()
        with self.assertRaises(ValueError):
            apply_plan(self.registry, d, lambda _: 'inactive')
        self.assertTrue(p.exists())

    def test_valid_plan_removes_only_listed_derived_data(self):
        p = self.old_file('a.bin'); keep = self.root/'recent.bin'; keep.write_bytes(b'recent')
        d = self.make_plan(); result = apply_plan(self.registry, d, lambda _: 'inactive')
        self.assertEqual(result['deleted_files'], 1); self.assertFalse(p.exists()); self.assertTrue(keep.exists())

    def test_path_traversal_in_plan_is_refused(self):
        self.old_file('a.bin'); d = self.make_plan(); d['delete'][0]['relative_path'] = '../important.bin'
        with self.assertRaises(ValueError):
            apply_plan(self.registry, d, lambda _: 'inactive')

    def test_symlink_inserted_after_plan_is_refused(self):
        p = self.old_file('a.bin'); d = self.make_plan(); p.unlink(); p.symlink_to(self.registry)
        with self.assertRaises(ValueError):
            apply_plan(self.registry, d, lambda _: 'inactive')

    def test_compiler_cache_is_inventory_only(self):
        self.old_file('compiled.bin'); self.data['entries'][0]['kind'] = 'compiler'; self.write()
        self.assertFalse(self.make_plan()['delete'])

    def test_converted_bin_model_is_inventory_only(self):
        p = self.old_file('rank0of2.bin')
        self.data['entries'][0]['kind'] = 'packed-model'; self.write()
        report = self.make_plan()
        self.assertFalse(report['delete'])
        self.assertGreater(report['inventory']['entries'][0]['allocated_bytes'], 0)
        self.assertTrue(p.exists())

    def test_overlap_is_rejected(self):
        child = self.root/'child'; child.mkdir()
        self.data['entries'].append({**self.data['entries'][0], 'id': 'child', 'path': str(child)}); self.write()
        with self.assertRaises(ValueError):
            load_registry(self.registry)

    def test_model_root_is_rejected(self):
        root = self.base/'models'; root.mkdir(); self.data['entries'][0]['path'] = str(root); self.write()
        with self.assertRaises(ValueError):
            load_registry(self.registry)

    def test_root_identity_change_is_rejected(self):
        self.data['entries'][0].update(root_device=-1, root_inode=-1); self.write()
        with self.assertRaises(ValueError):
            load_registry(self.registry)

    def test_invalid_budget_is_rejected(self):
        for value in (-1, 0, float('nan'), True):
            self.data['budget_gib'] = value; self.write()
            with self.assertRaises(ValueError):
                load_registry(self.registry)

    def test_missing_unit_is_unknown_even_if_active_state_says_inactive(self):
        result = type('Result', (), {'returncode': 0, 'stdout': 'LoadState=not-found\nActiveState=inactive\n'})()
        with patch('sparkbench.cache.subprocess.run', return_value=result):
            self.assertEqual(unit_state('missing.service'), 'unknown')

    def test_active_pressure_is_reported_without_deletion(self):
        self.old_file('a.bin'); self.data['budget_gib'] = 1/2**30; self.write()
        d = self.make_plan('active')
        self.assertFalse(d['delete']); self.assertGreater(d['unresolved_pressure_bytes'], 0)
