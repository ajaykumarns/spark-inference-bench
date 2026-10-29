import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from sparkbench.guard import monitor


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.t=0.;self.calls=[]
    def sleep(self,interval):self.t+=interval
    def run_command(self,command,**kwargs):self.calls.append(command);return SimpleNamespace(returncode=0)
    def test_does_not_stop_at_twelve_when_floor_is_five(self):
        values=iter([11.,8.,5.1,4.9]);out=Path(self.tmp.name)/'guard.jsonl'
        d=monitor(out,5,['stop','engine'],interval=.25,duration=1,read_memory=lambda:next(values),clock=lambda:self.t,sleep=self.sleep,run=self.run_command)
        self.assertEqual(self.calls,[['stop','engine']]);self.assertEqual(d['minimum_available_gib'],4.9)
    def test_emergency_is_separate_and_sent_only_once(self):
        values=iter([4.9,2.9,2.8,7]);d=monitor(Path(self.tmp.name)/'g',5,['stop'],3,['kill'],duration=1,read_memory=lambda:next(values),clock=lambda:self.t,sleep=self.sleep,run=self.run_command)
        self.assertEqual(self.calls,[['stop'],['kill']]);self.assertTrue(d['emergency_sent'])
    def test_shell_command_string_is_refused(self):
        with self.assertRaises(ValueError):monitor(Path(self.tmp.name)/'g',5,'stop engine')
    def test_evidence_is_not_overwritten(self):
        p=Path(self.tmp.name)/'g';p.write_text('old')
        with self.assertRaises(FileExistsError):monitor(p,5,['stop'])
        self.assertEqual(p.read_text(),'old')

    def test_nonfinite_duration_is_refused(self):
        with self.assertRaises(ValueError):monitor(Path(self.tmp.name)/'g',5,['stop'],duration=float('nan'))

    def test_failed_stop_command_is_reported(self):
        def fail(*args,**kwargs):return SimpleNamespace(returncode=1)
        with self.assertRaisesRegex(RuntimeError,'failed'):
            monitor(Path(self.tmp.name)/'g',5,['stop'],duration=1,read_memory=lambda:4,clock=lambda:self.t,sleep=self.sleep,run=fail)
