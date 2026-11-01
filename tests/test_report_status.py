import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

from sparkbench.comparison import normalize_suite, export_csv
from sparkbench.metrics import summarize
from sparkbench.report import rows


def sample_run():
    request={'ok':True,'usage':{'prompt_tokens':100,'completion_tokens':10},
             'first_token_s':1,'first_visible_text_s':1,'first_text_or_tool_s':1,'total_s':2}
    return {'profile':'test','topology':'dual','context_tokens':262144,
            'actual_runtime':[{'context':262144,'image_id':'sha256:test'}],
            'stopped_for_memory_or_missing_telemetry':True,
            'rounds':[{'phase':'first-pass','target_clients':1,'requests':[request],
                       'summary':summarize([request],2),'peak_engine_running':1,
                       'peak_engine_waiting':0,'minimum_available_gib':{'node':9.5}}]}


class ReportStatusTests(unittest.TestCase):
    def test_successful_requests_do_not_hide_a_memory_stop_in_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'results.json';p.write_text(json.dumps(sample_run()))
            row=rows([p])[0]
        self.assertEqual(row['successes'],1)
        self.assertEqual(row['failures'],0)
        self.assertTrue(row['stopped_for_memory_or_missing_telemetry'])

    def test_portable_comparison_retains_stop_flags(self):
        run=sample_run()
        normalized=normalize_suite(run,{'approach_id':'tf','workload_id':'long'},'run')
        data=list(csv.DictReader(io.StringIO(export_csv({'rows':normalized}))))
        self.assertEqual(data[0]['stopped_for_memory_or_missing_telemetry'],'True')
        self.assertEqual(data[0]['stopped_for_image_failure'],'False')
