import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sparkbench.qualification import prepare,qualify


class QualificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.profile={'context_tokens':131072}
        self.bodies=[{'messages':[{'role':'user','content':'PRIVATE-'+str(i)}]} for i in range(3)]
        self.snapshot={'engine_metrics':{'vllm:cache_config_info{kv_cache_size_tokens="500"}':1}}
        self.patches=[patch('sparkbench.qualification.backend_key',return_value=None),patch('sparkbench.qualification.snapshot',return_value=self.snapshot),patch('sparkbench.qualification.validate_live_runtime',return_value=[]),patch('sparkbench.qualification.token_counter',return_value=lambda b:100),patch('sparkbench.qualification.fit_private_body',side_effect=lambda b,*_: (copy.deepcopy(b),{'prepared_prompt_tokens':100}))]
        for p in self.patches:p.start();self.addCleanup(p.stop)

    def test_capacity_fits_input_plus_all_client_outputs(self):
        bodies,proof=prepare(self.profile,self.bodies,[1,3],1000,50,True,True)
        self.assertEqual(len(bodies),3);self.assertEqual(proof['output_token_budget'],150)
        self.assertEqual(proof['prepared_input_tokens'],300);self.assertTrue(proof['fits_input_plus_output'])
        self.assertNotIn('PRIVATE',str(proof))

    def test_too_small_capacity_refuses_before_correctness_generation(self):
        with self.assertRaisesRegex(ValueError,'capacity'):
            prepare(self.profile,self.bodies,[3],1000,100,require_cache_fit=True)

    def test_require_unmodified_rejects_history_fitting(self):
        changed={'messages':[{'role':'user','content':'different'}]}
        with patch('sparkbench.qualification.fit_private_body',return_value=(changed,{'prepared_prompt_tokens':100})):
            with self.assertRaisesRegex(ValueError,'would change'):
                prepare(self.profile,self.bodies,[1],1000,10,True)

    def test_duplicate_history_with_different_salts_is_refused(self):
        bodies=[{**self.bodies[0],'cache_salt':str(i)} for i in range(3)]
        with self.assertRaisesRegex(ValueError,'different history'):
            prepare(self.profile,bodies,[3],1000,10)

    def test_failed_correctness_stops_before_ramp(self):
        with patch('sparkbench.qualification.check',return_value={'passed':False}),patch('sparkbench.qualification.execute') as execute:
            d=qualify(self.profile,self.bodies,Path(self.tmp.name)/'out',[1,3],1000,10)
        self.assertFalse(d['ok']);self.assertEqual(d['stage'],'correctness');execute.assert_not_called()

    def test_failed_ramp_stops_before_long_test(self):
        with patch('sparkbench.qualification.check',return_value={'passed':True}),patch('sparkbench.qualification.execute',return_value={'rounds':[{'target_clients':3,'summary':{'successes':0,'failures':3}}]}) as execute:
            d=qualify(self.profile,self.bodies,Path(self.tmp.name)/'out',[1,3],1000,10)
        self.assertFalse(d['ok']);self.assertEqual(execute.call_count,1)

    def test_restart_without_explicit_command_is_refused(self):
        with self.assertRaisesRegex(ValueError,'explicit'):
            qualify(self.profile,self.bodies,Path(self.tmp.name)/'out',[1],1000,10,restart=True)

    def test_qualification_requires_an_increasing_ramp(self):
        with self.assertRaisesRegex(ValueError,'start at one'):
            qualify(self.profile,self.bodies,Path(self.tmp.name)/'out',[3,1],1000,10)

    def test_complete_pipeline_records_all_requested_rounds(self):
        good={'rounds':[{'target_clients':3,'summary':{'successes':3,'failures':0}}]}
        long={'rounds':good['rounds']*3}
        with patch('sparkbench.qualification.check',return_value={'passed':True}),patch('sparkbench.qualification.execute',side_effect=[good,long]) as execute:
            d=qualify(self.profile,self.bodies,Path(self.tmp.name)/'out',[1,3],1000,10)
        self.assertTrue(d['ok']);self.assertEqual(d['rounds'],3);self.assertEqual(execute.call_count,2)
