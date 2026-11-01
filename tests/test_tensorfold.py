import copy
import unittest
from unittest.mock import patch

from sparkbench.comparison import cache_capacity
from sparkbench.metrics import engine_requests
from sparkbench.node_probe import runtime_identity
from sparkbench.runner import execute, token_counter, validate_live_runtime


class TensorFoldTests(unittest.TestCase):
    def setUp(self):
        self.flags = {'--context':'262144','--tp':'2','--parallel':'8','--drafter':'/models/draft'}
        self.profile = {'engine':'tensorfold','context_tokens':262144,'tensor_parallel_size':2,
                        'mtp_enabled':False,'speculative_method':'dflash2',
                        'expected_memory_environment':{'TF_GLM_KV_SHARD':'1'},
                        'nodes':[{'id':n,'minimum_available_gib':10} for n in ('head','worker')]}
        container = {'running':True,'runtime_flags':self.flags,'speculative_method':'dflash2',
                     'image_id':'sha256:test','memory_environment':{'TF_GLM_KV_SHARD':'1'}}
        self.snapshot = {'nodes':{n:{'memory_bytes':{'MemAvailable':12*2**30},
                                     'containers':{'engine':copy.deepcopy(container)}}
                                  for n in ('head','worker')}}

    def test_dflash_is_distinct_from_mtp_on_both_nodes(self):
        actual = validate_live_runtime(self.profile,self.snapshot,262144)
        self.assertEqual(len(actual),2)
        self.assertTrue(all(x['speculative_method']=='dflash2' and not x['mtp_configured'] for x in actual))
        self.assertEqual(runtime_identity([],self.flags,{},{}),
                         {'runtime_engine':'tensorfold','speculative_method':'dflash2'})

    def test_disabled_drafts_and_mtp_are_identified(self):
        self.assertIsNone(runtime_identity(['--no-drafts'],self.flags,{}, {})['speculative_method'])
        flags={**self.flags,'--drafter':'none'}
        self.assertEqual(runtime_identity([],flags,{'TF_GLM_MTP':'1'}, {})['speculative_method'],'mtp')

    def test_each_node_must_have_a_running_model(self):
        self.snapshot['nodes']['worker']['containers']['engine']['running']=False
        with self.assertRaisesRegex(ValueError,'required node'):
            validate_live_runtime(self.profile,self.snapshot,262144)

    def test_sharding_mismatch_is_refused_on_either_node(self):
        self.snapshot['nodes']['worker']['containers']['engine']['memory_environment']['TF_GLM_KV_SHARD']='0'
        with self.assertRaisesRegex(ValueError,'memory environment'):
            validate_live_runtime(self.profile,self.snapshot,262144)

    def test_wrong_draft_method_is_refused(self):
        self.profile['speculative_method']='mtp'
        with self.assertRaisesRegex(ValueError,'speculative method'):
            validate_live_runtime(self.profile,self.snapshot,262144)

    def test_unsupported_cache_salt_refuses_before_telemetry(self):
        with patch('sparkbench.runner.snapshot') as snapshot:
            with self.assertRaisesRegex(ValueError,'cache_salt'):
                execute({'supports_cache_salt':False},[8],262144,8192,256,1,'unused')
            snapshot.assert_not_called()

    def test_native_gauges_and_shared_capacity(self):
        metrics={'tensorfold:requests_running':8,'tensorfold:requests_waiting':0,
                 'tensorfold_health:pool_tokens':2912256}
        self.assertEqual(engine_requests(metrics,'running'),8)
        self.assertEqual(engine_requests(metrics,'waiting'),0)
        self.assertEqual(cache_capacity(metrics),2912256)
        self.assertIsNone(engine_requests({},'running'))

    def test_token_count_uses_generation_reasoning_options(self):
        profile={'model':'garuda/glm','tokenize_endpoint':'http://example/tokenize',
                 'request_parameters':{'reasoning_effort':'none'}}
        with patch('sparkbench.runner.request_json',return_value={'count':123}) as request:
            self.assertEqual(token_counter(profile,None)({'messages':[],
                'chat_template_kwargs':{'enable_thinking':False}}),123)
            payload=request.call_args.args[1]
            self.assertEqual(payload['reasoning_effort'],'none')
            self.assertFalse(payload['chat_template_kwargs']['enable_thinking'])
