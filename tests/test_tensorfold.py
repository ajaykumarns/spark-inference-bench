import unittest
from sparkbench.node_probe import tensorfold_runtime
from sparkbench.runner import validate_live_runtime

class TensorFoldTests(unittest.TestCase):
    def snapshot(self, worker_drafts='1'):
        head=['tensorfold-native','serve','/model','--context','262144','--parallel','4']
        worker=['tf-dsv41-lanes','/model','/cache','1','2','host','29551','/kit','--pool','262144','--streams','4','--drafts',worker_drafts]
        return {'nodes':{name:{'memory_bytes':{'MemAvailable':12*2**30},'containers':{'model':{
            'running':True,'image_id':'sha256:expected','native_runtime':tensorfold_runtime(args,{'TF_TP_WORLD':'2'})}}}
            for name,args in [('head',head),('worker',worker)]}}
    def profile(self):
        return {'tensor_parallel_size':2,'mtp_enabled':True,'expected_image_id':'sha256:expected',
                'nodes':[{'id':'head','minimum_available_gib':5},{'id':'worker','minimum_available_gib':5}]}
    def test_real_native_group_reports_four_slots_and_drafting(self):
        rows=validate_live_runtime(self.profile(),self.snapshot(),262144)
        self.assertEqual([r['max_sequences'] for r in rows],[4,4])
        self.assertTrue(all(r['mtp_configured'] for r in rows))
        self.assertTrue(all(r['draft_token_count'] is None for r in rows))
    def test_worker_drafting_mismatch_is_refused(self):
        with self.assertRaises(ValueError):validate_live_runtime(self.profile(),self.snapshot('0'),262144)
    def test_missing_worker_is_refused(self):
        state=self.snapshot();del state['nodes']['worker']
        with self.assertRaises(ValueError):validate_live_runtime(self.profile(),state,262144)
    def test_wrong_image_or_larger_context_is_refused(self):
        profile=self.profile();profile['expected_image_id']='sha256:wrong'
        with self.assertRaises(ValueError):validate_live_runtime(profile,self.snapshot(),262144)
        with self.assertRaises(ValueError):validate_live_runtime(self.profile(),self.snapshot(),524288)
    def test_other_engines_are_not_classified_as_native(self):
        self.assertIsNone(tensorfold_runtime(['vllm','serve'],{}))
