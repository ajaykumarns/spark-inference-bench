import unittest
import json
from pathlib import Path
import tempfile
from sparkbench.runner import validate_live_runtime
from sparkbench.node_probe import gbx_effective_runtime

class TrialProcessTests(unittest.TestCase):
    def test_live_process_requires_matching_context_and_draft_mode(self):
        runtime={'engine':'gbx-lm','context':32768,'tp':1,'max_sequences':None,'mtp_configured':True}
        before={'nodes':{'spark02':{'memory_bytes':{'MemAvailable':100*2**30},
                                  'processes':{'trial':{'running':True,'runtime':runtime}}}}}
        profile={'nodes':[{'id':'spark02'}],'tensor_parallel_size':1,'mtp_enabled':True}
        self.assertEqual(validate_live_runtime(profile,before,32768),[runtime])
        with self.assertRaises(ValueError):validate_live_runtime(profile,before,65536)
        profile['mtp_enabled']=False
        with self.assertRaises(ValueError):validate_live_runtime(profile,before,32768)

    def test_stopped_trial_process_is_refused(self):
        before={'nodes':{'spark02':{'processes':{'trial':{'running':False}}}}}
        with self.assertRaises(ValueError):
            validate_live_runtime({'mtp_enabled':False},before,32768)

    def test_effective_cache_limit_overrides_command_line_request(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'model.json').write_text(json.dumps({'text_config':{'max_position_embeddings':262144}}))
            settings={'common':{},'server':{'max_kv_size':None,'quantize':True,'prefill_step_size':2048,'api_key':'do-not-export'}}
            (root/'log').write_text('A startup line\n'+json.dumps(settings))
            d=gbx_effective_runtime(root/'log',root/'model.json',32768,{'GBX_QWEN35_MTP':'on'})
            self.assertEqual(d['context'],262144)
            self.assertEqual(d['requested_kv_limit'],32768)
            self.assertIsNone(d['effective_kv_limit'])
            self.assertTrue(d['cache_quantization_configured'])
            self.assertNotIn('api_key',d)

    def test_effective_uncompressed_cache_keeps_the_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'model.json').write_text(json.dumps({'text_config':{'max_position_embeddings':262144}}))
            (root/'log').write_text(json.dumps({'common':{},'server':{'max_kv_size':32768,'quantize':False,'prefill_step_size':2048}}))
            d=gbx_effective_runtime(root/'log',root/'model.json',32768,{})
            self.assertEqual(d['effective_kv_limit'],32768)
            self.assertEqual(d['context'],32768)
            self.assertFalse(d['cache_quantization_configured'])

    def test_missing_effective_configuration_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'log').write_text('No startup configuration')
            with self.assertRaises(ValueError):gbx_effective_runtime(root/'log',root/'missing',32768,{})
