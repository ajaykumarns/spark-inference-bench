import json
import unittest
from unittest.mock import patch
from sparkbench.runner import token_counter, validate_live_runtime
from sparkbench.report import rows
from tempfile import TemporaryDirectory
from pathlib import Path

class LongProtocolTests(unittest.TestCase):
    def test_llama_counter_uses_actual_server_template_and_tokenizer(self):
        profile={'model':'bonsai','tokenizer_api':'llama.cpp','template_endpoint':'http://local/apply-template',
                 'tokenize_endpoint':'http://local/tokenize','request_options':{'chat_template_kwargs':{'enable_thinking':True}}}
        with patch('sparkbench.runner.request_json',side_effect=[{'prompt':'rendered'},{'tokens':[1,2,3]}]) as get:
            self.assertEqual(token_counter(profile,None)({'messages':[{'role':'user','content':'input'}]}),3)
        self.assertEqual(get.call_args_list[0].args[1]['chat_template_kwargs'],{'enable_thinking':True})
        self.assertEqual(get.call_args_list[1].args[1],{'content':'rendered','add_special':False})

    def test_process_profile_rejects_wrong_packing(self):
        profile={'tensor_parallel_size':1,'mtp_enabled':False,'expected_model_file':'PQ2.gguf','nodes':[{'id':'n'}]}
        state={'nodes':{'n':{'memory_bytes':{'MemAvailable':100*2**30},'processes':{'trial':{'running':True,
               'runtime':{'context':262144,'tp':1,'mtp_configured':False,'model_file':'PTQ1.gguf'}}}}}}
        with self.assertRaisesRegex(ValueError,'loaded model file'):validate_live_runtime(profile,state,262144)

    def test_csv_exposes_actual_lengths_and_unknown_cache_without_image(self):
        with TemporaryDirectory() as directory:
            data={'profile':'p','topology':'single','actual_runtime':[{'context':262144,'engine':'llama.cpp'}],
                  'context_tokens':262144,'prompt_token_budget':98304,'rounds':[{'target_clients':1,'phase':'first-pass',
                  'peak_engine_running':1,'peak_engine_waiting':0,'minimum_available_gib':{'n':80},
                  'requests':[{'usage':{'prompt_tokens':98299,'completion_tokens':512}}],
                  'summary':{'successes':1,'failures':0,'timings':{k:{'median':1,'p95':1,'count':1} for k in
                  ('first_token_s','first_visible_text_s','first_text_or_tool_s','total_s','estimated_generation_tps')},
                  'aggregate_output_tokens_per_wall_second':20,'weighted_prompt_reuse_percent':None,'completion_tokens':512}}]}
            p=Path(directory)/'r.json';p.write_text(json.dumps(data));row=rows([p])[0]
            self.assertEqual(row['actual_input_tokens_min'],98299)
            self.assertEqual(row['observed_cache_condition'],'unknown')
            self.assertIsNone(row['image_id'])
