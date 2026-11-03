import json
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from sparkbench.runner import execute


class HttpSuiteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name); self.active = 0; self.peak = 0; self.seen = set(); self.lock = threading.Lock(); self.received_limits = []
        case = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass
            def do_GET(self):
                self.send_response(200); self.send_header('Content-Length', '0'); self.end_headers()
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if self.path == '/tokenize':
                    payload = json.dumps({'count': sum(len(m.get('content', '').split())+1 for m in body['messages'])}).encode()
                    self.send_response(200); self.send_header('Content-Length', str(len(payload))); self.end_headers(); self.wfile.write(payload)
                    return
                with case.lock:
                    case.received_limits.append(body['max_tokens'])
                    case.active += 1; case.peak = max(case.peak, case.active)
                    key = (body.get('cache_salt'), json.dumps(body['messages'], sort_keys=True))
                    cached = key in case.seen; case.seen.add(key)
                self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.end_headers()
                time.sleep(.12)
                self.wfile.write(b'data: {"choices":[{"delta":{"reasoning_content":"PRIVATE-RESPONSE"}}]}\n\n'); self.wfile.flush()
                time.sleep(.04)
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"PRIVATE-ANSWER"},"finish_reason":"stop"}]}\n\n')
                usage = {'prompt_tokens': 32, 'completion_tokens': 10, 'prompt_tokens_details': {'cached_tokens': 32 if cached else 0}}
                self.wfile.write(('data: '+json.dumps({'usage': usage})+'\n\ndata: [DONE]\n\n').encode()); self.wfile.flush()
                with case.lock:
                    case.active -= 1
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.addCleanup(server.server_close); self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = 'http://127.0.0.1:'+str(server.server_port)
        self.profile = {'name': 'test', 'topology': 'single', 'tensor_parallel_size': 1, 'model': 'test',
                        'context_tokens': 4096, 'endpoint': base+'/chat', 'tokenize_endpoint': base+'/tokenize',
                        'sample_interval_s': .01, 'nodes': [{'id': 'node', 'minimum_available_gib': 0}]}
        def snapshot(*_, **__):
            return {'time': time.time(), 'nodes': {'node': {'memory_bytes': {'MemAvailable': 2**30},
                     'containers': {'engine': {'running': True, 'runtime_flags': {'--max-model-len': '4096',
                     '--tensor-parallel-size': '1', '--max-num-seqs': '3'}, 'image_id': 'sha256:test',
                     'speculative_config_present': False}}}},
                     'engine_metrics': {'vllm:num_requests_running': self.active, 'vllm:num_requests_waiting': 0}, 'cache_metrics': {}}
        self.p1 = patch('sparkbench.runner.snapshot', snapshot); self.p2 = patch('sparkbench.telemetry.snapshot', snapshot)
        self.p1.start(); self.p2.start(); self.addCleanup(self.p1.stop); self.addCleanup(self.p2.stop)

    def test_real_http_clients_overlap_and_cache_reuse_is_measured(self):
        d = execute(self.profile, [3], 4096, 64, 32, 1, self.root/'run')
        self.assertEqual(self.peak, 3)
        self.assertEqual([r['summary']['successes'] for r in d['rounds']], [3, 3])
        self.assertEqual(d['rounds'][0]['summary']['weighted_prompt_reuse_percent'], 0)
        self.assertEqual(d['rounds'][1]['summary']['weighted_prompt_reuse_percent'], 100)
        self.assertEqual(d['rounds'][0]['peak_engine_running'], 3)
        text = (self.root/'run/results.json').read_text()
        self.assertNotIn('PRIVATE-RESPONSE', text); self.assertNotIn('PRIVATE-ANSWER', text)
        self.assertTrue((self.root/'run/samples.jsonl').is_file())

    def test_private_corpus_is_not_saved(self):
        corpus = [{'messages': [{'role': 'user', 'content': 'PRIVATE-PROMPT-'+str(i)}]} for i in range(3)]
        p = self.root/'private.json'; p.write_text(json.dumps(corpus))
        execute(self.profile, [3], 4096, 64, 32, 1, self.root/'run', p)
        self.assertNotIn('PRIVATE-PROMPT', (self.root/'run/results.json').read_text())

    def test_short_private_input_is_rejected_before_generation(self):
        with self.assertRaisesRegex(ValueError,'shorter'):
            execute(self.profile,[1],4096,100,32,1,self.root/'short',
                    [{'messages':[{'role':'user','content':'tiny'}]}],min_prompt_tokens=90)
        self.assertEqual(self.peak,0)

    def test_actual_usage_must_meet_input_and_output_floors(self):
        d=execute(self.profile,[1],4096,64,32,1,self.root/'invalid',min_prompt_tokens=60,min_output_tokens=20)
        self.assertTrue(d['stopped_for_invalid_measurement'])
        self.assertEqual(len(d['rounds']),1)
        self.assertEqual(d['rounds'][0]['summary']['failures'],1)
        self.assertEqual(len(d['rounds'][0]['requests'][0]['measurement_errors']),2)

    def test_synthetic_identity_and_sampling_options_are_saved(self):
        self.profile['request_options']={'temperature':1,'top_p':.95,'chat_template_kwargs':{'enable_thinking':True}}
        d=execute(self.profile,[1],4096,200,32,1,self.root/'code',synthetic_workload='code-review')
        self.assertEqual(len(d['corpus_metadata'][0]['prepared_sha256']),64)
        self.assertEqual(d['request_options']['temperature'],1)
        self.assertNotIn('def validate_record_',json.dumps(d))

    def test_sampling_options_cannot_override_input_or_token_limit(self):
        self.profile['request_options']={'max_tokens':100000}
        with self.assertRaises(ValueError):execute(self.profile,[1],4096,64,32,1,self.root/'bad')
        self.assertEqual(self.peak,0)

    def test_foreground_probe_starts_after_background_clients(self):
        self.profile['client_start_delays_s'] = {'3': .05}
        d = execute(self.profile, [3], 4096, 64, 32, 1, self.root/'run')
        self.assertEqual(self.peak, 3)
        for r in d['rounds']:
            rows = r['requests']
            self.assertGreaterEqual(rows[2]['submitted_at']-max(x['submitted_at'] for x in rows[:2]), .04)
            self.assertEqual(rows[2]['submission_delay_s'], .05)

    def test_invalid_probe_delay_refuses_before_requests(self):
        self.profile['client_start_delays_s'] = {'3': float('nan')}
        with self.assertRaises(ValueError):
            execute(self.profile, [3], 4096, 64, 32, 1, self.root/'run')
        self.assertEqual(self.peak, 0)

    def test_probe_can_have_a_larger_output_budget(self):
        self.profile['client_output_token_limits'] = {'3': 128}
        d = execute(self.profile, [3], 4096, 64, 32, 1, self.root/'run')
        self.assertEqual(sorted(self.received_limits), [32, 32, 32, 32, 128, 128])
        self.assertEqual(d['rounds'][0]['requests'][2]['output_token_limit'], 128)

    def test_repeated_private_history_is_refused(self):
        body = {'messages': [{'role': 'user', 'content': 'same'}]}
        p = self.root/'private.json'; p.write_text(json.dumps([body]*3))
        with self.assertRaises(ValueError):
            execute(self.profile, [3], 4096, 64, 32, 1, self.root/'run', p)
        self.assertEqual(self.peak, 0)

    def test_prefix_fitting_cannot_hide_repeated_histories_with_different_salts(self):
        corpus = [{'cache_salt': str(i), 'messages': [
            {'role': 'system', 'content': 'same system'}, {'role': 'user', 'content': 'same first turn'},
            {'role': 'assistant', 'content': 'large '*200},
            {'role': 'user', 'content': ('different-'+str(i)+' ')*200}]} for i in range(3)]
        p = self.root/'private.json'; p.write_text(json.dumps(corpus))
        with self.assertRaises(ValueError):
            execute(self.profile, [3], 4096, 64, 32, 1, self.root/'run', p, history_fit='prefix')
        self.assertEqual(self.peak, 0)

    def test_context_mismatch_is_refused_before_generation(self):
        with self.assertRaises(ValueError):
            execute(self.profile, [3], 131072, 64, 32, 1, self.root/'run')
        self.assertEqual(self.peak, 0)

    def test_mtp_requires_an_explicit_matching_profile(self):
        from sparkbench.runner import snapshot as base_snapshot
        def mtp_snapshot(*args, **kwargs):
            data = base_snapshot(*args, **kwargs)
            data['nodes']['node']['containers']['engine']['speculative_config_present'] = True
            return data
        with patch('sparkbench.runner.snapshot', mtp_snapshot):
            with self.assertRaises(ValueError):
                execute(self.profile, [1], 4096, 64, 32, 1, self.root/'refused')
            self.assertEqual(self.peak, 0)
            self.profile['mtp_enabled'] = True
            result = execute(self.profile, [1], 4096, 64, 32, 1, self.root/'accepted')
        self.assertTrue(result['actual_runtime'][0]['mtp_configured'])
        self.assertEqual(result['rounds'][0]['summary']['successes'], 1)

    def test_mtp_profile_refuses_an_engine_without_mtp(self):
        self.profile['mtp_enabled'] = True
        with self.assertRaises(ValueError):
            execute(self.profile, [1], 4096, 64, 32, 1, self.root/'run')
        self.assertEqual(self.peak, 0)

    def test_expected_cache_flag_mismatch_refuses_generation(self):
        self.profile['expected_runtime_flags']={'--kv-cache-memory-bytes':'25769803776'}
        with self.assertRaisesRegex(ValueError,'runtime flag'):
            execute(self.profile,[1],4096,64,32,1,self.root/'run')
        self.assertEqual(self.peak,0)

    def test_restart_requires_explicit_profile_commands(self):
        with self.assertRaises(ValueError):
            execute(self.profile, [3], 4096, 64, 32, 1, self.root/'run', restart=True)
        self.assertEqual(self.peak, 0)

    def test_restart_accepts_empty_successful_health_response(self):
        self.profile['restart_commands'] = [[sys.executable, '-c', 'pass']]
        self.profile['health_endpoint'] = self.profile['endpoint'].removesuffix('/chat')+'/health'
        d = execute(self.profile, [1], 4096, 64, 32, 1, self.root/'run', restart=True)
        self.assertEqual(d['rounds'][-1]['phase'], 'after-engine-restart')
        self.assertEqual(d['rounds'][-1]['summary']['successes'], 1)
        self.assertIsNotNone(d['restart'])

    def test_mixed_job_keeps_language_and_combined_time_separate(self):
        script = ('import json,os,time;time.sleep(.3);print(json.dumps({"status":"success",'
                  '"outputs":[{"file":"test.png"}],"prompt_id":os.environ["SPARKBENCH_IMAGE_REQUEST_ID"]}))')
        self.profile.update(image_command=[sys.executable, '-c', script], image_endpoint='http://127.0.0.1:1')
        d = execute(self.profile, [3], 4096, 64, 32, 1, self.root/'run', with_image=True)
        for row in d['rounds']:
            self.assertTrue(row['image']['ok'])
            self.assertGreater(row['combined_wall_s'], row['summary']['wall_s'])
            self.assertEqual(row['image']['request_id'], row['image']['metrics']['prompt_id'])
