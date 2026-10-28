import unittest
from sparkbench.corpus import calibrated_synthetic, fit_private_body


class CorpusTests(unittest.TestCase):
    def test_synthetic_clients_have_different_histories_and_exact_budget(self):
        count = lambda b: sum(len(m['content'].split()) for m in b['messages'])
        a, ma = calibrated_synthetic(0, 200, 17, count); b, mb = calibrated_synthetic(1, 200, 17, count)
        self.assertNotEqual(a['messages'], b['messages']); self.assertLessEqual(ma['prompt_tokens_before_generation'], 200)
        self.assertEqual(a, calibrated_synthetic(0, 200, 17, count)[0])

    def test_trim_starts_at_user_and_keeps_tool_group(self):
        body = {'messages': [{'role': 'system', 'content': 'system'},
                             {'role': 'user', 'content': 'old '*200},
                             {'role': 'assistant', 'content': 'old'},
                             {'role': 'user', 'content': 'new'},
                             {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 't'}]},
                             {'role': 'tool', 'content': 'result', 'tool_call_id': 't'}]}
        count = lambda b: sum(len(m.get('content', '').split())+1 for m in b['messages'])
        b, meta = fit_private_body(body, 20, count)
        self.assertEqual(b['messages'][1]['content'], 'new'); self.assertEqual(b['messages'][-1]['tool_call_id'], 't')
        self.assertEqual(len(body['messages']), 6); self.assertEqual(meta['removed_messages'], 2)

    def test_oversized_latest_turn_refuses_silent_text_loss(self):
        with self.assertRaises(ValueError):
            fit_private_body({'messages': [{'role': 'user', 'content': 'long'}]}, 10, lambda _: 100)
