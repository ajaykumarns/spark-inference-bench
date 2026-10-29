import json
import unittest
from sparkbench.metrics import counter_delta, family_sum, percentile, summarize
from sparkbench.transport import parse_stream


class StreamTests(unittest.TestCase):
    def parse(self, events):
        lines = [('data: '+json.dumps(x)+'\n').encode() for x in events]+[b'data: [DONE]\n']
        times = iter([1., 2., 3., 4., 5., 6., 7.])
        return parse_stream(lines, 0, lambda: next(times))

    def test_role_is_not_first_token_and_reasoning_is_not_visible(self):
        d = self.parse([{'choices': [{'delta': {'role': 'assistant'}}]},
                        {'choices': [{'delta': {'reasoning_content': 'hidden'}}]},
                        {'choices': [{'delta': {'content': 'visible'}}]},
                        {'usage': {'prompt_tokens': 10, 'completion_tokens': 4}}])
        self.assertEqual(d['first_token_s'], 2)
        self.assertEqual(d['first_visible_text_s'], 3)
        self.assertEqual(d['first_text_or_tool_s'], 3)
        self.assertNotIn('hidden', json.dumps(d)); self.assertNotIn('visible"', json.dumps(d))

    def test_tool_only_has_no_visible_text(self):
        d = self.parse([{'choices': [{'delta': {'tool_calls': [{'function': {'arguments': 'PRIVATE'}}]}}]},
                        {'usage': {'prompt_tokens': 10, 'completion_tokens': 4}}])
        self.assertIsNone(d['first_visible_text_s']); self.assertEqual(d['first_text_or_tool_s'], 1)
        self.assertTrue(d['ok']); self.assertNotIn('PRIVATE', json.dumps(d))

    def test_partial_stream_is_not_success(self):
        d = parse_stream([b'data: {"choices":[{"delta":{"content":"x"}}]}\n'], 0, lambda: 1)
        self.assertFalse(d['ok'])

    def test_server_error_is_failure(self):
        with self.assertRaises(ValueError):
            self.parse([{'error': {'message': 'private detail'}}])


class MetricTests(unittest.TestCase):
    def test_exact_family_does_not_count_reason_breakdown_twice(self):
        m = {'vllm:num_requests_waiting': 3, 'vllm:num_requests_waiting_by_reason{reason="memory"}': 3}
        self.assertEqual(family_sum(m, 'vllm:num_requests_waiting'), 3)

    def test_counter_reset_is_marked_not_negative_eviction(self):
        d = counter_delta({'cache_hits_total': 10}, {'cache_hits_total': 2})
        self.assertEqual(d['reset_series'], ['cache_hits_total']); self.assertEqual(d['delta'], {})

    def test_reuse_is_token_weighted(self):
        rows = [{'ok': True, 'usage': {'prompt_tokens': 100, 'prompt_tokens_details': {'cached_tokens': 100}}},
                {'ok': True, 'usage': {'prompt_tokens': 900, 'prompt_tokens_details': {'cached_tokens': 0}}}]
        self.assertEqual(summarize(rows, 1)['weighted_prompt_reuse_percent'], 10)

    def test_missing_reuse_metadata_is_unknown_not_zero(self):
        rows=[{'ok':True,'usage':{'prompt_tokens':100,'completion_tokens':2}}]
        data=summarize(rows,1)
        self.assertIsNone(data['weighted_prompt_reuse_percent'])
        self.assertIsNone(data['cached_prompt_tokens'])
        self.assertEqual(data['requests_reporting_cache_reuse'],0)

    def test_percentile_handles_empty_and_interpolates(self):
        self.assertIsNone(percentile([], .95)); self.assertEqual(percentile([0, 10], .5), 5)
