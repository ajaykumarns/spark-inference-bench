import copy
import json
import tempfile
import unittest
from pathlib import Path

from sparkbench.comparison import build, cache_capacity, export_csv, metric_sum
from sparkbench.dashboard import render


def fixture():
    stats={'count':2,'median':2.5,'p90':3,'p95':3.1,'max':3.2}
    return {'profile':'PRIVATE-PROFILE','context_tokens':131072,'output_token_limit':256,
            'corpus_metadata':[{'prepared_sha256':'PRIVATE-HISTORY-HASH'}],
            'actual_runtime':[{'context':131072,'tp':1,'max_sequences':8,'image_id':'sha256:test','mtp_configured':True}],
            'secret':'PRIVATE-KEY','messages':[{'content':'PRIVATE-PROMPT'}],
            'rounds':[{'phase':'repeat-1','target_clients':2,
                       'summary':{'successes':2,'failures':0,'timings':{k:stats for k in ('first_token_s','first_visible_text_s','first_text_or_tool_s','total_s','estimated_generation_tps')},
                                  'prompt_tokens':1000,'completion_tokens':32,'weighted_prompt_reuse_percent':98},
                       'engine_counter_change':{'delta':{'vllm:num_preemptions_total':0},'reset_series':[]},
                       'metrics_before':{'nodes':{'spark01':{'vmstat':{'oom_kill':1},'cache_metrics':{'lmcache_mp_l1_evicted_chunks_total{cache_salt="private"}':2}}}},
                       'metrics_after':{'nodes':{'spark01':{'vmstat':{'oom_kill':1},'cache_metrics':{'lmcache_mp_l1_evicted_chunks_total{cache_salt="private"}':7}}}},
                       'minimum_available_gib':{'spark01':10.4},'requests':[{'client':1,'ok':True,'first_token_s':2,'content':'PRIVATE-ANSWER','error':'PRIVATE-ERROR'}]}]}


class ComparisonTests(unittest.TestCase):
    def test_explicit_cold_claim_requires_measured_cold_cache(self):
        self.manifest['sources'][0]['conditions']={'repeat-1':'cold'}
        with self.assertRaisesRegex(ValueError,'cache condition'):build(self.manifest,self.base)

    def test_control_group_rejects_sampling_or_output_mismatch(self):
        data=fixture();data['request_options']={'temperature':1};data['output_token_limit']=512
        (self.base/'a.json').write_text(json.dumps(data))
        data['request_options']={'temperature':0}
        (self.base/'b.json').write_text(json.dumps(data))
        manifest={'workloads':[{'id':'long'}],'approaches':[{'id':'one'},{'id':'two'}],
                  'sources':[{'path':'a.json','approach_id':'one','workload_id':'long','controls_group':'same'},
                             {'path':'b.json','approach_id':'two','workload_id':'long','controls_group':'same'}]}
        with self.assertRaisesRegex(ValueError,'Request controls differ'):build(manifest,self.base)

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.base=Path(self.tmp.name)
        (self.base/'result.json').write_text(json.dumps(fixture()))
        self.manifest={'workloads':[{'id':'long','label':'Long'}],'approaches':[{'id':'one','label':'One'}],
                       'sources':[{'path':'result.json','approach_id':'one','workload_id':'long','identity_group':'same'}]}

    def test_missing_counter_is_unknown_but_zero_is_preserved(self):
        row=build(self.manifest,self.base)['rows'][0]
        self.assertEqual(row['engine_preemptions'],0)
        self.assertIsNone(row['gpu_eviction_events'])
        self.assertIsNone(row['filesystem_read_gib'])
        self.assertEqual(metric_sum({'x_total':0},'x_total'),0)
        self.assertIsNone(metric_sum({'x_total':0},'x_tot'))

    def test_node_cache_counters_are_separate_and_labels_are_removed(self):
        row=build(self.manifest,self.base)['rows'][0]
        self.assertEqual(row['node_cache_changes']['spark01']['families']['lmcache_mp_l1_evicted_chunks_total'],5)
        self.assertNotIn('cache_salt',json.dumps(row))

    def test_counter_resets_not_reported_as_negative_evictions(self):
        data=fixture();data['rounds'][0]['metrics_after']['nodes']['spark01']['cache_metrics']={'lmcache_mp_l1_evicted_chunks_total{cache_salt="private"}':1}
        (self.base/'result.json').write_text(json.dumps(data))
        out=build(self.manifest,self.base)['rows'][0]['node_cache_changes']['spark01']
        self.assertEqual(out['families'],{})
        self.assertEqual(out['reset_families'],['lmcache_mp_l1_evicted_chunks_total'])

    def test_private_input_output_and_hashes_do_not_enter_portable_comparison(self):
        data=build(self.manifest,self.base);text=json.dumps(data)
        self.assertNotIn('PRIVATE-',text)
        self.assertTrue(data['runs'][0]['history_identity_checked'])
        self.assertIn('first_token_s_median',export_csv(data))

    def test_different_prepared_histories_in_same_group_are_refused(self):
        d=fixture();d['corpus_metadata'][0]['prepared_sha256']='different'
        (self.base/'other.json').write_text(json.dumps(d))
        self.manifest['sources'].append({**self.manifest['sources'][0],'path':'other.json'})
        with self.assertRaisesRegex(ValueError,'differs'):
            build(self.manifest,self.base)

    def test_first_pass_is_initial_unless_manifest_marks_cold_or_restored(self):
        d=fixture();d['rounds'][0]['phase']='first-pass';(self.base/'result.json').write_text(json.dumps(d))
        self.assertEqual(build(self.manifest,self.base)['rows'][0]['condition'],'initial')
        self.manifest['sources'][0]['conditions']={'first-pass':'restored'}
        self.assertEqual(build(self.manifest,self.base)['rows'][0]['condition'],'restored')

    def test_failed_round_has_no_fake_zero_latency(self):
        d=fixture();r=d['rounds'][0];r['summary']['successes']=0;r['summary']['failures']=2
        for v in r['summary']['timings'].values():v.update(count=0,median=None,max=None)
        (self.base/'result.json').write_text(json.dumps(d));row=build(self.manifest,self.base)['rows'][0]
        self.assertEqual(row['failures'],2);self.assertIsNone(row['metrics']['first_token_s']['median'])

    def test_html_data_cannot_close_the_json_script(self):
        data=build(self.manifest,self.base);data['title']='</script><script>alert(1)</script>'
        html=render(data)
        self.assertNotIn(data['title'],html)
        payload=html.split('<script id="dataset" type="application/json">')[1].split('</script>')[0]
        self.assertEqual(json.loads(payload)['title'],data['title'])
        self.assertNotIn('src="http',html)
        self.assertNotIn('fetch(',html)

    def test_capacity_is_read_from_config_label_not_assumed(self):
        self.assertEqual(cache_capacity({'vllm:cache_config_info{engine="0",kv_cache_size_tokens="978604"}':1}),978604)
        self.assertIsNone(cache_capacity({}))

    def test_legacy_failed_round_import_does_not_copy_manifest(self):
        d={'manifest':{'private':'PRIVATE-HISTORY'},'rounds':[{'engine':'TensorFold','round':'repeat_1','clients':8,'successes':0}]}
        (self.base/'result.json').write_text(json.dumps(d));self.manifest['sources'][0].update(format='legacy-investigation',legacy_engine='TensorFold');self.manifest['sources'][0].pop('identity_group')
        row=build(self.manifest,self.base)['rows'][0]
        self.assertEqual(row['failures'],8)
        self.assertIsNone(row['metrics']['first_token_s']['median'])
