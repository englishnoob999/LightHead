import unittest
from .route_coverage import report


class CoverageTests(unittest.TestCase):
    def test_tp1_plain_missing_is_not_zero(self):
        self.assertIsNone(report('',1,False)[0]['compact_pct'])
        d={'counts':{'lighthead_runtime_m32_route0':2,'lighthead_runtime_m32_route5':1,
            'lighthead_runtime_m32_route4':1,'lighthead_runtime_m32_exact_direct_token_rows':40,
            'lighthead_runtime_bypass_m3':2}}
        r=report('',1,False,d)[0]
        self.assertEqual(r['observed_rows'],128)
        self.assertEqual(r['compact_rows'],64)
        self.assertEqual(r['rescue_rows'],32)
        self.assertEqual(r['stock_rows'],32)
        self.assertEqual(r['direct_rows'],40)
        self.assertEqual(r['bypass_rows'],6)

    def test_tp1_spec_latest_per_shape_not_cumulative_sum(self):
        template='[LightHead] TP1 speculative target_sampling M={}: graph steps sparse=1 partial=0 dense=0; host rows replay={} bypass=3; graph rows certified={} dense_rescue=1 full_fallback=0 dense_computed=4 direct=2\n'
        log=template.format(16,90,12)+template.format(32,120,20)+template.format(16,150,44)
        r=report(log,1,True)[0]
        self.assertEqual(r['observed_rows'],66)
        self.assertEqual(r['compact_rows'],64)
        self.assertEqual(r['host_replay_rows'],150)
        self.assertEqual(r['bypass_rows'],3)

    def test_tp2_device_scope_keeps_replay_separate_from_fast(self):
        l='TP2 device fallback replay M=32 Q=32; no CPU decision readback steps=100/102 rows=1000/1040\n'
        r=report(l,2,False)[0]
        self.assertIsNone(r['compact_rows'])
        self.assertAlmostEqual(r['device_pct'],100*1000/1040)
        l+='TP2 ordinary device coverage steps=10 rows=80 primary=60 sparse_rescue=5 dense_rescue=5 sampler_rescue=3 stock=10 dropped=0'
        r=report(l,2,False)[0]
        self.assertEqual(r['observed_rows'],80)
        self.assertEqual(r['fast_rows'],65)
        self.assertTrue(r['accounting_ok'])

    def test_tp2_spec_uses_snapshot_denominator(self):
        l=('TP2 spec device fallback replay M=128 Q=128; no CPU decision readback steps=100/102 rows=1000/1040\n'
           'TP2 spec device stats steps=90 rows=900 compact=850 sampler_rescue=20 native_packet=10 full_head=20\n'
           'TP2 speculative draft replay M=32 Q=32 mode=native_compact rank=0\n'
           'TP2 speculative draft replay M=32 Q=32 mode=native_compact rank=1\n')
        target,draft=report(l,2,True)
        self.assertEqual(target['observed_rows'],900)
        self.assertTrue(target['accounting_ok'])
        self.assertAlmostEqual(target['compact_pct'],100*850/900)
        self.assertEqual(draft['replay_shapes'],{'native_compact':[32]})
        self.assertIsNone(draft['compact_pct'])


class RouteWarningTests(unittest.TestCase):
    def test_use_full_denominator_and_warn_missing_draft(self):
        from .route_coverage import report,warnings_for_run
        log = ("[LightHead] TP2 spec device fallback replay M=3 Q=3; no CPU decision readback steps=99/100 rows=999/1000\n"
               "[LightHead] TP2 BF16 MTP coverage M=64 route=stock device_steps=99/100 device_rows=999/1500\n")
        data=report(log,2,True)
        self.assertEqual(next(r for r in data if r['scope']=='all_verification_host_rows')['device_pct'],66.6)
        warnings=warnings_for_run(data,{'target_replay':True,'draft_replay':False},draft_requested=True,device_requested=True)
        self.assertTrue(any('66.60%' in w for w in warnings))
        self.assertTrue(any('draft acceleration not observed' in w for w in warnings))
        data=report("[LightHead] TP1 speculative draft mapped stats steps=128 rows=512 bypass=2",1,True)
        self.assertEqual(data[1]['host_replay_rows'],512)
