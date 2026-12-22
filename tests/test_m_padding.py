"""Shape routing and actual-row diagnostics (CPU), plus optional CUDA regressions."""
import unittest
import os
import tempfile
from unittest.mock import patch
from lighthead.integration.shape_policy import (
    execution_mode, padding_enabled, shapes, dispatch_shapes, attempted_shapes,
)
from lighthead.research.fallback_report import fallback_report


class PaddingPolicy(unittest.TestCase):
    def test_mode_and_capture_plan(self):
        self.assertEqual(execution_mode(), 'performance')
        self.assertEqual(execution_mode('strict'), 'strict')
        with self.assertRaises(ValueError):
            execution_mode('unknown')
        self.assertTrue(padding_enabled('performance', 1))
        self.assertFalse(padding_enabled('strict', 1))
        self.assertFalse(padding_enabled('performance', 2))
        self.assertFalse(padding_enabled('performance', 1, speculative=True))
        self.assertFalse(padding_enabled('performance', 1, audit=True))
        # Padding must not allocate more graphs than the original exact-M plan.
        self.assertEqual(shapes(64, padding=True), list(range(1,17))+[32,64])
        self.assertEqual(shapes(64), list(range(1,17))+[32,64])
        self.assertEqual(shapes(21, padding=True), list(range(1,17))+[21])
        self.assertEqual(shapes(64,[8,32,64],padding=True), [8,32,64])
        self.assertEqual(shapes(64,[1,2,4,8,16,24,32,40,48,56,64],padding=True),[1,2,4,8,16,24,32,40,48,56,64])
        self.assertEqual(shapes(16,padding=True), list(range(1,17)))

    def test_public_options(self):
        from lighthead.integration.public_runtime import options
        env={k:v for k,v in os.environ.items() if not k.startswith('LIGHTHEAD_')}
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,dict(env,LIGHTHEAD_CACHE_DIR=d),clear=True):
            cfg=options(1,64)
            self.assertEqual(cfg['execution_mode'],'performance')
            self.assertTrue(cfg['pad_m'])
            self.assertTrue(cfg['mixed_prefill'])
            self.assertTrue(cfg['skip_padding_rows'])
            self.assertEqual(cfg['batch_sizes'],shapes(64))
            self.assertEqual(dispatch_shapes(cfg['batch_sizes'],padding=True)[17],32)
            self.assertEqual(dispatch_shapes(cfg['batch_sizes'],padding=True)[33],64)
            self.assertFalse(options(2,64)['pad_m'])
            self.assertTrue(options(2,64)['mixed_prefill'])
            self.assertFalse(options(2,64)['skip_padding_rows'])
            self.assertFalse(options(2,64,decode_widths={4:16})['mixed_prefill'])
            os.environ.update(LIGHTHEAD_MIXED_PREFILL='0',LIGHTHEAD_SKIP_PADDING_ROWS='0')
            self.assertFalse(options(1,64)['mixed_prefill']);self.assertFalse(options(1,64)['skip_padding_rows'])
            self.assertFalse(options(2,64)['mixed_prefill'])
            os.environ.update(LIGHTHEAD_MIXED_PREFILL='1',LIGHTHEAD_SKIP_PADDING_ROWS='1')
            os.environ['LIGHTHEAD_MODE']='strict'
            cfg=options(1,64)
            self.assertFalse(cfg['pad_m'])
            self.assertFalse(cfg['mixed_prefill']);self.assertFalse(cfg['skip_padding_rows'])
            self.assertEqual(cfg['batch_sizes'],shapes(64))
            with self.assertRaisesRegex(ValueError,'requires TP=1'):
                options(2,64)
            os.environ.update(LIGHTHEAD_MODE='performance',LIGHTHEAD_DEV_FULL_AUDIT='1',LIGHTHEAD_DEV_DIAGNOSTICS_DIR=d+'/audit')
            cfg=options(1,64)
            self.assertEqual(cfg['execution_mode'],'strict')
            self.assertFalse(cfg['pad_m'])

    def test_choose_only_qualified_shapes(self):
        plan=dispatch_shapes([1,3,16,24,64],padding=True)
        self.assertEqual(plan[2],3)
        self.assertEqual(plan[16],16)
        self.assertEqual(plan[17],24)
        self.assertEqual(plan[32],64)
        self.assertNotIn(0,plan)
        self.assertNotIn(65,plan)
        self.assertEqual(dispatch_shapes([1,3,16]),{1:1,3:3,16:16})
        self.assertEqual(dispatch_shapes([],padding=True),{})

    def test_route_accounting_when_m_and_capture_differ(self):
        counts={
            'lighthead_runtime_m20_attempted':2,
            'lighthead_runtime_m20_route0':1,
            'lighthead_runtime_m20_route2':1,
            'lighthead_runtime_m20_padded_steps':2,
            'lighthead_runtime_m20_padding_rows':8,
            'lighthead_runtime_m20_skipped_padding_rows':8,
            'lighthead_runtime_m20_mixed_prefill_attempted':1,
            'lighthead_runtime_m20_candidate_sum':80,
            'lighthead_runtime_m20_candidate_max':50,
            'lighthead_runtime_m24_attempted':1,
            'lighthead_runtime_m24_route0':1,
            'lighthead_runtime_bypass_m0':3,
        }
        self.assertEqual(attempted_shapes(counts,[24]),[20,24])
        diag=dict(counts=counts,loaded={'lighthead_runtime':{'dispatch_m':{'20':24,'24':24}}})
        summary,rows=fallback_report(diag,1,[24],70,64,44)
        self.assertTrue(summary['fallback_accounting_complete'])
        self.assertEqual(summary['unattempted_tokens'],6)
        self.assertEqual(summary['full_stock_rows'],20)
        self.assertEqual(summary['padding_rows'],8)
        self.assertEqual(summary['skipped_padding_rows'],8)
        self.assertEqual(summary['mixed_prefill_attempted_rows'],20)
        self.assertEqual(summary['padded_actual_tokens'],40)
        self.assertEqual(summary['padded_pct_of_attempted'],62.5)
        padded=next(r for r in rows if r['m']==20)
        self.assertEqual(padded['capture_m'],24)
        self.assertEqual(padded['attempted_tokens'],40)
        self.assertEqual(padded['mean_packed_union'],40)
        self.assertEqual(padded['max_packed_union'],50)
        exact=next(r for r in rows if r['m']==24)
        self.assertEqual(exact['attempted_tokens'],24)
        self.assertEqual(exact['padding_rows'],0)


class CudaPadding(unittest.TestCase):
    def cuda(self):
        try:
            import torch
            import triton
        except ImportError:
            self.skipTest('requires torch and Triton')
        if not torch.cuda.is_available():
            self.skipTest('requires CUDA')
        return torch

    def test_staging_fixed_and_dynamic(self):
        torch=self.cuda()
        from lighthead.sampling.kernels import stage_inputs,stage_inputs_dynamic
        dev='cuda';m=3;q=5;d=32
        h=torch.arange(7*d,device=dev,dtype=torch.float16).view(7,d)
        inds=torch.tensor([5,1,3],device=dev,dtype=torch.int64)
        mapping=torch.tensor([2,4,1],device=dev,dtype=torch.int64)
        seeds=torch.arange(7,device=dev,dtype=torch.int64)+200
        pos=torch.arange(7,device=dev,dtype=torch.int64)+10
        x=torch.empty((q,d),device=dev,dtype=h.dtype)
        s=torch.empty(q,device=dev,dtype=torch.int64);p=torch.empty_like(s)
        actual=torch.zeros((),device=dev,dtype=torch.int32)
        rows=torch.tensor([0,1,2,0,0],device=dev)
        expected=h[inds[rows]]
        stage_inputs[(q,)](h,inds,seeds,mapping,pos,x,s,p,d,d,m,actual,num_warps=4)
        self.assertTrue(torch.equal(x,expected))
        self.assertTrue(torch.equal(s,seeds[mapping[rows]]))
        self.assertTrue(torch.equal(p,pos[inds[rows]]))
        self.assertEqual(actual.item(),m)
        k=torch.arange(7,device=dev,dtype=torch.int32)+1
        top_p=torch.full((7,),0.9,device=dev)
        temp=torch.arange(7,device=dev,dtype=torch.float32)+1
        ko=torch.empty(q,device=dev,dtype=torch.int32)
        po=torch.empty(q,device=dev);to=torch.empty_like(po)
        stage_inputs_dynamic[(q,)](h,inds,seeds,mapping,pos,k,top_p,temp,x,s,p,ko,po,to,d,d,m,actual,num_warps=4)
        self.assertTrue(torch.equal(x,expected))
        self.assertTrue(torch.equal(s,seeds[mapping[rows]]))
        self.assertTrue(torch.equal(p,pos[inds[rows]]))
        self.assertTrue(torch.equal(ko,k[mapping[rows]]))
        self.assertTrue(torch.equal(po,top_p[mapping[rows]]))
        self.assertTrue(torch.equal(to,temp[mapping[rows]]))
        self.assertEqual(actual.item(),m)

    def test_captured_account_selects_actual_m_each_replay(self):
        torch=self.cuda()
        from lighthead.native.lt_backend.path import account
        dev='cuda';q=5;caps=(32,64);width=5+2*(len(caps)+1)+2
        stats=torch.zeros((q+1,width),device=dev,dtype=torch.int64)
        actual=torch.full((),q,device=dev,dtype=torch.int32)
        route=torch.zeros((),device=dev,dtype=torch.int32)
        used=torch.full((q,),32,device=dev,dtype=torch.int32)
        count=torch.full((1,),25,device=dev,dtype=torch.int32)
        base=stats[0]
        def record():
            account[(1,)](route,used,count,base[:5],base[5:8],base[8:11],
                          base[-2:-1],base[-1:],caps,actual,width,num_warps=1)
        # Warm up on a side stream before capturing the existing account kernel.
        side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):record()
        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
        stats.zero_()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):record()
        stats.zero_()
        actual.fill_(3);g.replay()
        actual.fill_(5);route.fill_(2);count.fill_(40);g.replay()
        self.assertEqual(stats[3,:5].tolist(),[1,0,0,0,0])
        self.assertEqual(stats[5,:5].tolist(),[0,0,1,0,0])
        self.assertEqual(stats[3,5:11].tolist(),[0,1,0,0,1,0])
        self.assertEqual(stats[5,5:11].tolist(),[0,1,0,0,0,0])
        self.assertEqual(stats[3,-2:].tolist(),[25,25])
        self.assertEqual(stats[5,-2:].tolist(),[40,40])
        self.assertEqual(stats[:3].count_nonzero().item(),0)


if __name__=='__main__':unittest.main()
