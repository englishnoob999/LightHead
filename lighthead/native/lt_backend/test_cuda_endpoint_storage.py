"""Compare native-16 storage to the unchanged FP32 endpoint baseline.

Exercise actual screening/refinement kernels without Humming/model downloads.
The same kernels are used by normal/speculative and TP1/TP2 paths.
"""
import unittest
import os
from unittest.mock import patch
try:
    import torch
    CUDA=torch.cuda.is_available()
except ImportError:
    CUDA=False


@unittest.skipUnless(CUDA,'CUDA required')
class EndpointStorageGPU(unittest.TestCase):
    def case(self,dtype,mode,rowwise,fp32,prune=False,sparse=False,sparse_store=False,two_stage=False,skew=False):
        from lighthead.bounds.storage import candidate_buffers
        from lighthead.bounds.screening.kernels import initial_emit,refine_emit,validate_mask
        from lighthead.bounds.screening.split_int8 import refine_split_int8,fused_split_int8
        from lighthead.bounds.screening.sparse_mask import sparse_validate_mask
        from lighthead.core.metadata.kernels import refine_three
        from lighthead.sampling.policy import lower_cutoff
        m,n,d,g,qg=3,128,256,2,128
        dev='cuda';acc=1e-5
        # Nontrivial finite interval and threshold geometry, including ties.
        c=(torch.linspace(-2,2,n,device=dev)[None,:]
            +torch.arange(m,device=dev)[:,None]*.125).to(dtype).contiguous()
        h=torch.full((m,d),.015625,device=dev,dtype=dtype)
        hn=h.float().norm(dim=1);a=torch.ones((m,g),device=dev)
        qn=torch.ones(n,device=dev);wn=torch.ones_like(qn)
        r0=torch.full((n,g),.5,device=dev)
        if skew:
            r0[:,0].fill_(.75);r0[:,1].fill_(.125)
            a[:,0].fill_(.2);a[:,1].fill_(2.)
        stage={}
        cheap=torch.zeros(m,device=dev,dtype=torch.int32)
        if two_stage:
            from lighthead.bounds.directed.head import norm
            from lighthead.bounds.directed.mathbound import upward_dot_allowance
            factor,slack=upward_dot_allowance(g)
            stage=dict(RNorm=norm(r0),ANorm=norm(a),FACTOR=factor,SLACK=slack)
        sm=torch.zeros((m,n),device=dev,dtype=torch.bool);sm[:,0]=True
        t=torch.tensor([-.25,.0,.25],device=dev,dtype=torch.float32)
        mask=torch.zeros_like(sm)
        bad=torch.zeros(m if rowwise else 1,device=dev,dtype=torch.int32)
        with patch.dict(os.environ,{'LIGHTHEAD_BOUNDS_FP32':'1' if fp32 else '0'}):
            zl,zh,lo,hi,src,dst=candidate_buffers(m,n,dev,dtype)
        self.assertEqual(lo.dtype,torch.float32 if fp32 else dtype)
        self.assertEqual(hi.dtype,lo.dtype)
        self.assertEqual(zl.dtype,torch.float32);self.assertEqual(zh.dtype,torch.float32)
        # Sentinels make inactive or pruned slots comparable, rather than
        # comparing uninitialized allocator data outside the live mask.
        for v in (zl,zh,lo,hi):v.zero_()
        ct=torch.zeros(m,device=dev,dtype=torch.int32);nc=torch.zeros_like(ct)
        bits=3 if mode.startswith('int8') else 1
        p=torch.full((n,d*bits//8),255,device=dev,dtype=torch.uint8)
        scale=torch.full((n,d//qg),.0009765625,device=dev,dtype=dtype)
        rs=[torch.full((n,g),v,device=dev) for v in (.35,.25,.15)]
        if mode=='int8_fused':
            fused_split_int8[(2,m)](
                c,qn,wn,r0,a,hn,h,p,scale,rs[0],zl,zh,lo,hi,sm,t,ct,dst,nc,bad,
                mask,bad,bad,n,d,qg,g,bits,acc,d,g,64,rowwise,prune,False,
                ct,False,SEED_MASK_ONLY=sparse,SPARSE_STORE=sparse_store,num_warps=4,enable_fp_fusion=False,**stage)
            src,ct=dst,nc
        else:
            initial_emit[(2,m)](c,qn,wn,r0,a,hn,zl,zh,lo,hi,sm,t,src,ct,
                bad,n,g,g,acc,64,False,rowwise,mask,prune,SEED_MASK_ONLY=sparse,SPARSE_STORE=sparse_store,CheapCount=cheap if two_stage else None,num_warps=4,enable_fp_fusion=False,**stage)
            if two_stage:self.assertGreater(int(cheap.sum()),0)
            if mode=='progressive_fused':
                refine_three[(8,m)](h,a,hn,src,ct,p,scale,rs[0],p,scale,rs[1],
                    p,scale,rs[2],wn,zl,zh,lo,hi,t,dst,nc,
                    bad,bad,bad,bad,bad,bad,bad,bad,bad,
                    n,d,qg,g,acc,d,g,8,False,3,rowwise,num_warps=4,enable_fp_fusion=False)
                src,ct=dst,nc
            else:
                stages=rs if mode=='progressive_split' else rs[:1]
                for r in stages:
                    nc.zero_()
                    fn=refine_split_int8 if mode=='int8_split' else refine_emit
                    fn[(8,m)](h,a,hn,src,ct,p,scale,r,wn,zl,zh,lo,hi,t,dst,nc,
                        bad,n,d,qg,g,bits,acc,d,g,8,rowwise,num_warps=4,enable_fp_fusion=False)
                    src,dst=dst,src;ct,nc=nc,ct
        if sparse:
            counts=sparse_validate_mask(lo,hi,sm,t,mask,src,ct,bad,1,rowwise=rowwise)
        else:
            counts=torch.zeros_like(ct)
            validate_mask[(1,m)](lo,hi,sm,t,mask,counts,bad,n,128,rowwise,prune,
                num_warps=4)
        lists=[torch.sort(src[row,:int(ct[row].item())]).values for row in range(m)]
        cutoff=lower_cutoff(lo,torch.full((m,),20,device=dev,dtype=torch.int32),20)
        self.assertEqual(cutoff.dtype,torch.float32)
        return (lo.float(),hi.float(),zl,zh,mask,counts,bad,ct,cutoff,*lists)

    def test_same_bounds_lists_and_routes(self):
        for dtype in (torch.float16,torch.bfloat16):
            for mode in ('progressive_fused','progressive_split','int8_split','int8_fused'):
                if dtype==torch.bfloat16 and mode.startswith('int8'):continue
                for rowwise in (False,True):
                    for prune in (False,True):
                        with self.subTest(dtype=dtype,mode=mode,rowwise=rowwise,prune=prune):
                            stock=self.case(dtype,mode,rowwise,True,prune)
                            native=self.case(dtype,mode,rowwise,False,prune)
                            self.assertEqual(len(stock),len(native))
                            for a,b in zip(stock,native):
                                # Bit-exact for FP32 endpoints and accumulator
                                # states, including signed zero.
                                if a.dtype==torch.float32:
                                    self.assertTrue(torch.equal(a.contiguous().view(torch.int32),b.contiguous().view(torch.int32)))
                                else:self.assertTrue(torch.equal(a,b))


    def test_sparse_mask_same_as_full_scan(self):
        for dtype in (torch.float16,torch.bfloat16):
            for mode in ('progressive_fused','progressive_split','int8_split','int8_fused'):
                if dtype==torch.bfloat16 and mode.startswith('int8'):continue
                for rowwise in (False,True):
                    for prune in (False,True):
                        with self.subTest(dtype=dtype,mode=mode,rowwise=rowwise,prune=prune):
                            reference=self.case(dtype,mode,rowwise,False,prune,sparse=False)
                            sparse=self.case(dtype,mode,rowwise,False,prune,sparse=True)
                            # Metadata constructed above gives valid intervals;
                            # ensure we exercise successful paths, not fallback.
                            self.assertFalse(bool(reference[6].any()))
                            self.assertFalse(bool(sparse[6].any()))
                            for a,b in zip(reference,sparse):
                                if a.dtype==torch.float32:
                                    self.assertTrue(torch.equal(a.contiguous().view(torch.int32),b.contiguous().view(torch.int32)))
                                else:self.assertTrue(torch.equal(a,b))

    def test_sparse_initial_store_same_survivors(self):
        # Progressive, separate/fused INT8 and both bad-flag geometries.
        # Dense audits compare every slot; serving reads only survivors.
        for dtype in (torch.float16,torch.bfloat16):
            for mode in ('progressive_fused','progressive_split','int8_split','int8_fused'):
                if dtype==torch.bfloat16 and mode.startswith('int8'):continue
                for rowwise in (False,True):
                    with self.subTest(dtype=dtype,mode=mode,rowwise=rowwise):
                        ref=self.case(dtype,mode,rowwise,False,sparse=True)
                        got=self.case(dtype,mode,rowwise,False,sparse=True,sparse_store=True)
                        mask=ref[4]
                        self.assertFalse(bool(ref[6].any()))
                        self.assertTrue(torch.equal(mask,got[4]))
                        self.assertTrue(bool((~mask).any()))
                        for a,b in zip(ref[:4],got[:4]):
                            self.assertTrue(torch.equal(a[mask].contiguous().view(torch.int32),
                                                        b[mask].contiguous().view(torch.int32)))
                        # Non-survivor writes really were eliminated.
                        self.assertTrue(bool(((ref[2]!=got[2])&~mask).any()))
                        for a,b in zip(ref[5:8],got[5:8]):
                            self.assertTrue(torch.equal(a,b))
                        # Dense cutoff is deliberately not used on sparse
                        # slots. The terminal list itself must be identical.
                        for a,b in zip(ref[9:],got[9:]):
                            self.assertTrue(torch.equal(a,b))

    def test_two_stage_same_surviving_intervals(self):
        # Compare against sparse stores with the old exact group dot.
        # Skewed R and A make the global norm bound genuinely loose.
        for dtype in (torch.float16,torch.bfloat16):
            for mode in ('progressive_fused','progressive_split','int8_split','int8_fused'):
                if dtype==torch.bfloat16 and mode.startswith('int8'):continue
                for rowwise in (False,True):
                    with self.subTest(dtype=dtype,mode=mode,rowwise=rowwise):
                        ref=self.case(dtype,mode,rowwise,False,sparse=True,sparse_store=True,skew=True)
                        got=self.case(dtype,mode,rowwise,False,sparse=True,sparse_store=True,
                                      two_stage=True,skew=True)
                        self.assertFalse(bool(ref[6].any()))
                        mask=ref[4]
                        self.assertTrue(torch.equal(mask,got[4]))
                        for a,b in zip(ref[:4],got[:4]):
                            self.assertTrue(torch.equal(a[mask].contiguous().view(torch.int32),
                                                        b[mask].contiguous().view(torch.int32)))
                        for a,b in zip(ref[5:8],got[5:8]):
                            self.assertTrue(torch.equal(a,b))
                        for a,b in zip(ref[9:],got[9:]):
                            self.assertTrue(torch.equal(a,b))

    def test_sparse_initial_store_replay_and_large_k(self):
        from lighthead.bounds.screening.kernels import initial_emit
        from lighthead.sampling.policy import lower_cutoff
        m,n,dev=3,128,'cuda'
        c=torch.linspace(-2,2,n,device=dev,dtype=torch.float16).repeat(m,1)
        qn=torch.ones(n,device=dev);wn=qn.clone()
        r=torch.zeros((n,1),device=dev)
        a=torch.ones((m,1),device=dev);hn=torch.zeros(m,device=dev)
        from lighthead.bounds.directed.head import norm
        from lighthead.bounds.directed.mathbound import upward_dot_allowance
        factor,slack=upward_dot_allowance(1)
        cheap=torch.zeros(m,device=dev,dtype=torch.int32)
        stage=dict(RNorm=norm(r),ANorm=norm(a),FACTOR=factor,SLACK=slack,CheapCount=cheap)
        sm=torch.zeros((m,n),device=dev,dtype=torch.bool);sm[:,0]=True
        thresholds=torch.zeros(m,device=dev)
        k=torch.ones(m,device=dev,dtype=torch.int32)
        actual=torch.full((),m,device=dev,dtype=torch.int32)
        def buffers():
            return (torch.full((m,n),64.,device=dev),torch.full((m,n),64.,device=dev),
                    torch.full((m,n),64.,device=dev,dtype=c.dtype),
                    torch.full((m,n),64.,device=dev,dtype=c.dtype),
                    torch.empty((m,n),device=dev,dtype=torch.int32),
                    torch.zeros(m,device=dev,dtype=torch.int32),
                    torch.zeros(1,device=dev,dtype=torch.int32),
                    torch.empty_like(sm))
        ref= buffers();got= buffers()
        def execute():
            cheap.zero_()
            large=(k>1).any()
            for sparse,buff in ((False,ref),(True,got)):
                zl,zh,lo,hi,ids,count,bad,mask=buff
                count.zero_();bad.zero_()
                initial_emit[(2,m)](c,qn,wn,r,a,hn,zl,zh,lo,hi,sm,thresholds,ids,count,bad,
                    n,1,1,0.,64,False,Live=mask,SEED_MASK_ONLY=True,
                    ActualM=actual,PAD_LO=True,SPARSE_STORE=sparse,FullStore=large if sparse else None,
                    num_warps=4,enable_fp_fusion=False,**(stage if sparse else {}))
        side=torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):execute()
        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):execute()
        for rows,threshold,large in ((3,0.,False),(2,1.,False),(3,-1.,False),
                                      (3,.5,True),(3,1.5,False)):
            actual.fill_(rows);thresholds.fill_(threshold);k.fill_(1)
            if large:
                k[0:1].fill_(8);thresholds[0:1].fill_(float('inf'))
            before=[v.clone() for v in got[:4]]
            graph.replay()
            if large:self.assertEqual(cheap.sum().item(),0)
            else:self.assertGreater(cheap.sum().item(),0)
            live=(ref[3][:rows].float()>=thresholds[:rows,None])|sm[:rows]
            if large:live.fill_(True)
            for old,a,b in zip(before,ref[:4],got[:4]):
                self.assertTrue(torch.equal(a[:rows][live],b[:rows][live]))
                self.assertTrue(torch.equal(old[:rows][~live],b[:rows][~live]))
            self.assertTrue(torch.equal(ref[5],got[5]))
            self.assertTrue(torch.equal(ref[6],got[6]))
            self.assertTrue(torch.equal(ref[7][:rows],got[7][:rows]))
            for row in range(rows):
                count=int(ref[5][row])
                self.assertTrue(torch.equal(ref[4][row,:count].sort().values,
                                            got[4][row,:count].sort().values))
            if large:
                # The actual dynamic K order statistic reads every slot.
                self.assertTrue(torch.equal(lower_cutoff(ref[2],k,8),lower_cutoff(got[2],k,8)))
        # Nonfinite coarse norm is not a reason to reject a query or a
        # token: run the precise calculation, including cutoff ties.
        stage['RNorm'].fill_(float('inf'))
        k.fill_(1);actual.fill_(m);thresholds.copy_(c[:,64].float())
        graph.replay()
        self.assertEqual(cheap.sum().item(),0)
        self.assertTrue(torch.equal(ref[5],got[5]))
        self.assertTrue(torch.equal(ref[6],got[6]))
        self.assertFalse(bool(got[6].any()))
        for row in range(m):
            count=int(ref[5][row])
            self.assertTrue(torch.equal(ref[4][row,:count].sort().values,
                                        got[4][row,:count].sort().values))

if __name__=='__main__':unittest.main()
