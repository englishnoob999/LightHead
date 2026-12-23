"""Actual integer screening, candidate containment, and graph replay tests."""
import unittest
try:
    import torch
    CUDA=torch.cuda.is_available()
except ImportError:
    CUDA=False


@unittest.skipUnless(CUDA,'CUDA required')
class NormINT8GPU(unittest.TestCase):
    def test_outward_quantization(self):
        from lighthead.bounds.screening.norm_int8 import quantize_norms
        dev='cuda'
        x=torch.tensor([[0.,2.**-149,2.**-126,2.**-80,0.],
                        [0.,.0001,.25,.99,1.],
                        [0.,1.,127.,128.,255.],
                        [0.,0.,0.,0.,0.],
                        [1.,2.**100,2.**-149,torch.finfo(torch.float32).max,0.],
                        [1.,float('inf'),0.,0.,0.],
                        [1.,float('nan'),0.,0.,0.],
                        [1.,-1.,0.,0.,0.]],device=dev,dtype=torch.float32)
        q,s=quantize_norms(x)
        self.assertEqual(q.dtype,torch.int8)
        self.assertEqual(q.shape,(8,32))
        self.assertTrue(bool((s[:5]>0).all()))
        self.assertTrue(bool((s[5:]<0).all()))
        self.assertTrue(bool((q>=0).all()))
        self.assertTrue(bool((q[:,5:]==0).all()))
        self.assertTrue(bool((q[:5,:5].double()*s[:5,None].double()>=x[:5].double()).all()))
        self.assertTrue(bool((q[5:]==0).all()))

    def test_candidate_containment_cuda_graph(self):
        for dtype in (torch.float16,torch.bfloat16):
            for rowwise in (False,True):
                for recheck in (False,True):
                    with self.subTest(dtype=dtype,rowwise=rowwise,recheck=recheck):
                        self._case(dtype,rowwise,recheck,g=5)

    def test_exact_restore_actual_group_width(self):
        for g in (16,32):
            with self.subTest(groups=g):
                self._case(torch.float16,True,True,g=g)

    def _case(self,dtype,rowwise,recheck,g):
        import triton as tr
        from lighthead.bounds.screening.norm_int8 import quantize_norms,emit_norm_int8,restore_norm_bounds
        from lighthead.bounds.screening.kernels import initial_emit
        from lighthead.bounds.screening.sparse_mask import sparse_validate_mask
        from lighthead.integration.graph_runtime.conditional import capture_if
        dev='cuda';m,n=17,145
        gen=torch.Generator(device=dev).manual_seed(617)
        y=torch.randn((m,n),device=dev,generator=gen).to(dtype).contiguous()
        r=torch.rand((n,g),device=dev,generator=gen)*.15
        a=torch.rand((m,g),device=dev,generator=gen)*.7
        qn=torch.ones(n,device=dev);wn=qn.clone()
        hn=torch.ones(m,device=dev)
        sm=torch.zeros((m,n),device=dev,dtype=torch.bool);sm[:,0:2]=True
        seed=torch.arange(2,device=dev,dtype=torch.int64)[None,:].expand(m,2).contiguous()
        t=torch.full((m,),.25,device=dev)
        actual=torch.full((),m,device=dev,dtype=torch.int32)
        large=torch.zeros((),device=dev,dtype=torch.bool)
        rq,rs=quantize_norms(r)
        def buffers():
            return (torch.zeros((m,n),device=dev),torch.zeros((m,n),device=dev),
                    torch.zeros((m,n),device=dev,dtype=dtype),torch.zeros((m,n),device=dev,dtype=dtype),
                    torch.empty((m,n),device=dev,dtype=torch.int32),
                    torch.zeros(m,device=dev,dtype=torch.int32),
                    torch.zeros(m if rowwise else 1,device=dev,dtype=torch.int32),
                    torch.zeros_like(sm))
        ref=buffers();got=buffers()
        scratch=torch.empty_like(got[4]);coarse_count=torch.zeros_like(got[5])
        def original(b):
            zl,zh,lo,hi,ids,ct,bad,mask=b
            ct.zero_();bad.zero_()
            initial_emit[(tr.cdiv(n,64),m)](y,qn,wn,r,a,hn,zl,zh,lo,hi,sm,t,ids,ct,bad,
                n,g,tr.next_power_of_2(g),1e-5,64,False,rowwise,mask,
                ActualM=actual,PAD_LO=True,SEED_MASK_ONLY=True,
                SPARSE_STORE=False,num_warps=4,enable_fp_fusion=False)
        def integer():
            zl,zh,lo,hi,ids,ct,bad,mask=got
            ct.zero_();bad.zero_()
            coarse_count.zero_()
            emit_norm_int8(y,qn,wn,hn,a,rq,rs,zl,zh,lo,hi,sm,t,
                           scratch if recheck else ids,coarse_count if recheck else ct,bad,mask,
                           1e-5,rowwise=rowwise,actual_m=actual,pad_lo=True,write_bounds=not recheck)
            if recheck:
                restore_norm_bounds(y,qn,wn,r,a,hn,zl,zh,lo,hi,t,seed,scratch,coarse_count,
                                    ids,ct,bad,1e-5,rowwise=rowwise,actual_m=actual)
        def execute(if_body):
            original(ref)
            if_body(~large,integer)
            if_body(large,lambda:original(got))
        side=torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):execute(lambda pred,body:body())
        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):execute(lambda pred,body:capture_if(graph,pred,body))
        for real,threshold,dense in ((17,.25,False),(13,.7,False),(17,-.1,False),
                                     (17,.25,True),(16,1.0,False)):
            actual.fill_(real);t.fill_(threshold);large.fill_(dense)
            graph.replay()
            self.assertFalse(bool(ref[6].any()));self.assertFalse(bool(got[6].any()))
            masks=[]
            for b in (ref,got):
                zl,zh,lo,hi,ids,ct,bad,mask=b
                counts=sparse_validate_mask(lo,hi,sm,t,mask,ids,ct,bad,2,rowwise=rowwise,actual_m=actual)
                self.assertFalse(bool(bad.any()))
                self.assertTrue(torch.equal(counts[:real],ct[:real]+2))
                self.assertFalse(bool(counts[real:].any()))
                masks.append(mask[:real].clone())
            # No old survivors lost; widened intervals possible.
            self.assertTrue(bool((~masks[0]|masks[1]).all()))
            live=masks[1]
            self.assertTrue(bool((got[2][:real][live]<=ref[2][:real][live]).all()))
            self.assertTrue(bool((got[3][:real][live]>=ref[3][:real][live]).all()))
            if dense or recheck:
                self.assertTrue(torch.equal(masks[0],masks[1]))
                self.assertTrue(torch.equal(ref[5][:real],got[5][:real]))
                for i in range(4):
                    self.assertTrue(torch.equal(ref[i][:real][live],got[i][:real][live]))
            if dense:
                self.assertTrue(torch.equal(ref[2][:real],got[2][:real]))
                self.assertTrue(torch.equal(ref[3][:real],got[3][:real]))
        # A bad activation norm must cause native fallback rather than
        # silently certifying the candidate list.
        large.fill_(False);actual.fill_(m)
        a[0:1].fill_(float('nan'))
        graph.replay()
        self.assertTrue(bool(got[6].any()))

if __name__=='__main__':unittest.main()
