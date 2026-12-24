"""A/B fused restoration against the original FP32 restore + residual planes."""
import unittest
try:
    import torch
    CUDA=torch.cuda.is_available()
except ImportError:
    CUDA=False


@unittest.skipUnless(CUDA,'CUDA required')
class FusedRestoreGPU(unittest.TestCase):
    def test_original_equivalence_graph(self):
        for dtype in (torch.float16,torch.bfloat16):
            for rowwise in (False,True):
                with self.subTest(dtype=dtype,rowwise=rowwise):
                    self._case(dtype,rowwise)

    def test_dynamic_head_small_and_large_k_replay(self):
        import torch.nn.functional as F
        from lighthead.native.lt_backend.head import NativeRescoreHead
        from lighthead.bounds.screening.norm_int8 import quantize_norms
        from lighthead.integration.graph_runtime.conditional import capture_if
        from lighthead.bounds.directed.head import norm

        dev='cuda';m,n,d,qg,ng,s=16,128,128,64,8,8
        # Synthetic exact dyadic coarse matrix; zero residual planes.
        # Avoid Humming construction: exercise the actual dynamic-head
        # graph branches, using otherwise identical data and seed GEMM.
        gen=torch.Generator(device=dev).manual_seed(84)
        x=(torch.randint(-4,5,(m,d),device=dev,generator=gen).float()/32).half()
        w=(torch.randint(-8,9,(n,d),device=dev,generator=gen).float()/16).half()
        y=F.linear(x,w);hn=norm(x);wn=norm(w);a=torch.zeros(m,ng,device=dev)
        def head(fused):
            h=object.__new__(NativeRescoreHead)
            h.w=w;h.n=n;h.d=d;h.g=qg;h.ng=ng;h.sample_k=4;h.acc=1e-5
            h.qn=wn;h.wn=wn;h.r0=torch.zeros(n,ng,device=dev)
            h.planes=[(torch.zeros(n,d//8,device=dev,dtype=torch.uint8),
                       torch.zeros(n,d//qg,device=dev,dtype=torch.float16),
                       h.r0,None,1,1.) for _ in range(3)]
            h.ctas=32;h.warps=4;h.pipeline='optimized';h.seed_backend='native'
            h.sparse_initial_store=True;h.norm_int8_recheck=True;h.fused_restore=fused
            h.norm_int8_metadata=quantize_norms(h.r0)
            h.coarse_and_norm=lambda *args,**kwargs:(x,y,hn,a,torch.zeros(1,device=dev,dtype=torch.int32))
            h.native_linear=F.linear
            return h
        ref=head(False);got=head(True)
        k=torch.full((m,),4,device=dev,dtype=torch.int32)
        actual=torch.full((),m,device=dev,dtype=torch.int32)
        def run(h,if_body):
            return h.candidates_dynamic(x,m*s,s,runtime_k=k,max_k=16,if_body=if_body,
                actual_m=actual,seed_mode='native')
        side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            run(ref,lambda pred,body:body());run(got,lambda pred,body:body())
        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            r=run(ref,lambda pred,body:capture_if(graph,pred,body))
            z=run(got,lambda pred,body:capture_if(graph,pred,body))
        for real,large in ((m,False),(m,True),(9,False),(9,True),(m,False)):
            actual.fill_(real);k.fill_(4)
            if large:k[0].fill_(12)
            graph.replay()
            self.assertEqual(bool(z['fused_restore'].item()),not large)
            self.assertFalse(bool(r['bad'].any()));self.assertFalse(bool(z['bad'].any()))
            self.assertTrue(torch.equal(r['mask'][:real],z['mask'][:real]))
            for key in ('initial','terminal','counts'):
                self.assertTrue(torch.equal(r[key],z[key]),key)
            live=r['mask'][:real]
            for key in ('lower','upper'):
                self.assertTrue(torch.equal(r[key][:real][live],z[key][:real][live]),key)

    def _case(self,dtype,rowwise):
        import triton as tr
        from lighthead.bounds.screening.norm_int8 import quantize_norms,emit_norm_int8,restore_norm_bounds
        from lighthead.bounds.screening.fused_restore import restore_refine
        from lighthead.core.metadata.kernels import refine_three
        from lighthead.bounds.screening.sparse_mask import sparse_validate_mask

        dev='cuda';m,n,d,g,qg,s=17,145,256,16,64,4
        gen=torch.Generator(device=dev).manual_seed(617)
        # Dyadic norms make reduction order immaterial; this isolates the
        # implementation from harmless outward-rounding tree differences.
        rand=lambda shape,high:torch.randint(0,high,shape,device=dev,generator=gen)
        hp=((rand((m,d),17).float()-8)/16).to(dtype)
        hp[0].zero_()
        # Construct one coherent weight decomposition. Independent random
        # radii are not a valid fixture: the original directed kernel will
        # correctly flag inconsistent interval intersections.
        base=(rand((n,d),17).float()-8)/32
        j=torch.arange(d,device=dev)
        payloads=[];digits=[]
        for _ in range(3):
            packed=rand((n,d//8),256).to(torch.uint8)
            scale=rand((n,d//qg),16).half()/256
            sign=((packed[:,j//8].int()>>(j%8))&1)*2-1
            digit=sign.float()*scale[:,j//qg].float()
            payloads.append((packed,scale));digits.append(digit)
        # Group size is 16: 4*max(abs(group)) is a dyadic upper bound
        # on its L2 norm. Each successive residual radius describes the
        # actual remaining planes, keeping all intervals valid.
        def group_bound(v):
            return v.float().reshape(v.shape[0],g,d//g).abs().amax(dim=2)*4
        a=group_bound(hp)
        residual=sum(digits)
        r=group_bound(residual)
        planes=[(*payloads[i],group_bound(sum(digits[i+1:],torch.zeros_like(base)))) for i in range(3)]
        stock=base+residual
        hn=hp.float().abs().amax(dim=1)*16
        qn=base.abs().amax(dim=1)*16
        wn=stock.abs().amax(dim=1)*16
        # All products are dyadic and FP64 sums exact in this domain.
        # Native-style 16-bit round-to-nearest-even endpoints are compared
        # to independently computed exact rounded logits.
        y=(hp.double()@base.double().T).to(dtype)
        exact=(hp.double()@stock.double().T).to(dtype)
        seed=torch.arange(s,device=dev,dtype=torch.int64)[None,:].expand(m,s).contiguous()
        sm=torch.zeros((m,n),device=dev,dtype=torch.bool);sm[:,:s]=True
        t=torch.full((m,),.25,device=dev);t[0]=0.
        # All logits in row zero are exactly zero: cutoff equality must
        # survive every plane (including nonseed IDs).
        actual=torch.full((),m,device=dev,dtype=torch.int32)
        rq,rs=quantize_norms(r)
        ctas=32;acc=1e-5
        def buffers():
            return dict(zl=torch.zeros((m,n),device=dev),zh=torch.zeros((m,n),device=dev),
                lo=torch.full((m,n),float('nan'),device=dev,dtype=dtype),
                hi=torch.full((m,n),float('nan'),device=dev,dtype=dtype),
                src=torch.empty((m,n),device=dev,dtype=torch.int32),
                dst=torch.empty((m,n),device=dev,dtype=torch.int32),
                coarse=torch.zeros(m,device=dev,dtype=torch.int32),
                initial=torch.zeros(m,device=dev,dtype=torch.int32),
                terminal=torch.zeros(m,device=dev,dtype=torch.int32),
                bad=torch.zeros(m if rowwise else 1,device=dev,dtype=torch.int32),
                mask=torch.zeros_like(sm))
        ref=buffers();got=buffers();coarse_ids=torch.empty_like(ref['src'])
        def coarse(b,ids):
            for key in ('coarse','initial','terminal','bad'):
                b[key].zero_()
            emit_norm_int8(y,qn,wn,hn,a,rq,rs,b['zl'],b['zh'],b['lo'],b['hi'],sm,t,
                ids,b['coarse'],b['bad'],b['mask'],acc,rowwise=rowwise,actual_m=actual,
                write_bounds=False)
        def original():
            coarse(ref,coarse_ids)
            restore_norm_bounds(y,qn,wn,r,a,hn,ref['zl'],ref['zh'],ref['lo'],ref['hi'],
                t,seed,coarse_ids,ref['coarse'],ref['src'],ref['initial'],ref['bad'],
                acc,rowwise=rowwise,actual_m=actual)
            p=[v for plane in planes for v in plane]
            bad=ref['bad']
            refine_three[(ctas,m)](hp,a,hn,ref['src'],ref['initial'],*p,wn,ref['zl'],ref['zh'],
                ref['lo'],ref['hi'],t,ref['dst'],ref['terminal'],bad,bad,bad,bad,bad,bad,bad,bad,bad,
                n,d,qg,g,acc,tr.next_power_of_2(d),tr.next_power_of_2(g),ctas,False,3,rowwise,False,
                ActualM=actual,num_warps=4,enable_fp_fusion=False)
        def fused():
            coarse(got,got['src'])
            restore_refine(hp,a,hn,y,qn,wn,r,seed,got['src'],got['coarse'],planes,
                got['zl'],got['zh'],got['lo'],got['hi'],t,got['initial'],got['dst'],
                got['terminal'],got['bad'],acc,qg,ctas,4,rowwise=rowwise,actual_m=actual)
        def execute():
            original();fused()
            for b in (ref,got):
                b['counts']=sparse_validate_mask(b['lo'],b['hi'],sm,t,b['mask'],b['dst'],
                    b['terminal'],b['bad'],s,rowwise=rowwise,actual_m=actual)
        side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):execute()
        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):execute()
        for real,threshold in ((17,.25),(1,.25),(0,.25),(16,-.3),(17,1.),(17,.25)):
            actual.fill_(real);t.fill_(threshold);t[0]=0.;graph.replay()
            self.assertFalse(bool(ref['bad'].any()),f'original bad={ref["bad"].tolist()} real={real} cutoff={threshold}')
            self.assertFalse(bool(got['bad'].any()),f'fused bad={got["bad"].tolist()} real={real} cutoff={threshold}')
            for key in ('coarse','initial','terminal','counts'):
                self.assertTrue(torch.equal(ref[key],got[key]),key)
            self.assertTrue(torch.equal(ref['mask'][:real],got['mask'][:real]))
            live=ref['mask'][:real]
            for key in ('zl','zh','lo','hi'):
                self.assertTrue(torch.equal(ref[key][:real][live],got[key][:real][live]),key)
            if real:
                self.assertTrue(bool(got['mask'][0,s]))
                # Independent correctness oracle: no token at or above the
                # cutoff was pruned, and every live interval encloses the
                # actual exact rounded logit.
                z=exact[:real]
                self.assertTrue(bool(((z<t[:real,None])|live).all()))
                self.assertTrue(bool(((z[live]>=got['lo'][:real][live])&
                                      (z[live]<=got['hi'][:real][live])).all()))
            for row in range(real):
                c=int(got['terminal'][row].item())
                self.assertTrue(torch.equal(ref['dst'][row,:c].sort().values,got['dst'][row,:c].sort().values))
        # Coarse invalidity still poisons the affected row (or full batch).
        actual.fill_(m);a[0].fill_(float('nan'));graph.replay()
        self.assertTrue(bool(got['bad'].any()))


if __name__=='__main__':unittest.main()
