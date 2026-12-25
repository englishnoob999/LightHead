"""GPU test: outward seed intervals and threshold contain stock F.linear."""
import unittest
try:
    import torch
except ImportError:torch=None

@unittest.skipUnless(torch is not None and torch.cuda.is_available(),"CUDA required")
class TestSeedBounds(unittest.TestCase):
    def test_stock(self):
        from .seed_rescore import directed_seed_bounds
        from lighthead.bounds.directed.head import norm
        import torch.nn.functional as F
        for dtype in (torch.float16,torch.bfloat16):
            with self.subTest(dtype=dtype):
                device='cuda';m,n,d,s=8,32,256,8
                # Exactly representable small integers, within the guarded BF16
                # domain; use a conservative FP32 accumulation allowance.
                x=torch.randint(-3,4,(m,d),device=device).to(dtype)
                w=torch.randint(-3,4,(n,d),device=device).to(dtype)
                seed=torch.stack([torch.randperm(n,device=device)[:s] for _ in range(m)])
                sv=torch.empty((m,s),device=device);sl=torch.empty_like(sv);su=torch.empty_like(sv)
                t=torch.empty(m,device=device);sm=torch.zeros((m,n),device=device,dtype=torch.bool)
                bad=torch.zeros(m,device=device,dtype=torch.int32)
                directed_seed_bounds(x,w,seed,norm(x),norm(w),sv,sl,su,t,sm,bad,3,0.001,rowwise=True)
                stock=F.linear(x,w).float().gather(1,seed)
                self.assertTrue(bool((bad==0).all()))
                self.assertTrue(bool(((sl<=stock)&(stock<=su)).all()))
                self.assertTrue(bool((t<=stock.topk(3,dim=1).values[:,2]).all()))
                self.assertTrue(bool(torch.isnan(sv).all()))
                self.assertTrue(bool(sm.gather(1,seed).all()))

    def test_shared_seed_stage_fixed_dynamic_split_and_directed_replay(self):
        from types import SimpleNamespace
        from .seed_stage import select_seed_ids,project_seed_bounds,finalize_seed_cutoff
        from lighthead.bounds.directed.head import norm
        from lighthead.integration.graph_runtime.lifecycle import warmup_stream,capture_branches
        import torch.nn.functional as F
        dev='cuda';m,n,d,s=8,32,256,8
        x=torch.randint(-2,3,(m,d),device=dev).to(torch.float16)
        w=torch.randint(-2,3,(n,d),device=dev).to(torch.float16)
        head=SimpleNamespace(n=n,w=w,wn=norm(w),sample_k=3,acc=0.001,seed_backend='torch',
            native_linear=F.linear,
            seed_weights=lambda c,d,x:torch.empty((c,d),device=x.device,dtype=x.dtype),
            dense_mask=lambda name,m,n,dev,clear:torch.zeros((m,n),device=dev,dtype=torch.bool))
        k=torch.full((m,),3,device=dev,dtype=torch.int32)
        for dynamic,mode,split in ((False,'native',False),(True,'native',False),
                                  (True,'native',True),(True,'directed',False)):
            with self.subTest(dynamic=dynamic,mode=mode,split=split):
                q=4 if split else m;cap=q*s
                bad=torch.zeros(m if dynamic else 1,device=dev,dtype=torch.int32)
                def run():
                    bad.zero_()
                    seed=select_seed_ids(head,F.linear(x,w),m,s)
                    out=project_seed_bounds(head,x,seed,norm(x),bad,cap,s,mode,
                        dynamic=dynamic,rows_per_seed_gemm=q,runtime_k=k if dynamic else None,rowwise=dynamic)
                    finalize_seed_cutoff(head,out[3],bad,None)
                    return seed,out
                with warmup_stream(x.device) as side:run()
                graph=torch.cuda.CUDAGraph()
                with capture_branches(graph):seed,out=run()
                for _ in range(2):
                    x.copy_(torch.randint(-2,3,x.shape,device=dev).to(x.dtype))
                    graph.replay()
                    sv,lo,hi,cut,mask,_keepalive=out
                    stock=F.linear(x,w).float().gather(1,seed)
                    self.assertTrue(bool((bad==0).all()))
                    self.assertTrue(bool(((lo<=stock)&(stock<=hi)).all()))
                    self.assertTrue(bool((cut<=stock.topk(3,dim=1).values[:,2]).all()))
                    self.assertTrue(bool(mask.gather(1,seed).all()))
                    if mode=='native':self.assertTrue(torch.equal(sv,stock))
                    else:self.assertTrue(bool(torch.isnan(sv).all()))
                # Release capture before changing route and memory pools.
                del graph,out,seed

if __name__=='__main__':unittest.main()
