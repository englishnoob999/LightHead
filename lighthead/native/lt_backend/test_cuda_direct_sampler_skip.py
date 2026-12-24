"""Conditional graph regression for the optional all-direct compact skip."""
import unittest
try:
    import torch
    CUDA=torch.cuda.is_available()
except ImportError:
    CUDA=False


@unittest.skipUnless(CUDA,'requires CUDA and installed native vLLM sampler')
class DirectSamplerSkipGPU(unittest.TestCase):
    def check_paths(self,dynamic):
        from lighthead.sampling.sampler import BatchSampler
        from lighthead.integration.graph_runtime.conditional import capture_if
        device='cuda';m,n,c=4,16,4
        g=torch.cuda.CUDAGraph()
        if not hasattr(g,'begin_capture_to_if_node'):
            self.skipTest('conditional CUDA graph unavailable')
        s=BatchSampler(m,n,c,device,2,1.,.6,dynamic=dynamic,dtype=torch.float16)
        s.actual_m=torch.full((),m,device=device,dtype=torch.int32)
        s.direct_done=torch.ones(m,device=device,dtype=torch.bool)
        s.direct_tokens=torch.zeros(m,device=device,dtype=torch.int64)
        s.seeds.copy_(torch.arange(m,device=device,dtype=torch.int64)*17+11)
        s.pos.copy_(torch.arange(m,device=device,dtype=torch.int64)+23)
        keys=torch.full((m,c),n,device=device,dtype=torch.int32)
        keys[:,:2]=torch.tensor([3,7],device=device,dtype=torch.int32)
        vals=torch.full((m,c),-torch.inf,device=device,dtype=torch.float16)
        vals[:,:2]=torch.tensor([8.,1.],device=device,dtype=torch.float16)
        stock=torch.full((m,n),-4.,device=device,dtype=torch.float16)
        stock[:,3]=8.;stock[:,7]=1.
        head=torch.tensor(True,device=device)
        s.native(stock)
        reference=s.token.clone()
        s.direct_tokens.copy_(reference)
        def execute(if_body):
            s.execute(keys,vals,head,stock,lambda:stock,if_body,
                      compact_dense=True,skip_all_direct=True)
            s.restore_direct_tokens()
        side=torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):execute(lambda pred,body:body())
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        with torch.cuda.graph(g):execute(lambda pred,body:capture_if(g,pred,body))
        def run(done,actual,good,force,skip):
            s.direct_done.copy_(torch.tensor(done,device=device))
            s.actual_m.fill_(actual);head.fill_(good);s.force.fill_(force)
            s.scaled.fill_(12345.)
            g.replay()
            self.assertTrue(torch.equal(s.token[:actual],reference[:actual]))
            self.assertEqual(bool((s.scaled==12345.).all().item()),skip)
            if skip:
                self.assertEqual(s.route.item(),0)
                self.assertTrue(bool(s.good.all().item()))
                self.assertEqual(s.reason.tolist(),[0]*m)
                self.assertTrue(bool(torch.isposinf(s.threshold).all().item()))
        run([True]*m,4,True,False,True)
        run([True,False,True,False],4,True,False,False)
        run([True,True,False,False],2,True,False,True)
        run([False]*m,4,False,False,False)
        run([False]*m,4,True,True,False)
        run([True]*m,4,True,False,True)

    def test_fixed(self):
        self.check_paths(False)

    def test_dynamic(self):
        self.check_paths(True)

if __name__=='__main__':unittest.main()
