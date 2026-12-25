import unittest
try:
    import torch
    CUDA=torch.cuda.is_available()
except ImportError:
    CUDA=False


@unittest.skipUnless(CUDA,'CUDA required')
class UncertainProfileGPU(unittest.TestCase):
    def test_finalize_graph_diagnostic_does_not_modify_outputs(self):
        from .stochastic_direct import _finalize
        m,c,n,s=3,4,16,2
        dev='cuda'
        ids=torch.tensor([[1,2,3,4],[1,2,3,4],[1,2,3,4]],device=dev,dtype=torch.int32)
        lo=torch.tensor([[9.,8.,7.,0.],[9.,8.,7.,0.],[9.,8.,7.,0.]],device=dev)
        hi=torch.tensor([[9.,8.,7.5,0.],[9.,8.5,8.,0.],[9.,8.,7.,0.]],device=dev)
        terminal=torch.full((m,),2,device=dev,dtype=torch.int32)
        count=torch.full((m,),4,device=dev,dtype=torch.int32)
        screen=torch.zeros(m,device=dev,dtype=torch.int32);screen[2:3].fill_(1)
        force=torch.zeros((),device=dev,dtype=torch.bool)
        enabled=torch.ones(1,device=dev,dtype=torch.bool)
        k=torch.full((m,),2,device=dev,dtype=torch.int32)
        def run(diag):
            out=torch.empty_like(ids);raw=torch.empty_like(lo,dtype=torch.float16)
            bad=torch.empty_like(terminal);emitted=torch.empty_like(bad)
            _finalize[(m,)](ids,lo,hi,terminal,count,screen,force,enabled,out,raw,bad,k,emitted,
                             n,s,c,c,True,Diag=diag,num_warps=4)
            return out,raw,bad,emitted
        diag=torch.empty((m,2),device=dev,dtype=torch.int32)
        ref=run(None)
        run(diag);torch.cuda.synchronize()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):got=run(diag)
        g.replay()
        for a,b in zip(ref,got):self.assertTrue(torch.equal(a,b))
        self.assertEqual(diag.tolist(),[[1,4],[1,4],[0,0]])
        screen.fill_(1);g.replay()
        self.assertEqual(diag.tolist(),[[0,0],[0,0],[0,0]])
