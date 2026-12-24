"""GPU graph regression: a second proof only consumes unresolved full lists."""
import unittest
from types import SimpleNamespace as NS
try:
    import torch
    CUDA=torch.cuda.is_available()
except ImportError:
    CUDA=False


@unittest.skipUnless(CUDA,'CUDA required')
class MidTokenGPU(unittest.TestCase):
    def test_initial_and_middle_proofs_merge_and_reset(self):
        from .initial_certificate import InitialCertificate
        dev='cuda';m,n,d=4,8,256
        x=torch.ones((m,d),device=dev,dtype=torch.float16)
        vec=lambda v,dt:torch.full((m,),v,device=dev,dtype=dt)
        samp=NS(dynamic=True,temp=.6,p=1.,fp64=False,
            K=vec(1,torch.int32),P=vec(1.,torch.float32),
            mapping=torch.arange(m,device=dev,dtype=torch.int32),
            temperature=vec(.6,torch.float32),seeds=vec(117,torch.int64),
            pos=vec(4,torch.int64),force=torch.tensor(False,device=dev),
            token=vec(0,torch.int64))
        p=NS(m=m,n=n,seed_count=1,sampler=samp,
            stats_m=torch.tensor(3,device=dev,dtype=torch.int32),
            force=torch.tensor(False,device=dev),
            enabled=torch.tensor([True],device=dev))
        probe=InitialCertificate(p,x,cap=8,early_exit=True,mid_cap=8)
        seed=torch.zeros((m,1),device=dev,dtype=torch.int64)
        sl=torch.full((m,1),10.,device=dev);su=sl.clone()
        t=vec(10.,torch.float32)
        sm=torch.zeros((m,n),device=dev,dtype=torch.bool);sm[:,0]=True
        ids=torch.full((m,n),-1,device=dev,dtype=torch.int32);ids[1:3,0]=1
        initial_count=torch.tensor([0,1,1,0],device=dev,dtype=torch.int32)
        # First refinement removes the uncertain competitor of row 1 only.
        mid_count=torch.tensor([0,0,1,0],device=dev,dtype=torch.int32)
        lo=torch.zeros((m,n),device=dev);hi=torch.full_like(lo,20.)
        bad=torch.zeros(1,device=dev,dtype=torch.int32)
        def execute():
            early=probe.initial(x,seed,sl,su,t,sm,ids,initial_count,lo,hi,bad,False)
            combined=probe.after_first(x,seed,sl,su,t,sm,ids,mid_count,lo,hi,bad,False,early)
            probe.finish()
            return combined
        side=torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):execute()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):done,tokens=execute()
        probe.reset();g.replay()
        self.assertEqual(probe.done.tolist(),[True,False,False,False])
        self.assertEqual(probe.mid_probe.done.tolist(),[False,True,False,False])
        self.assertEqual(done.tolist(),[True,True,False,False])
        self.assertEqual(tokens[:2].tolist(),[0,0])
        stats=probe.summary()
        self.assertEqual((stats['rows'],stats['proven'],stats['mid_attempted'],stats['mid_proven']), (3,1,2,1))
        self.assertEqual((stats['token_mismatch'],stats['mid_token_mismatch']),(0,0))
        self.assertEqual(bad.item(),0)
        # Neither projection changes the input lists or production bad flags.
        self.assertEqual(initial_count.tolist(),[0,1,1,0])
        self.assertEqual(mid_count.tolist(),[0,0,1,0])
        p.force.fill_(True);probe.reset();g.replay()
        self.assertFalse(bool(done.any().item()))
        self.assertEqual(probe.summary()['mid_proven'],0)
        p.force.zero_();probe.reset();g.replay()
        self.assertEqual(done.tolist(),[True,True,False,False])

if __name__=='__main__':unittest.main()
