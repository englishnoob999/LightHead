"""Opt-in GPU test of the initial-screen diagnostic's conservative accounting."""
import unittest
from types import SimpleNamespace as NS
try:
    import torch
except ImportError:
    torch=None


@unittest.skipUnless(torch is not None and torch.cuda.is_available(),'CUDA required')
class InitialCertificateTests(unittest.TestCase):
    def test_bounded_initial_list_and_actual_rows(self):
        from .initial_certificate import InitialCertificate
        dev='cuda';m,n,d=4,8,256
        x=torch.ones((m,d),device=dev,dtype=torch.float16)
        shape=lambda value,dtype:torch.full((m,),value,device=dev,dtype=dtype)
        samp=NS(dynamic=True,temp=.6,p=1.,fp64=False,
            K=shape(1,torch.int32),P=shape(1.,torch.float32),
            mapping=torch.arange(m,device=dev,dtype=torch.int32),
            temperature=shape(.6,torch.float32),
            seeds=shape(117,torch.int64),pos=shape(4,torch.int64),
            force=torch.tensor(False,device=dev),token=shape(0,torch.int64))
        p=NS(m=m,n=n,seed_count=1,sampler=samp,
            stats_m=torch.tensor(3,device=dev,dtype=torch.int32),
            force=torch.tensor(False,device=dev),
            enabled=torch.tensor([True],device=dev))
        probe=InitialCertificate(p,x,cap=2)
        seed=torch.zeros((m,1),device=dev,dtype=torch.int64)
        sl=torch.full((m,1),10.,device=dev);su=sl.clone()
        t=shape(10.,torch.float32)
        sm=torch.zeros((m,n),device=dev,dtype=torch.bool);sm[:,0]=True
        ids=torch.full((m,n),-1,device=dev,dtype=torch.int32)
        ids[1,:2]=torch.tensor([1,2],device=dev,dtype=torch.int32)
        ids[2,0]=0  # illegal duplicate seed in terminal list
        count=torch.tensor([0,2,1,0],device=dev,dtype=torch.int32)
        lo=torch.full((m,n),10.,device=dev);hi=lo.clone()
        bad=torch.zeros(1,device=dev,dtype=torch.int32)
        probe.initial(x,seed,sl,su,t,sm,ids,count,lo,hi,bad,False)
        probe.finish()
        report=probe.summary()
        self.assertEqual([report[k] for k in ('rows','eligible','overflow','proven','token_mismatch','invalid')],[3,1,1,1,0,1])
        self.assertEqual(bad.item(),0)
        self.assertEqual(count.tolist(),[0,2,1,0])
        self.assertEqual(probe.done.tolist(),[True,False,False,False])
        probe.reset()
        self.assertEqual(probe.summary()['rows'],0)

if __name__=='__main__':unittest.main()
