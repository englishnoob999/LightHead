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

    def test_fast_interval_corners_and_replay(self):
        import itertools
        from .initial_certificate import InitialCertificate
        from vllm.v1.worker.gpu.sample.gumbel import apply_temperature,gumbel_sample
        from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
        dev='cuda';m,n,d,sc=32,8,256,4
        gen=torch.Generator(device=dev).manual_seed(277)
        def vec(vals,dtype):return torch.tensor(vals,device=dev,dtype=dtype)
        x=torch.ones((m,d),device=dev,dtype=torch.float16)
        raw=torch.randn((m,n),generator=gen,device=dev)*2
        raw[0].copy_(vec([12,4,3,2,1,0,-1,-2],torch.float32))
        raw[1].fill_(0.)
        # Seed IDs are not always the true highest values. For half the
        # rows, choose the top approximate values as seeds.
        seed=raw.topk(sc,dim=1).indices
        seed[16:].copy_(torch.arange(sc,device=dev).expand(16,sc))
        sl=(raw-.04).half().float();su=(raw+.04).half().float()
        sl[1].fill_(-100.);su[1].fill_(100.)
        sm=torch.zeros((m,n),device=dev,dtype=torch.bool).scatter_(1,seed,True)
        ids=torch.where(sm,n,torch.arange(n,device=dev)[None,:]).sort(dim=1).values.int()
        count=torch.full((m,),n-sc,device=dev,dtype=torch.int32)
        samp=NS(dynamic=True,temp=.6,p=.95,fp64=False,
            K=vec([1,2,3,4]*8,torch.int32),P=vec([.95,.6,.95,.8]*8,torch.float32),
            mapping=torch.arange(m,device=dev,dtype=torch.int32),
            temperature=vec([.6,1.,.8,1.5]*8,torch.float32),
            seeds=torch.arange(m,device=dev,dtype=torch.int64)+1270000,
            pos=torch.arange(m,device=dev,dtype=torch.int64)+19,
            force=torch.tensor(False,device=dev),token=torch.zeros(m,device=dev,dtype=torch.int64))
        p=NS(m=m,n=n,seed_count=sc,sampler=samp,
            stats_m=torch.tensor(m,device=dev,dtype=torch.int32),
            force=torch.tensor(False,device=dev),enabled=torch.tensor([True],device=dev))
        # Keep all nonseed candidates; a very loose threshold is always safe.
        t=torch.full((m,),-1000.,device=dev);bad=torch.zeros(1,device=dev,dtype=torch.int32)
        seed_lo=sl.gather(1,seed);seed_hi=su.gather(1,seed)
        probe=InitialCertificate(p,x,cap=n,fast=True,early_exit=True)
        def run():
            return probe.initial(x,seed,seed_lo,seed_hi,t,sm,ids,count,sl,su,bad,False)
        for fp64 in (False,True):
            samp.fp64=fp64
            done,tokens=run()
            self.assertTrue(bool(done[0]))
            self.assertFalse(bool(done[1]))
            self.assertGreater(int(done.sum()),2)
            for bits in itertools.product((False,True),repeat=n):
                raw_point=torch.where(vec(bits,torch.bool),su,sl)
                apply_temperature(raw_point,samp.mapping,samp.temperature)
                masked=apply_top_k_top_p_pytorch(raw_point,samp.K,samp.P,allow_cpu_sync=False)
                ref=gumbel_sample(masked,samp.mapping,samp.temperature,samp.seeds,samp.pos,
                                  apply_temperature=False,is_drafting=False,use_fp64=fp64)
                self.assertTrue(torch.equal(tokens[done],ref.reshape(-1)[done]))
        # A duplicate nonseed must be rejected using the packed bitset.
        ids[0,1:2].copy_(ids[0,0:1])
        # Replays must clear the seen bitset and all previous proof flags.
        g=torch.cuda.CUDAGraph()
        side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):run()
        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
        with torch.cuda.graph(g):run()
        g.replay()
        self.assertFalse(bool(probe.done[0]))
        self.assertFalse(bool(probe.done[1]))
        p.force.fill_(True);g.replay()
        self.assertFalse(bool(probe.done.any()))
        p.force.zero_();p.stats_m.fill_(1)
        ids[0].copy_(torch.where(sm[0],n,torch.arange(n,device=dev)).sort().values.int())
        g.replay()
        self.assertTrue(bool(probe.done[0]))
        self.assertFalse(bool(probe.done[1:].any()))
        self.assertTrue(torch.equal(count,torch.full_like(count,n-sc)))

if __name__=='__main__':unittest.main()
