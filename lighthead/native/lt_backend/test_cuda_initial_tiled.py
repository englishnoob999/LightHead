"""Multi-tile initial proof vs monolithic/native; duplicate and replay guards."""
import unittest
from types import SimpleNamespace as NS
try:
    import torch
    CUDA=torch.cuda.is_available()
except ImportError:
    CUDA=False


@unittest.skipUnless(CUDA,'CUDA required')
class InitialTiledGPU(unittest.TestCase):
    def test_multi_tile_support_and_replay(self):
        from .initial_certificate import InitialCertificate
        from vllm.v1.worker.gpu.sample.gumbel import apply_temperature,gumbel_sample
        from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
        m,n,s,d,cap=8,512,32,256,384;dev='cuda'
        gen=torch.Generator(device=dev).manual_seed(1551)
        x=torch.ones((m,d),device=dev,dtype=torch.float16)
        raw=torch.randn((m,n),generator=gen,device=dev)
        raw[:,s:]-=8.
        raw[0,0]=24.
        raw[1,0]=12.
        # Force a non-greedy seed winner opportunity and large loose list.
        raw[2,:s]=torch.linspace(2,0,s,device=dev)
        seed=torch.arange(s,device=dev,dtype=torch.int64).expand(m,s).contiguous()
        sm=torch.zeros((m,n),device=dev,dtype=torch.bool).scatter_(1,seed,True)
        ids=torch.arange(s,n,device=dev,dtype=torch.int32)
        ids=torch.cat((ids,torch.full((s,),-1,device=dev,dtype=torch.int32))).expand(m,n).clone()
        count=torch.full((m,),cap-s,device=dev,dtype=torch.int32)
        count[3]=400 # overflow, within vocabulary
        count[4]=100 # different tile occupancy
        count[5]=0
        # For omitted IDs ensure their actual upper bound falls below t.
        # Make the candidate list deliberately loose but valid.
        for r,c in enumerate(count.tolist()):raw[r,s+c:]=-100.
        lo=(raw-.04).half().float();hi=(raw+.04).half().float()
        t=torch.full((m,),-90.,device=dev)
        bad=torch.zeros(1,device=dev,dtype=torch.int32)
        samp=NS(dynamic=True,temp=.6,p=.95,fp64=False,
            K=torch.tensor([20,20,20,20,16,4,8,32],device=dev,dtype=torch.int32),
            P=torch.tensor([.95,.95,.99,.95,.7,1.,.8,.95],device=dev),
            mapping=torch.arange(m,device=dev,dtype=torch.int32),
            temperature=torch.tensor([.6,.8,1.,1.5,.7,.6,1.,.6],device=dev),
            seeds=torch.arange(m,device=dev,dtype=torch.int64)+1270000,
            pos=torch.arange(m,device=dev,dtype=torch.int64)+19,
            force=torch.tensor(False,device=dev),token=torch.zeros(m,device=dev,dtype=torch.int64))
        path=NS(m=m,n=n,seed_count=s,sampler=samp,
            stats_m=torch.tensor(m,device=dev,dtype=torch.int32),
            force=torch.tensor(False,device=dev),enabled=torch.tensor([True],device=dev))
        sl=lo.gather(1,seed);su=hi.gather(1,seed)
        mono=InitialCertificate(path,x,cap,fast=True)
        tiled=InitialCertificate(path,x,cap,fast=True,tile=128,early_exit=True)
        def run(probe):return probe.initial(x,seed,sl,su,t,sm,ids,count,lo,hi,bad,False)
        for fp64 in (False,True):
            samp.fp64=fp64
            run(mono);run(tiled)
            self.assertTrue(bool(tiled.done[0]))
            self.assertFalse(bool(tiled.done[3]))
            self.assertEqual(tiled.lower.shape,(m,s))
            self.assertEqual(tiled.tiled.nt,3)
            joint=tiled.done&mono.done
            self.assertTrue(torch.equal(tiled.tokens[joint],mono.tokens[joint]))
            # Endpoint and interior combinations, native RNG on original IDs.
            for mix in (0.,1.,.13,.5,.87):
                z=(lo+(hi-lo)*mix).half().float()
                apply_temperature(z,samp.mapping,samp.temperature)
                masked=apply_top_k_top_p_pytorch(z,samp.K,samp.P,allow_cpu_sync=False)
                ref=gumbel_sample(masked,samp.mapping,samp.temperature,samp.seeds,samp.pos,
                                  apply_temperature=False,is_drafting=False,use_fp64=fp64).reshape(-1)
                self.assertTrue(torch.equal(tiled.tokens[tiled.done],ref[tiled.done]))
        # Duplicate across different candidate CTAs must reject the row.
        saved=ids[0,128:129].clone()
        ids[0,128:129].copy_(ids[0,0:1])
        run(tiled);self.assertFalse(bool(tiled.done[0]));self.assertTrue(bool(tiled.bad[0]))
        g=torch.cuda.CUDAGraph();side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):run(tiled)
        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
        with torch.cuda.graph(g):run(tiled)
        g.replay();self.assertFalse(bool(tiled.done[0]))
        ids[0,128:129].copy_(saved);g.replay();self.assertTrue(bool(tiled.done[0]))
        path.stats_m.fill_(1);g.replay()
        self.assertTrue(bool(tiled.done[0]));self.assertFalse(bool(tiled.done[1:].any()))
        path.force.fill_(True);g.replay();self.assertFalse(bool(tiled.done.any()))
        path.force.zero_();bad.fill_(1);g.replay();self.assertFalse(bool(tiled.done.any()))
        bad.zero_();g.replay();self.assertTrue(bool(tiled.done[0]))


if __name__=='__main__':unittest.main()
