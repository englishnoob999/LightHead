"""Mixed-schedule eligibility and CUDA Graph replay with changing real M."""
import unittest
from types import SimpleNamespace as NS
from lighthead.sampling.policy import Policy,MIXED_SCHEDULE,serving_rows


def params(**kw):
    p=dict(top_k=20,top_p=.95,temperature=.6,seed=42,min_p=0,
           repetition_penalty=1,frequency_penalty=0,presence_penalty=0,
           min_tokens=0,logprobs=None,prompt_logprobs=None,n=1)
    p.update(kw)
    return NS(**p)


def new(rid,**kw):
    return NS(req_id=rid,prompt_token_ids=list(range(128)),sampling_params=params(**kw))


def schedule(new_rows=(),cached=(),counts=None,drafts=None,finished=()):
    return NS(finished_req_ids=list(finished),scheduled_new_reqs=list(new_rows),
              scheduled_cached_reqs=NS(req_ids=[r[0] for r in cached],
                num_computed_tokens=[r[1] for r in cached],num_output_tokens=[r[2] for r in cached]),
              num_scheduled_tokens=counts or {},scheduled_spec_decode_tokens=drafts or {})


class MixedPrefill(unittest.TestCase):
    def test_mixed_and_chunked_prefill(self):
        for enabled in (False,True):
            p=Policy(20,.95,.6,allow_mixed=enabled)
            want=MIXED_SCHEDULE if enabled else 0
            self.assertEqual(p.update(schedule([new('a')],counts={'a':128})),want)
            self.assertEqual(p.update(schedule([new('b')],[('a',128,1)],{'a':1,'b':64})),want)
            self.assertEqual(p.update(schedule([],[('a',129,2),('b',64,0)],{'a':1,'b':64})),want)
            self.assertEqual(p.update(schedule([],[('a',130,3),('b',128,0)],{'a':1,'b':1})),want)
            self.assertEqual(p.update(schedule([],[('a',131,4),('b',129,1)],{'a':1,'b':1})),2)
            self.assertEqual(serving_rows(NS(logits_indices=NS(numel=lambda:2),num_tokens=65)),2)

    def test_ineligible_and_unknown_requests_still_bypass(self):
        p=Policy(20,.95,.6,allow_mixed=True)
        p.update(schedule([new('a')],counts={'a':128}))
        for kw in ({'prompt_logprobs':1},{'logprobs':1},{'seed':None},{'top_k':40},
                   {'repetition_penalty':1.1},{'logit_bias':{1:5}}):
            self.assertEqual(p.update(schedule([new('b',**kw)],[('a',128,1)],{'a':1,'b':64})),0)
        self.assertEqual(p.update(schedule([new('b')],[('a',128,1)],{'a':1,'b':64},drafts={'a':[1]})),0)
        self.assertEqual(p.update(schedule([],[('unknown',128,1)],{'unknown':4})),0)
        self.assertEqual(p.update(schedule([],[('a',128,1)],{'a':1,'other':1})),0)
        self.assertEqual(p.update(schedule([],[('a',128,1)],{'a':1},finished=['a'])),0)


class ActiveRowsCUDA(unittest.TestCase):
    def cuda(self):
        try:
            import torch
            import triton
        except ImportError:self.skipTest('requires torch/Triton')
        if not torch.cuda.is_available():self.skipTest('requires CUDA')
        return torch

    def capture(self,torch,fn):
        side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):fn()
        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):fn()
        return graph

    def test_mask_union_pack_changing_m(self):
        torch=self.cuda()
        from lighthead.bounds.screening.kernels import initial_emit,validate_mask,validate_meta,union_compact
        from lighthead.core.metadata.kernels import pack_union
        q,n,d=4,32,32;dev='cuda'
        actual=torch.full((),q,device=dev,dtype=torch.int32)
        y=torch.arange(n,device=dev,dtype=torch.float16).repeat(q,1)
        z=torch.zeros(n,device=dev);r=torch.zeros((n,1),device=dev)
        an=torch.zeros((q,1),device=dev);hn=torch.ones(q,device=dev)
        zl=torch.empty((q,n),device=dev);zh=torch.empty_like(zl);lo=torch.empty_like(zl);hi=torch.empty_like(zl)
        sm=torch.zeros((q,n),device=dev,dtype=torch.bool);sm[:,0]=True
        threshold=torch.full((q,),20.,device=dev)
        mask=torch.ones_like(sm);ids=torch.empty((q,n),device=dev,dtype=torch.int32)
        count=torch.zeros(q,device=dev,dtype=torch.int32);retained=torch.zeros_like(count)
        bad=torch.zeros(1,device=dev,dtype=torch.int32);union=torch.empty(n,device=dev,dtype=torch.int32);uc=torch.zeros_like(bad)
        x=torch.zeros((q,d),device=dev,dtype=torch.float16);sl=torch.zeros((q,1),device=dev);su=torch.zeros_like(sl)
        vals=torch.ones((q,n),device=dev,dtype=torch.float16)
        keys=torch.empty((q,n),device=dev,dtype=torch.int32);out=torch.empty_like(vals)
        def step():
            bad.zero_();count.zero_();retained.zero_();uc.zero_()
            # Poison candidate masks so stale padding would pollute the union.
            mask.fill_(True)
            initial_emit[(1,q)](y,z,z,r,an,hn,zl,zh,lo,hi,sm,threshold,ids,count,bad,n,1,1,0.,32,False,ActualM=actual,num_warps=4,enable_fp_fusion=False)
            validate_mask[(1,q)](lo,hi,sm,threshold,mask,retained,bad,n,32,ActualM=actual,num_warps=4)
            validate_meta[(q,)](x,sl,su,threshold,count,count,retained,bad,n,d,1,32,2,ActualM=actual,num_warps=4)
            union_compact[(1,)](mask,union,uc,bad,n,q,q,n,32,ActualM=actual,num_warps=4)
            pack_union[(1,q)](union,uc,vals,mask,keys,out,bad,n,n,n,32,ActualM=actual,num_warps=4)
        graph=self.capture(torch,step)
        for m in (2,4,1,3,4):
            actual.fill_(m);y.copy_(torch.arange(n,device=dev,dtype=y.dtype).repeat(q,1));x.zero_()
            y[m:].fill_(float('nan'));x[m:].fill_(float('nan'))
            graph.replay()
            self.assertEqual(bad.item(),0)
            self.assertEqual(uc.item(),13)
            self.assertEqual(count.tolist(),[12]*m+[0]*(q-m))
            self.assertEqual(retained.tolist(),[13]*m+[0]*(q-m))
            expected={0,*range(20,32)}
            for row in keys[:m].tolist():self.assertEqual(set(row)-{n},expected)
            self.assertTrue(bool((keys[m:]==n).all()))
            self.assertTrue(bool(torch.isneginf(out[m:]).all()))

    def test_sampler_neutral_padding_and_replay(self):
        torch=self.cuda()
        try:
            from lighthead.sampling.sampler_kernels import certify_rows,sample_rows
        except ImportError:self.skipTest('requires vLLM sampler kernels')
        q,n,cap=4,64,32;dev='cuda'
        actual=torch.full((),q,device=dev,dtype=torch.int32)
        keys=torch.arange(cap,device=dev,dtype=torch.int32).repeat(q,1)
        v=torch.arange(cap,device=dev,dtype=torch.float32).repeat(q,1)
        threshold=torch.empty(q,device=dev);good=torch.empty(q,device=dev,dtype=torch.bool)
        reason=torch.empty(q,device=dev,dtype=torch.int32);out=torch.empty(q,device=dev,dtype=torch.int64)
        head=torch.ones((),device=dev,dtype=torch.bool);force=torch.zeros_like(head)
        mapping=torch.arange(q,device=dev,dtype=torch.int32);seed=torch.arange(q,device=dev,dtype=torch.int64);pos=torch.zeros_like(seed)
        def step():
            out.fill_(-1)
            certify_rows[(q,)](v,keys,head,force,threshold,good,reason,cap,n,2,1.,0.,cap,ActualM=actual,num_warps=4,enable_fp_fusion=False)
            sample_rows[(q,)](v,keys,threshold,good,mapping,seed,pos,out,cap,n,cap,False,ActualM=actual,num_warps=4)
        graph=self.capture(torch,step)
        graph.replay();reference=out.clone()
        for m in (1,3,2,4):
            actual.fill_(m);keys.copy_(torch.arange(cap,device=dev,dtype=keys.dtype).repeat(q,1));v.copy_(torch.arange(cap,device=dev,dtype=v.dtype).repeat(q,1))
            keys[m:].fill_(-99);v[m:].fill_(float('nan'))
            graph.replay()
            self.assertTrue(bool(good.all()));self.assertEqual(reason.tolist(),[0]*q)
            self.assertTrue(torch.equal(out[:m],reference[:m]))
            self.assertTrue(bool((out[m:]==-1).all()))
        keys[0].fill_(-99);actual.fill_(1);graph.replay()
        self.assertEqual(reason.tolist(),[4,0,0,0])
        self.assertEqual(good.tolist(),[False,True,True,True])


if __name__=='__main__':unittest.main()
