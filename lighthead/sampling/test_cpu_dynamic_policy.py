import unittest
from types import SimpleNamespace as NS
from lighthead.sampling.policy import effective_parameters,safe,Policy,allowed,lower_cutoff,f32,serving_rows

def params(k=20,p=.95,t=.6,seed=None):
    return NS(top_k=k,top_p=p,temperature=t,seed=seed,min_p=0,repetition_penalty=1,frequency_penalty=0,presence_penalty=0,min_tokens=0,logprobs=None,prompt_logprobs=None,n=1)

class DynamicSamplingTests(unittest.TestCase):
    def test_request_parameters(self):
        for k,p,t in [(1,1.,.1),(5,.2,1.5),(20,.95,.6),(40,.9,2.),(128,1.,.05),(1000,.99,1.)]:
            self.assertEqual(effective_parameters(k,p,t),(k,f32(p),f32(t)))
            self.assertTrue(safe(params(k,p,t),20,.95,.6,dynamic=True))
        self.assertEqual(effective_parameters(-1,1.,0.),(1,1.,0.))
        self.assertTrue(safe(params(-1,1.,0.),20,.95,.6,dynamic=True))
        self.assertIsNone(effective_parameters(-1,.9,1.))
        self.assertIsNone(effective_parameters(129,.9,1.,128))
        self.assertFalse(safe(params(20,.95,.6),20,.95,.6))
        self.assertTrue(safe(params(20,.95,.6,42),20,.95,.6))
        self.assertFalse(safe(params(40,.95,.6,42),20,.95,.6))
    def test_device_admission_uses_replicated_scheduler_metadata(self):
        policies=[Policy(20,.95,.6,dynamic=True,allow_mixed=True,max_k=32,positive_temp_only=True) for _ in range(2)]
        for policy in policies:
            self.assertTrue(safe(params(20,.95,.6),20,.95,.6,True,max_k=32,positive_temp_only=True))
            self.assertFalse(safe(params(33,.95,.6),20,.95,.6,True,max_k=32,positive_temp_only=True))
            self.assertFalse(safe(params(20,.95,0.),20,.95,.6,True,max_k=32,positive_temp_only=True))
        def new(name,k,t):
            return NS(finished_req_ids=[],scheduled_new_reqs=[NS(req_id=name,prompt_token_ids=[1,2],sampling_params=params(k,.95,t))],
                scheduled_cached_reqs=NS(req_ids=[],num_computed_tokens=[],num_output_tokens=[]),
                num_scheduled_tokens={name:2},scheduled_spec_decode_tokens={})
        def cached(name):
            return NS(finished_req_ids=[],scheduled_new_reqs=[],
                scheduled_cached_reqs=NS(req_ids=[name],num_computed_tokens=[2],num_output_tokens=[1]),
                num_scheduled_tokens={name:1},scheduled_spec_decode_tokens={})
        for name,k,t,want in (('ok',20,.6,1),('large',33,.6,0),('greedy',20,0.,0)):
            for p in policies:p.update(new(name,k,t))
            self.assertEqual([p.update(cached(name)) for p in policies],[want,want])

    def test_bf16_device_admission_bounds_match_runtime(self):
        from lighthead.sampling.policy import MIXED_SCHEDULE
        bound=(2.**-20,2.**20)
        for t,want in ((.6,MIXED_SCHEDULE),(bound[0],MIXED_SCHEDULE),(bound[1],MIXED_SCHEDULE),
                       (2.**-21,0),(2.**21,0),(0.,0)):
            policies=[Policy(20,.95,.6,dynamic=True,allow_mixed=True,max_k=32,
                             positive_temp_only=True,temperature_range=bound) for _ in range(2)]
            step=NS(finished_req_ids=[],scheduled_new_reqs=[NS(req_id='x',prompt_token_ids=[1,2],sampling_params=params(t=t))],
                  scheduled_cached_reqs=NS(req_ids=[],num_computed_tokens=[],num_output_tokens=[]),
                  num_scheduled_tokens={'x':2},scheduled_spec_decode_tokens={})
            self.assertEqual([p.update(step) for p in policies],[want,want])

    def test_spec_device_admission_is_common_scheduler_metadata(self):
        from lighthead.sampling.policy import MIXED_SCHEDULE
        spec=Policy(20,.95,.6,dynamic=True,allow_mixed=True,max_k=20,positive_temp_only=True,allow_speculative=True)
        plain=Policy(20,.95,.6,dynamic=True,allow_mixed=True,max_k=20,positive_temp_only=True)
        first=NS(finished_req_ids=[],scheduled_new_reqs=[NS(req_id='x',prompt_token_ids=[0,1],sampling_params=params())],
            scheduled_cached_reqs=NS(req_ids=[],num_computed_tokens=[],num_output_tokens=[]),num_scheduled_tokens={'x':2},scheduled_spec_decode_tokens={})
        for p in (spec,plain):p.update(first)
        step=NS(finished_req_ids=[],scheduled_new_reqs=[],scheduled_cached_reqs=NS(req_ids=['x'],num_computed_tokens=[2],num_output_tokens=[1]),
            num_scheduled_tokens={'x':4},scheduled_spec_decode_tokens={'x':[1,2,3]})
        self.assertEqual(spec.update(step),MIXED_SCHEDULE)
        self.assertEqual(plain.update(step),0)
        step.scheduled_spec_decode_tokens={'y':[1]}
        self.assertEqual(spec.update(step),0)
        step.scheduled_spec_decode_tokens={'x':[1]}
        spec.requests['x']=(2,False)
        self.assertEqual(spec.update(step),0)

    def test_nonfinite_and_extreme(self):
        for t in (float('inf'),float('nan'),-1.,2.**-90,2.**90):self.assertIsNone(effective_parameters(20,.95,t))
        for p in (0.,-1.,1.5,float('nan')):self.assertIsNone(effective_parameters(20,p,1.))
    def test_mixed_unseeded_batch(self):
        p=Policy(20,.95,.6,dynamic=True)
        p.update(NS(finished_req_ids=[],scheduled_new_reqs=[NS(req_id=str(i),prompt_token_ids=[1,2],sampling_params=params(k,.8,1.2)) for i,k in enumerate((4,40,128))],scheduled_cached_reqs=NS(),num_scheduled_tokens={str(i):2 for i in range(3)},scheduled_spec_decode_tokens={}))
        s=NS(finished_req_ids=[],scheduled_new_reqs=[],scheduled_cached_reqs=NS(req_ids=['0','1','2'],num_computed_tokens=[3]*3,num_output_tokens=[1]*3),num_scheduled_tokens={str(i):1 for i in range(3)},scheduled_spec_decode_tokens={})
        self.assertEqual(p.update(s),3)
    def test_async_decode_after_cached_prefill(self):
        # Async scheduling can schedule decode before an earlier output is
        # reported. Prefix caching can make c jump directly to prompt length.
        for dynamic in (True,False):
            p=Policy(20,.95,.6,dynamic=dynamic)
            p.update(NS(finished_req_ids=[],scheduled_new_reqs=[NS(req_id='a',prompt_token_ids=[1,2,3,4],sampling_params=params(20,.95,.6,42))],scheduled_cached_reqs=NS(),num_scheduled_tokens={'a':1},scheduled_spec_decode_tokens={}))
            def step(c,o):
                return NS(finished_req_ids=[],scheduled_new_reqs=[],scheduled_cached_reqs=NS(req_ids=['a'],num_computed_tokens=[c],num_output_tokens=[o]),num_scheduled_tokens={'a':1},scheduled_spec_decode_tokens={})
            self.assertEqual(p.update(step(3,0)),0)
            self.assertEqual(p.update(step(4,0)),1 if dynamic else 0)
            self.assertEqual(p.update(step(4,1)),1)
            self.assertEqual(p.update(NS(finished_req_ids=['a'],scheduled_new_reqs=[],scheduled_cached_reqs=NS(req_ids=['a'],num_computed_tokens=[5],num_output_tokens=[1]),num_scheduled_tokens={'a':1},scheduled_spec_decode_tokens={})),0)
    def test_lower_endpoint_cutoff(self):
        import torch
        g=torch.Generator().manual_seed(42)
        true=torch.randint(-50,51,(5,512),generator=g).float()
        lo=true-torch.rand(true.shape,generator=g);hi=true+torch.rand(true.shape,generator=g)
        k=torch.tensor([1,20,33,64,128]);t=lower_cutoff(lo,k,128)
        actual=true.topk(128,dim=1).values.gather(1,(k-1)[:,None]).flatten()
        self.assertTrue(bool((t<=actual).all()))
        self.assertTrue(bool(((true<actual[:,None])|(hi>=t[:,None])).all()))
        for dtype in (torch.float16,torch.bfloat16):
            native=lo.to(dtype)
            ref=lower_cutoff(native.float(),k,128)
            result=lower_cutoff(native,k,128)
            self.assertEqual(result.dtype,torch.float32)
            self.assertTrue(torch.equal(result,ref))
    def test_flashinfer_is_not_a_dynamic_guard(self):
        class Sampler:pass
        s=Sampler();s.compute_nans=False;s.return_sampling_mask=False;s.trace_replay_state=None;s.use_flashinfer=True;s.use_xpu_sampler=False
        s.logits_processors=[type(name,(),{})() for name in ('LogitBiasState','PenaltiesState','BadWordsState')];s.get_logprobs_dims=lambda _:None
        bias, penalties, bad_words = s.logits_processors
        bias.use_logit_bias = [False, False]
        penalties.use_penalty = [False, False]
        bad_words.num_bad_words = NS(np=[0, 0])
        s.thinking_budget_state=NS(enabled=False);s.sampling_states=NS(top_k=NS(np=[40,5]),top_p=NS(np=[.2,1.]),temperature=NS(np=[1.4,.4]),min_p=NS(np=[0.,0.]),seeds_set=[False,False])
        ib=NS(num_reqs=2,num_draft_tokens=0,idx_mapping_np=[0,1],has_prefill=True,
              num_tokens=513,logits_indices=NS(numel=lambda:2));r=NS(batch_sharder=None,speculator=object())
        opt=dict(k=20,p=.95,temperature=.6)
        self.assertTrue(allowed(s,ib,None,r,opt,Sampler,serving_rows(ib),128));self.assertFalse(allowed(s,ib,None,r,opt,Sampler,2));self.assertFalse(allowed(s,ib,None,r,opt,Sampler,2,32))
        for flags in (bias.use_logit_bias, penalties.use_penalty, bad_words.num_bad_words.np):
            flags[1] = True
            self.assertFalse(allowed(s,ib,None,r,opt,Sampler,2,128))
            flags[1] = False
        # Serving can replace the complete sample() call with a full-batch
        # compact result while keeping the original sharder for bypass.
        r.batch_sharder=object()
        self.assertTrue(allowed(s,ib,None,r,opt,Sampler,2,128))
        s.use_flashinfer=False;s.sampling_states.top_k.np=[20,20];s.sampling_states.top_p.np=[.95,.95];s.sampling_states.temperature.np=[.6,.6];s.sampling_states.seeds_set=[True,True]
        self.assertFalse(allowed(s,ib,None,r,opt,Sampler,2))
        r.batch_sharder=None
        self.assertTrue(allowed(s,ib,None,r,opt,Sampler,2))

if __name__=='__main__':unittest.main(verbosity=2)
