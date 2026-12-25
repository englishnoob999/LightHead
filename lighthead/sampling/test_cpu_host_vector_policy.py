"""Compare positive-only vector admission against the unmodified scalar policy."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from . import policy
from lighthead.integration.vllm import spec_sampling
try:
    import numpy as np
except ImportError:
    np=None


@unittest.skipIf(np is None,'requires NumPy')
class HostVectorPolicyTest(unittest.TestCase):
    def setUp(self):
        n=32
        self.s=type('Sampler',(),{})()
        s=self.s
        s.compute_nans=s.return_sampling_mask=s.use_flashinfer=s.use_xpu_sampler=False
        s.trace_replay_state=None;s.get_logprobs_dims=lambda _:None
        s.logits_processors=[type(name,(),{})() for name in ('LogitBiasState','PenaltiesState','BadWordsState')]
        self.bias,self.penalty,self.words=s.logits_processors
        self.bias.use_logit_bias=np.zeros(n,bool);self.penalty.use_penalty=np.zeros(n,bool)
        self.words.num_bad_words=NS(np=np.zeros(n,np.int32))
        self.st=s.sampling_states=NS(top_k=NS(np=np.full(n,20,np.int32)),
            top_p=NS(np=np.full(n,.95,np.float32)),temperature=NS(np=np.full(n,.6,np.float32)),
            min_p=NS(np=np.zeros(n,np.float32)))
        s.thinking_budget_state=NS(enabled=True,use_thinking_budget=np.zeros(n,bool))
        self.idx=np.arange(n,dtype=np.int32)[::-1]
        self.batch=NS(num_reqs=n,num_draft_tokens=0,idx_mapping_np=self.idx)
        self.spec_batch=NS(num_draft_tokens=n*3,idx_mapping_np=self.idx)
        self.runner=NS(batch_sharder=None,speculator=NS(draft_logits=None),masked_token_ids=None,model_config=NS(dtype='torch.float16'))

    def both(self,enabled):
        with patch.object(policy,'HOST_VECTOR_ENABLED',enabled):
            return (policy.allowed(self.s,self.batch,None,self.runner,dict(k=20,p=.95,temperature=.6),type(self.s),32,32),
                    spec_sampling.stochastic_request_issue(self.runner,self.s,self.spec_batch,20))

    def compare(self):
        self.assertEqual(self.both(True),self.both(False))

    def test_affirmative_fast_path(self):
        with patch.object(policy,'HOST_VECTOR_ENABLED',True):
            self.assertTrue(policy.all_supported_numpy(self.s,self.idx,20,positive_only=True))
            with patch.object(policy,'effective_parameters',side_effect=AssertionError('scalar path')),patch.object(spec_sampling,'effective_parameters',side_effect=AssertionError('scalar path')):
                self.assertEqual(self.both(True),(True,None))

    def test_boundaries_and_processors(self):
        for name,values in (
            ('temperature',[0.,-0.,-1.,np.nan,np.inf,2.**-81,2.**-80,2.**80,2.**81,2.**-21,2.**-20,2.**20,2.**21]),
            ('top_p',[0.,-1.,np.nan,np.inf,1.,1.01]),
            ('top_k',[-1,0,1,20,21,32,33]),
            ('min_p',[0.,.01,np.nan])):
            array=getattr(self.st,name).np;old=array[5]
            for value in values:
                array[5]=value
                for dtype in ('torch.float16','torch.bfloat16'):
                    self.runner.model_config.dtype=dtype;self.compare()
            array[5]=old
        for array in (self.bias.use_logit_bias,self.penalty.use_penalty,self.words.num_bad_words.np,self.s.thinking_budget_state.use_thinking_budget):
            array[9]=1;self.compare();array[9]=0
        self.compare()

    def test_unknown_layout_reuses_scalar(self):
        self.st.temperature.np=self.st.temperature.np.astype(np.float64)
        self.assertFalse(policy.all_supported_numpy(self.s,self.idx,20))
        self.compare()
        self.st.temperature.np=self.st.temperature.np.astype(np.float32)
        self.bias.use_logit_bias=self.bias.use_logit_bias.tolist()
        self.assertFalse(policy.all_supported_numpy(self.s,self.idx,20))
        self.compare()
        self.idx[0]=-1;self.compare()
        self.idx[0]=100;self.compare()

if __name__=='__main__':unittest.main()
