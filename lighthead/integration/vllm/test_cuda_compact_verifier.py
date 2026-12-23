"""Optional native vLLM comparison. Run on CUDA with supported vLLM."""
import unittest
try:
    import torch
except ImportError:
    torch=None

@unittest.skipUnless(torch is not None and torch.cuda.is_available(),"CUDA required")
class TestCudaVerifier(unittest.TestCase):
    def test_native(self):
        from .compact_verifier import compact_verify,dense_verify
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample
        device='cuda'
        m,n,c=32,10003,20
        gen=torch.Generator(device=device).manual_seed(123)
        keys=torch.stack([torch.randperm(n,device=device,generator=gen)[:c] for _ in range(m)])
        vals=torch.randn(m,c,device=device,generator=gen)
        filtered=torch.full((m,n),-float('inf'),device=device)
        filtered.scatter_(1,keys,vals)
        draft=keys[:,0].clone()
        draft[::4]=-1
        draft[1::4]=n-1
        temp=torch.full((m,),.6,device=device)
        temp[::5]=0.
        seeds=torch.arange(m,device=device,dtype=torch.int64)*129+42
        pos=torch.arange(m,device=device,dtype=torch.int64)+13
        eligible=torch.ones(m,device=device,dtype=torch.bool)
        for fp64 in (False,True):
            accept,token,certain=dense_verify(filtered,draft,seeds,pos,temp,eligible,fp64)
            ca,ct,cc=compact_verify(keys,vals,draft,seeds,pos,temp,eligible,n,fp64)
            self.assertTrue(bool(certain.all()))
            self.assertTrue(bool(cc.any()))
            self.assertTrue(torch.equal(accept[cc],ca[cc]))
            compare=cc&~accept
            self.assertTrue(torch.equal(token[compare],ct[compare]))
            # Simulate one draft and one bonus row for each request in upstream
            # rejection_sample. -1 placeholders end verification at row 0.
            both=filtered.repeat_interleave(2,dim=0)
            ds=torch.zeros(2*m,device=device,dtype=torch.int64)
            ds[1::2]=draft
            req=torch.arange(m,device=device,dtype=torch.int32)
            cu=torch.arange(0,2*m+1,2,device=device,dtype=torch.int32)
            expanded=req.repeat_interleave(2)
            local=torch.tensor([0,1],device=device,dtype=torch.int32).repeat(m)
            positions=torch.stack((pos,pos+1),dim=1).reshape(-1)
            out,count=rejection_sample(both,None,ds,cu,positions,req,expanded,local,temp,seeds,1,use_fp64=fp64)
            real_accept=count==2
            self.assertTrue(torch.equal(accept,real_accept))
            self.assertTrue(torch.equal(out[~accept,0],token[~accept]))
    def test_ineligible_untouched(self):
        from .compact_verifier import compact_verify,dense_verify
        device='cuda'
        z=torch.tensor([[1.,2.],[3.,4.]],device=device)
        keys=torch.arange(2,device=device).expand(2,2).contiguous()
        draft=torch.tensor([-1,-1],device=device)
        seeds=positions=torch.arange(2,device=device)
        temp=torch.ones(2,device=device)
        eligible=torch.tensor([True,False],device=device)
        for dense in (False,True):
            output=(torch.ones(2,device=device,dtype=torch.bool),
                    torch.full((2,),99,device=device,dtype=torch.int64),
                    torch.zeros(2,device=device,dtype=torch.bool))
            if dense:dense_verify(z,draft,seeds,positions,temp,eligible,out=output)
            else:compact_verify(keys,z,draft,seeds,positions,temp,eligible,2,out=output)
            self.assertEqual([x[1].item() for x in output],[True,99,False])
    def test_prefix_assembly(self):
        from .spec_compact_assembly import _assemble
        import triton as tr
        device='cuda'
        # First request accepts two drafts then rejects third; second has
        # only a bonus; third accepts all drafts and uses its bonus.
        offsets=torch.tensor([0,4,5,8],device=device,dtype=torch.int32)
        accept=torch.tensor([True,True,False,False,False,True,True,False],device=device)
        drafts=torch.tensor([8,9,10,-1,-1,23,24,-1],device=device)
        tokens=torch.tensor([-1,-1,31,32,41,-1,-1,52],device=device)
        out=torch.empty((3,4),device=device,dtype=torch.int64)
        counts=torch.empty(3,device=device,dtype=torch.int32)
        _assemble[(3,)](accept,tokens,drafts,offsets,out,counts,4,4,num_warps=1)
        self.assertEqual(counts.tolist(),[3,1,3])
        self.assertEqual(out.tolist(),[[8,9,31,-1],[41,-1,-1,-1],[23,24,52,-1]])

if __name__=='__main__':
    unittest.main()
