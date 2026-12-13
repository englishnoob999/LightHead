import torch

import triton as tr

from lighthead.native.lt_backend.native import capture

from . import kernels as k

from .metrics import candidate_metrics

def compact_result(vals,ids,outk,n):
    if ids.ndim==1:ids=ids[None,:].expand(vals.shape[0],-1)
    if outk==1:
        v=vals.amax(1,keepdim=True)
        i=torch.where((vals==v)&(ids>=0)&(ids<n),ids,n).amin(1,keepdim=True).long()
        return v,i
    v,j=vals.topk(outk,dim=1);return v,ids.gather(1,j).long()



def dense_result(vals,outk):
    if outk==1:
        v,i=vals.max(1,keepdim=True);return v,i
    return vals.topk(outk,dim=1)



def head_only_path_class():
    # conditional dispatch fixed-capacity dispatch uses DynamicCapacityPath (original Native Lt, M1 seed reuse).
    # Preserve exact same head operations; substitute only sampler epilogue with top-k/greedy.
    from lighthead.native.lt_backend.path import DynamicCapacityPath
    class HeadPath(DynamicCapacityPath):
        def __init__(self,*args,outk,**kw):
            self.outk=outk;super().__init__(*args,**kw)
        def execute(self,if_body,warm=False):
            if len(self.active_caps)!=1:raise ValueError('head-only conditional dispatch adapter requires fixed capacity')
            dev=self.x.device;c=self.active_caps[0];m=self.m;n=self.n
            self.outv=torch.empty((m,self.outk),device=dev,dtype=self.x.dtype);self.outi=torch.empty((m,self.outk),device=dev,dtype=torch.long)
            orig=self.sampler.execute
            def epilogue(keys,values,head_good,full,stock,branch):
                def sparse_ep():
                    v,i=compact_result(values,keys,self.outk,n);self.outv.copy_(v);self.outi.copy_(i)
                def full_ep():
                    v,i=dense_result(full,self.outk);self.outv.copy_(v);self.outi.copy_(i)
                branch(head_good,sparse_ep);branch(~head_good,full_ep)
            self.sampler.execute=epilogue
            try:return super().execute(if_body,warm)
            finally:self.sampler.execute=orig
        def run_head(self,x):self.x.copy_(x);self.graph.replay()
        def observed(self,ref):
            route=int(self.route.item());s=self.state;mask=s['mask'];th=ref.topk(self.head.sample_k,dim=1).values[:,-1:]
            missing=int(((ref>=th)&~mask).sum().item());lo,hi=s['lower'],s['upper'];bb=int(((ref.float()<lo)|(ref.float()>hi)|~torch.isfinite(lo)|~torch.isfinite(hi)|(lo>hi)).sum().item())
            if route==0:return dict(bound_bad=bb,cert_missing=missing,head_bit_bad=0,head_values=ref.numel(),candidates=self.n,requested=int(self.packed_count.item()),fallback=1),None
            o=candidate_metrics(ref,self.keys,self.values,self.head.sample_k,recall_k=self.outk);o.update(bound_bad=bb,requested=int(self.packed_count.item()),fallback=0)
            return o,(self.keys,self.values)
    return HeadPath



class FmmsPort:
    """Ada-compatible independent tiled fused matmul+argmax/Gumbel; no TMA.
    No dense logits tensor or unsupported filtered-sampling claim.
    """
    def __init__(self,x,w,tile,temp,greedy,round_half):
        self.x=x.clone();self.w=w;self.m,self.d=x.shape;self.n=w.shape[0];self.bn,self.bk=map(int,tile.split('x'));self.temp=temp;self.greedy=greedy;self.round_half=round_half;self.seed=torch.zeros((),device=x.device,dtype=torch.int64)
        self.graph,self.output=capture(self.execute,x.device)
    def execute(self):
        t=tr.cdiv(self.n,self.bn);dev=self.x.device
        v=torch.empty((self.m,t),device=dev,dtype=torch.float32);i=torch.empty((self.m,t),device=dev,dtype=torch.int32)
        k.fmms_tile[(t,)](self.x,self.w,self.seed,v,i,self.n,self.d,self.m,t,self.bn,self.bk,self.temp,self.greedy,self.round_half,num_warps=4,num_stages=3)
        return i.gather(1,v.argmax(1,keepdim=True)).long()
    def run(self,x,seed):self.x.copy_(x);self.seed.fill_(seed);self.graph.replay()


