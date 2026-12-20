"""Static graph routes; no CPU read of candidate counts during replay."""
import torch
import torch.nn.functional as F
import triton as tr
from lighthead.integration.graph_runtime.conditional import capture_if
from .kernels import compact_mask,scatter_selected
from .spec import token_window
from lighthead.core.variant.kernels import guarded_gather

class BatchPath:
    def __init__(self,head,x,mode,native,ind_shapes,seed_count,graph=True,*,keep_logits=True,seed_rows=None,logits_buffer=None,release_warm=False):
        self.head=head;self.x=x.clone();self.mode=mode;self.m,self.d=x.shape;self.n=head.n
        self.native=sorted(set(native));self.ind_shapes=dict(ind_shapes);self.seed_count=seed_count
        seed_need=(self.m if seed_rows is None else seed_rows)*seed_count
        self.seed_cap=next((r for r in self.native if r>=seed_need),None)
        if self.seed_cap is None:raise ValueError('no qualified native seed shape')
        # Shapes are independently qualified against the original M-row reference.
        self.ind_caps=sorted(self.ind_shapes)
        if not self.ind_caps:raise ValueError("no qualified individual shape")
        self.force=torch.zeros((),device=x.device,dtype=torch.bool)
        if logits_buffer is not None:
            if not keep_logits or logits_buffer.shape!=(self.m,self.n) or logits_buffer.dtype!=x.dtype or logits_buffer.device!=x.device or not logits_buffer.is_contiguous():
                raise ValueError('shared logits buffer contract')
            self.y=logits_buffer
        else:self.y=torch.empty((self.m,self.n),device=x.device,dtype=x.dtype) if keep_logits else None
        self.route=torch.zeros((),device=x.device,dtype=torch.int32)
        self.used_capacity=torch.zeros(self.m,device=x.device,dtype=torch.int32)
        self.graph=None
        if graph:
            side=torch.cuda.Stream(device=x.device);side.wait_stream(torch.cuda.current_stream(x.device))
            with torch.cuda.stream(side):self.execute(lambda pred,body:body(),warm=True)
            torch.cuda.current_stream(x.device).wait_stream(side);torch.cuda.synchronize(x.device)
            if release_warm:
                # Eager warmup's transient outputs otherwise remain live until
                # the capture overwrites these attributes. Only release known
                # transient attributes, not persistent graph state or outputs.
                for name in ('state','bad','packed_ids','packed_count'):
                    if hasattr(self,name):delattr(self,name)
                torch.cuda.empty_cache()
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):self.execute(lambda pred,body:capture_if(self.graph,pred,body))

    def compact(self,mask,cap):
        ids=torch.zeros(cap,device=self.x.device,dtype=torch.int32);ct=torch.zeros(1,device=self.x.device,dtype=torch.int32)
        compact_mask[(tr.cdiv(self.n,256),)](mask,ids,ct,self.n,cap,256)
        return ids,ct.reshape(())

    def gather(self,ids,ct,cap,bad):
        # Read only real candidate weights; zero-fill padded rows. Never index W with an unchecked ID.
        workspace=getattr(self.head,'shared_workspace',None)
        ww=workspace.gather(cap,self.d) if workspace is not None else torch.empty((cap,self.d),device=self.x.device,dtype=self.head.w.dtype)
        guarded_gather[(cap,)](self.head.w,ids,ct,ww,bad,self.n,self.d,cap,tr.next_power_of_2(self.d),num_warps=4)
        return ww

    @staticmethod
    def bucket(ct,caps):
        # zero = overflow. Select the smallest qualified bucket entirely on GPU.
        selected=torch.zeros_like(ct)
        for c in reversed(caps):selected=torch.where((ct>=0)&(ct<=c),c,selected)
        return selected

    def execute(self,if_body,warm=False):
        x=self.x;h=self.head;maskstate=h.candidates(x,self.seed_cap,self.seed_count);mask=maskstate['mask'];self.state=maskstate
        self.y.fill_(-torch.inf);self.route.zero_();self.used_capacity.zero_();bad=torch.zeros(1,device=x.device,dtype=torch.int32)
        use_u=self.mode in ('union','auto');use_i=self.mode in ('individual','individual_min','auto')
        if use_u:
            ui,uc=self.compact(mask.any(dim=0),max(self.native));ub=self.bucket(uc,self.native)
        else:ui=uc=ub=None
        if use_i:
            pairs=[self.compact(mask[i],max(self.ind_caps)) for i in range(self.m)];ib=torch.stack([self.bucket(c,self.ind_caps) for _,c in pairs]);ig=(ib>0).all()
        else:pairs=[];ib=None;ig=None
        good=maskstate['ok']&~self.force
        if self.mode=='auto':
            do_u=good&(ub>0)&(~ig|(ub<=ib.sum()));do_i=good&ig&~do_u
        elif use_u:do_u=good&(ub>0);do_i=None
        else:do_i=good&ig;do_u=None
        if use_u:
            for cap in self.native:
                def body(cap=cap):
                    vals=F.linear(x,self.gather(ui,uc,cap,bad))
                    scatter_selected[(tr.cdiv(cap,128),self.m)](ui,uc,vals,mask,self.y,bad,self.n,cap,self.m,128)
                    self.route.fill_(1);self.used_capacity[0].fill_(cap)
                if_body(do_u&(ub==cap),body)
        if use_i:
            for i,(ids,ct) in enumerate(pairs):
                for cap in self.ind_caps:
                    def body(i=i,ids=ids,ct=ct,cap=cap):
                        cm=self.ind_shapes[cap];start,slot=token_window(self.m,cm,i)
                        vals=F.linear(x[start:start+cm],self.gather(ids,ct,cap,bad))[slot:slot+1].contiguous()
                        scatter_selected[(tr.cdiv(cap,128),1)](ids,ct,vals,mask[i:i+1],self.y[i:i+1],bad,self.n,cap,1,128)
                        self.used_capacity[i].fill_(cap);self.route.fill_(2)
                    if_body(do_i&(ib[i]==cap),body)
        def fallback():
            self.y.copy_(F.linear(x,h.w));self.route.zero_();self.used_capacity.zero_()
        if_body((self.route==0)|(bad!=0).any()|~good,fallback)
        # Warm-up executes every branch irrespective of predicate only to prepare kernels.
        self.bad=bad
        return self.y

    def run(self,x):
        if x.shape!=self.x.shape or x.dtype!=self.x.dtype or x.device!=self.x.device:raise ValueError('static batch graph shape mismatch')
        self.x.copy_(x)
        if self.graph is None:self.execute(lambda pred,body:body() if bool(pred.item()) else None)
        else:self.graph.replay()
        return self.y
