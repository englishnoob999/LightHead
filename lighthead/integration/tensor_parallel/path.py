"""Rank-local fixed-capacity graph; no full-width output and no collective."""
import torch
import triton as tr
from lighthead.core.batch.path import BatchPath
from lighthead.bounds.screening.kernels import union_compact,route_plan
from lighthead.bounds.directed.kernels import native_rows
from lighthead.core.metadata.kernels import pack_union
from .wire import encode_local,encode_local_topk,encode_local_support
from .speculative_wire import encode_union_winners

class LocalPath(BatchPath):
    def __init__(self,head,x,native,cap,seed_count,stock,policy='qualified',rank=0,external_projection=False,packet_topk=None,graph=True,packet_support=None,dynamic=False,greedy_vocab_start=None,seed_rows=None):
        self.cap=cap;self.stock=stock;self.policy=policy;self.rank=rank;self.dynamic=dynamic
        self.greedy_vocab_start=greedy_vocab_start
        self.seed_rows=seed_rows
        self.runtime_k=torch.full((x.shape[0],),head.sample_k,device=x.device,dtype=torch.int32) if dynamic and greedy_vocab_start is None else None
        self.packet_topk=packet_topk;self.packet_support=packet_support;self.packet_cap=packet_support if packet_support is not None else cap if packet_topk is None else packet_topk
        if not 1<=self.packet_cap<=cap:raise ValueError('invalid wire capacity')
        self.stats=torch.zeros(3,device=x.device,dtype=torch.int64)
        self.approximate_input=torch.zeros((x.shape[0],head.n),device=x.device,dtype=x.dtype) if external_projection else None
        super().__init__(head,x,'union',native,{cap:x.shape[0]},seed_count,graph=graph,
                         keep_logits=greedy_vocab_start is None,seed_rows=seed_rows)
        self.stats.zero_()
    def execute(self,if_body,warm=False):
        h,x,m,n,c=self.head,self.x,self.m,self.n,self.cap
        if self.dynamic:
            s=h.candidates_dynamic(
                x,self.seed_cap,self.seed_count,approximate_logits=self.approximate_input,
                runtime_k=self.runtime_k,max_k=c,if_body=if_body,seed_rows=self.seed_rows,
                prune_bounds=self.greedy_vocab_start is not None,
            )
        else:
            s=h.candidates(x,self.seed_cap,self.seed_count,approximate_logits=self.approximate_input)
        self.state=s
        bad=s['bad'].clone();self.bad=bad
        self.route.zero_();self.used_capacity.zero_()
        ids=torch.empty(c,device=x.device,dtype=torch.int32);ct=torch.zeros(1,device=x.device,dtype=torch.int32)
        row_tile=tr.next_power_of_2(m);vocab_tile=min(64,4096//row_tile) if m>16 else 256
        union_compact[(tr.cdiv(n,vocab_tile),)](s['mask'],ids,ct,bad,n,m,row_tile,c,vocab_tile,num_warps=4)
        self.packed_count=ct
        flags=torch.empty(1,device=x.device,dtype=torch.bool)
        route_plan[(1,)](ct,s['ok'],self.force,bad,flags,n,(c,),num_warps=1)
        if self.greedy_vocab_start is None:
            self.keys=torch.empty((m,c),device=x.device,dtype=torch.int32)
            self.values=torch.empty((m,c),device=x.device,dtype=torch.float32)
        else:
            self.y=torch.full((m,1),-1,device=x.device,dtype=torch.int64)
        def selected():
            z=h.native_linear(x,self.gather(ids,ct,c,bad))
            if self.policy=='interval':
                native_rows[(c,m)](x,h.w,h.wn,s['hn'],ids,ct,s['mask'],z,bad,bad,bad,n,self.d,c,h.acc,tr.next_power_of_2(self.d),False,True,num_warps=4,enable_fp_fusion=False)
            if self.greedy_vocab_start is None:
                pack_union[(tr.cdiv(c,128),m)](ids,ct,z,s['mask'],self.keys,self.values,bad,n,c,c,128,num_warps=4)
            else:
                encode_union_winners(ids,ct,z,s['mask'],bad,self.y,self.greedy_vocab_start)
        if_body(flags[0],selected)
        good=flags[0]&(bad[0]==0)
        self.route.copy_(good.to(torch.int32));self.used_capacity[0].copy_(good.to(torch.int32)*c)
        # A failure sends only a status and sentinel slots; the distributed caller
        # performs the original full projection on BOTH ranks outside this graph.
        if self.greedy_vocab_start is None:
            self.y=(encode_local_support(self.keys,self.values,self.route,n,self.rank,h.sample_k,self.packet_support,dtype=x.dtype) if self.packet_support is not None else encode_local(self.keys,self.values,self.route,n,self.rank,dtype=x.dtype) if self.packet_topk is None
                    else encode_local_topk(self.keys,self.values,self.route,n,self.rank,self.packet_topk,dtype=x.dtype))
        self.stats[0].add_(1);self.stats[1].add_(self.route.to(torch.int64));self.stats[2].add_(ct.reshape(()).to(torch.int64))
        return self.y

    def run_projected(self,x,approximate):
        if self.approximate_input is None or approximate.shape!=self.approximate_input.shape or approximate.dtype!=self.approximate_input.dtype or approximate.device!=self.approximate_input.device:
            raise ValueError('external INT5 projection geometry mismatch')
        self.approximate_input.copy_(approximate)
        return self.run(x)
