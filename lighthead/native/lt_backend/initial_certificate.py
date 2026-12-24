"""Opt-in, read-only initial-screen stochastic token certificate diagnostic."""
import os
import torch
import triton as tr
import triton.language as tl
from lighthead.bounds.directed.kernels import finite
from lighthead.bounds.screening.kernels import validate_meta
from .stochastic_token import certify_tokens
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature


@tr.jit
def _pack(Seed,SL,SU,Ids,Count,L,U,SM,T,ScreenBad,
          Keys,Lower,Upper,Bad,Counts,Overflow,
          N:tl.constexpr,S:tl.constexpr,CAP:tl.constexpr,B:tl.constexpr,
          ROWWISE:tl.constexpr,ActualM=None):
    row=tl.program_id(0)
    real=True if ActualM is None else row<tl.load(ActualM)
    count=tl.load(Count+row)
    room=(count>=0)&(count<=N-S)&(count+S<=CAP)
    good=real&room&(tl.load(ScreenBad+(row if ROWWISE else 0))==0)
    i=tl.arange(0,B)
    active=good&(i<count+S)
    seed=i<S
    key=tl.where(seed,tl.load(Seed+row*S+i,active&seed,-1),
        tl.load(Ids+row*N+i-S,active&~seed,-1)).to(tl.int64)
    in_range=active&(key>=0)&(key<N)
    lo=tl.where(seed,tl.load(SL+row*S+i,active&seed,0.),
        tl.load(L+row*N+key,in_range&~seed,0.)).to(tl.float32)
    hi=tl.where(seed,tl.load(SU+row*S+i,active&seed,0.),
        tl.load(U+row*N+key,in_range&~seed,0.)).to(tl.float32)
    is_seed=tl.load(SM+row*N+key,in_range,False)
    member=in_range&(seed==is_seed)&finite(lo)&finite(hi)&(lo<=hi)
    member &= seed|(hi>=tl.load(T+row))
    row_ok=good&(tl.sum(member.to(tl.int32),0)==count+S)
    tl.store(Keys+row*CAP+i,tl.where(member,key,N).to(tl.int32),i<CAP)
    tl.store(Lower+row*CAP+i,tl.where(member,lo,-float('inf')),i<CAP)
    tl.store(Upper+row*CAP+i,tl.where(member,hi,float('inf')),i<CAP)
    tl.store(Counts+row,tl.where(row_ok,count+S,0))
    tl.store(Bad+row,(~row_ok).to(tl.int32))
    tl.store(Overflow+row,real&(count>=0)&(count<=N-S)&(count+S>CAP))


@tr.jit
def _count(Done,Tokens,ActualToken,Bad,Overflow,Stats,
           M:tl.constexpr,B:tl.constexpr,ActualM=None):
    i=tl.arange(0,B)
    live=i<M
    if ActualM is not None:live &= i<tl.load(ActualM)
    done=tl.load(Done+i,live,False)
    bad=tl.load(Bad+i,live,1)!=0
    overflow=tl.load(Overflow+i,live,False)
    mismatch=live&done&(tl.load(Tokens+i,live,-1)!=tl.load(ActualToken+i,live,-2))
    tl.atomic_add(Stats,tl.sum(live.to(tl.int64),0),sem='relaxed')
    tl.atomic_add(Stats+1,tl.sum((live&~bad).to(tl.int64),0),sem='relaxed')
    tl.atomic_add(Stats+2,tl.sum((live&overflow).to(tl.int64),0),sem='relaxed')
    tl.atomic_add(Stats+3,tl.sum((live&done).to(tl.int64),0),sem='relaxed')
    tl.atomic_add(Stats+4,tl.sum(mismatch.to(tl.int64),0),sem='relaxed')
    tl.atomic_add(Stats+5,tl.sum((live&bad&~overflow).to(tl.int64),0),sem='relaxed')


class InitialCertificate:
    """Graph-local buffers; no candidate or sampler data is modified."""
    def __init__(self,path,x,cap=4096):
        if not 1<=path.seed_count<=cap<=4096:
            raise ValueError('initial diagnostic cap must fit seeds and be <=4096')
        self.path=path
        self.cap=cap
        m=x.shape[0];dev=x.device
        self.keys=torch.empty((m,cap),device=dev,dtype=torch.int32)
        self.lower=torch.empty((m,cap),device=dev,dtype=torch.float32)
        self.upper=torch.empty_like(self.lower)
        self.bad=torch.empty(m,device=dev,dtype=torch.int32)
        self.counts=torch.empty_like(self.bad)
        self.overflow=torch.empty(m,device=dev,dtype=torch.bool)
        self.done=torch.zeros(m,device=dev,dtype=torch.bool)
        self.tokens=torch.zeros(m,device=dev,dtype=torch.int64)
        self.stats=torch.zeros(6,device=dev,dtype=torch.int64)
        self.buffer=torch.empty(6,dtype=torch.int64,pin_memory=True)
        self.event=torch.cuda.Event()
        self.pending=False
        self.steps=0

    def initial(self,x,seed,sl,su,t,sm,ids,count,lo,hi,screen_bad,rowwise):
        p=self.path
        s=p.sampler
        m,d=x.shape;n=p.n;sc=p.seed_count;c=self.cap
        actual=p.stats_m
        _pack[(m,)](seed,sl,su,ids,count,lo,hi,sm,t,screen_bad,
            self.keys,self.lower,self.upper,self.bad,self.counts,self.overflow,
            n,sc,c,tr.next_power_of_2(c),rowwise,actual,num_warps=8)
        # Validate the initial list metadata without mutating live bad flags;
        # certify_tokens additionally checks every ID and list uniqueness.
        validate_meta[(m,)](x,sl,su,t,count,count,self.counts,self.bad,
            n,d,sc,tr.next_power_of_2(d),tr.next_power_of_2(max(2,sc)),True,
            ActualM=actual,num_warps=4)
        if s.dynamic or s.temp!=1.:
            apply_temperature(self.lower,s.mapping,s.temperature)
            apply_temperature(self.upper,s.mapping,s.temperature)
        self.done.zero_()
        certify_tokens[(m,)](self.keys,self.lower,self.upper,count,self.counts,self.bad,
            p.force|s.force,p.enabled[-1:],s.K,s.P if s.P is not None else s.K,
            s.temperature,s.mapping,s.seeds,s.pos,self.done,self.tokens,
            n,sc,c,tr.next_power_of_2(c),s.fp64,s.dynamic,s.p,num_warps=8,
            enable_fp_fusion=False)

    def finish(self):
        p=self.path
        _count[(1,)](self.done,self.tokens,p.sampler.token,self.bad,self.overflow,
            self.stats,p.m,tr.next_power_of_2(p.m),p.stats_m,num_warps=4)

    def reset(self):
        if self.pending:
            self.event.synchronize()
            self.pending=False
        self.stats.zero_()
        self.steps=0

    def summary(self):
        rows,eligible,overflow,proven,mismatch,invalid=map(int,self.stats.cpu().tolist())
        return dict(cap=self.cap,rows=rows,eligible=eligible,overflow=overflow,
            proven=proven,proven_pct=100*proven/max(1,rows),
            token_mismatch=mismatch,invalid=invalid)

    def observe(self):
        self.steps+=1
        if self.pending and self.event.query():
            rows,eligible,overflow,proven,mismatch,invalid=map(int,self.buffer.tolist())
            pct=100*proven/max(1,rows)
            print(f'[LightHead] initial token certificate Q={self.path.m} cap={self.cap} rows={rows} eligible={eligible} overflow={overflow} invalid={invalid} proven={proven} ({pct:.2f}%) token_mismatch={mismatch}',flush=True)
            self.pending=False
        if not self.pending and (self.steps==1 or self.steps%128==0):
            self.buffer.copy_(self.stats,non_blocking=True)
            self.event.record()
            self.pending=True


def initial_diagnostic_enabled(head,greedy_logits,x):
    if greedy_logits:
        return False
    return (x.dtype==torch.float16 and getattr(head,'softcap',None) is None
            and getattr(head,'split_mode','split')=='split')
