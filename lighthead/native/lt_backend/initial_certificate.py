"""Initial-screen stochastic token proof, shadow or opt-in early exit."""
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
          ROWWISE:tl.constexpr,ActualM=None,Seen=None,WORDS:tl.constexpr=0):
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
    if Seen is not None:
        bit=(tl.full((B,),1,tl.uint32)<<(key.to(tl.uint32)&31)).to(tl.int32)
        old=tl.atomic_or(Seen+row*WORDS+key//32,bit,mask=member,sem="relaxed")
        member &= (old&bit)==0
    row_ok=good&(tl.sum(member.to(tl.int32),0)==count+S)
    tl.store(Keys+row*CAP+i,tl.where(member,key,N).to(tl.int32),i<CAP)
    tl.store(Lower+row*CAP+i,tl.where(member,lo,-float('inf')),i<CAP)
    tl.store(Upper+row*CAP+i,tl.where(member,hi,float('inf')),i<CAP)
    tl.store(Counts+row,tl.where(row_ok,count+S,0))
    tl.store(Bad+row,(~row_ok).to(tl.int32))
    tl.store(Overflow+row,real&(count>=0)&(count<=N-S)&(count+S>CAP))


@tr.jit
def _count(Done,Tokens,ActualToken,Bad,Overflow,Stats,InitialCount,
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
    ct=tl.maximum(tl.load(InitialCount+i,live,0),0).to(tl.int64)
    tl.atomic_add(Stats+6,tl.sum(tl.where(live,ct,0),0),sem='relaxed')
    tl.atomic_add(Stats+7,tl.sum(tl.where(live&done,ct,0),0),sem='relaxed')


class InitialCertificate:
    """Graph-local buffers. The caller skips refinement only on returned proofs."""
    def __init__(self,path,x,cap=4096,*,fast=False,early_exit=False,tile=0,mid_cap=0,label="initial token certificate"):
        if not 1<=path.seed_count<=cap<=4096:
            raise ValueError('initial diagnostic cap must fit seeds and be <=4096')
        self.path=path
        self.cap=cap
        self.fast=bool(fast or early_exit or tile)
        if tile not in (0,128,256,512):raise ValueError("initial token tile must be 0,128,256,512")
        self.tile=max(tile,tr.next_power_of_2(path.seed_count)) if tile else 0
        self.tiled=None
        self.early_exit=bool(early_exit)
        self.seen=None
        m=x.shape[0];dev=x.device
        self.keys=torch.empty((m,cap),device=dev,dtype=torch.int32)
        self.lower=torch.empty((m,path.seed_count if self.tile else cap),device=dev,dtype=torch.float32)
        self.upper=torch.empty((m,cap),device=dev,dtype=torch.float32)
        if self.tile:
            from lighthead.core.compact.graph import qualify_temperature
            qualify_temperature(path.sampler.temp,path.seed_count,dev,x.dtype)
        self.bad=torch.empty(m,device=dev,dtype=torch.int32)
        self.counts=torch.empty_like(self.bad)
        self.original_count=torch.empty_like(self.bad)
        self.overflow=torch.empty(m,device=dev,dtype=torch.bool)
        self.done=torch.zeros(m,device=dev,dtype=torch.bool)
        self.tokens=torch.zeros(m,device=dev,dtype=torch.int64)
        self.stats=torch.zeros(8,device=dev,dtype=torch.int64)
        self.buffer=torch.empty(8,dtype=torch.int64,pin_memory=True)
        self.event=torch.cuda.Event()
        self.pending=False
        self.steps=0
        self.cached=[0]*8
        self.last_log=0
        self.label=label
        self.report_early_exit=self.early_exit or label=="first refinement token certificate"
        self.mid_probe=None
        if mid_cap:
            if not self.early_exit or not path.seed_count<=mid_cap<=512:
                raise ValueError('mid token cap must fit seeds and be <=512; requires initial early exit')
            # A smaller complete-list certificate, not a second full-cap
            # scan. No shared mutable buffers with the initial proof.
            self.mid_probe=InitialCertificate(path,x,mid_cap,label="first refinement token certificate")

    def after_first(self,x,seed,sl,su,t,sm,ids,count,lo,hi,screen_bad,rowwise,early):
        """Try the exact ordinary certificate only on the still unresolved rows."""
        if self.mid_probe is None or early is None or rowwise:
            raise ValueError('first refinement token proof requires ordinary early exit')
        prior_done,prior_tokens=early
        # Existing production bad is batch-wide; use a private per-row
        # diagnostic flag so already-proved rows cannot be recertified
        # using only their seed-only list, or alter live bad state.
        bad=screen_bad.reshape(1).expand(x.shape[0]) | prior_done.to(screen_bad.dtype)
        self.mid_probe.initial(x,seed,sl,su,t,sm,ids,count,lo,hi,bad,True)
        done=prior_done|self.mid_probe.done
        tokens=torch.where(prior_done,prior_tokens,self.mid_probe.tokens)
        return done,tokens

    def initial(self,x,seed,sl,su,t,sm,ids,count,lo,hi,screen_bad,rowwise):
        p=self.path
        s=p.sampler
        m,d=x.shape;n=p.n;sc=p.seed_count;c=self.cap
        actual=p.stats_m
        if self.tile:
            if self.tiled is None:
                from .initial_tiled import TiledProof
                self.tiled=TiledProof(m,n,sc,c,self.tile,x.device)
            self.tiled.pack(self,seed,sl,su,t,sm,ids,count,lo,hi,screen_bad,rowwise,actual)
        else:
            self.original_count.copy_(count)
            if self.fast:
                if self.seen is None:self.seen=torch.zeros((m,tr.cdiv(n,32)),device=x.device,dtype=torch.int32)
                self.seen.zero_()
            _pack[(m,)](seed,sl,su,ids,count,lo,hi,sm,t,screen_bad,
                self.keys,self.lower,self.upper,self.bad,self.counts,self.overflow,
                n,sc,c,tr.next_power_of_2(c),rowwise,actual,self.seen,tr.cdiv(n,32) if self.fast else 0,num_warps=8)
        # Validate the initial list metadata without mutating live bad flags;
        # certify_tokens additionally checks every ID and list uniqueness.
        validate_meta[(m,)](x,sl,su,t,count,count,self.counts,self.bad,
            n,d,sc,tr.next_power_of_2(d),tr.next_power_of_2(max(2,sc)),True,
            ActualM=actual,num_warps=4)
        if self.tile:
            self.tiled.certify(self,count,p)
            return (self.done,self.tokens) if self.early_exit else None
        if s.dynamic or s.temp!=1.:
            apply_temperature(self.lower,s.mapping,s.temperature)
            apply_temperature(self.upper,s.mapping,s.temperature)
        self.done.zero_()
        if self.fast:
            from .initial_fast import certify_initial_fast
            certify_initial_fast[(m,)](self.keys,self.lower,self.upper,count,self.counts,self.bad,
                p.force|s.force,p.enabled[-1:],s.K,s.P if s.P is not None else s.K,
                s.temperature,s.mapping,s.seeds,s.pos,self.done,self.tokens,
                n,sc,c,tr.next_power_of_2(c),tr.next_power_of_2(max(2,sc)),s.fp64,s.dynamic,s.p,
                num_warps=8,enable_fp_fusion=False)
            if self.early_exit:return self.done,self.tokens
            return None
        certify_tokens[(m,)](self.keys,self.lower,self.upper,count,self.counts,self.bad,
            p.force|s.force,p.enabled[-1:],s.K,s.P if s.P is not None else s.K,
            s.temperature,s.mapping,s.seeds,s.pos,self.done,self.tokens,
            n,sc,c,tr.next_power_of_2(c),s.fp64,s.dynamic,s.p,num_warps=8,
            enable_fp_fusion=False)

    def finish(self):
        p=self.path
        _count[(1,)](self.done,self.tokens,p.sampler.token,self.bad,self.overflow,
            self.stats,self.original_count,p.m,tr.next_power_of_2(p.m),p.stats_m,num_warps=4)
        if self.mid_probe is not None:self.mid_probe.finish()

    def reset(self):
        if self.pending:
            self.event.synchronize()
            self.pending=False
        self.stats.zero_()
        self.steps=0
        self.cached=[0]*8
        self.last_log=0
        if self.mid_probe is not None:self.mid_probe.reset()

    def poll(self):
        if self.pending and self.event.query():
            self.cached=list(map(int,self.buffer.tolist()))
            self.pending=False
            return True
        return False

    def summary(self,*,sync=True):
        if sync:
            values=list(map(int,self.stats.cpu().tolist()))
        else:
            self.poll()
            values=self.cached
        rows,eligible,overflow,proven,mismatch,invalid,initial,proved_candidates=values
        result=dict(cap=self.cap,tile=self.tile,fast=self.fast,early_exit=self.early_exit,rows=rows,eligible=eligible,overflow=overflow,
            proven=proven,proven_pct=100*proven/max(1,rows),
            token_mismatch=mismatch,invalid=invalid,initial_candidates=initial,
            proved_candidates=proved_candidates,skipped_candidates=proved_candidates if self.report_early_exit else 0)
        if self.mid_probe is not None:
            mid=self.mid_probe.summary(sync=sync)
            result.update(mid_cap=mid['cap'],mid_attempted=max(0,mid['rows']-proven),
                mid_proven=mid['proven'],mid_token_mismatch=mid['token_mismatch'],
                mid_eligible=mid['eligible'],mid_overflow=mid['overflow'],
                mid_invalid=max(0,mid['invalid']-proven),
                mid_candidates=mid['initial_candidates'],mid_skipped_candidates=mid['proved_candidates'])
        return result

    def observe(self):
        self.steps+=1
        if self.poll() and (self.last_log==0 or self.steps-self.last_log>=128):
            self.last_log=self.steps
            rows,eligible,overflow,proven,mismatch,invalid,initial,proved_candidates=self.cached
            pct=100*proven/max(1,rows)
            print(f'[LightHead] {self.label} Q={self.path.m} cap={self.cap} tile={self.tile} mode={"early_exit" if self.report_early_exit else "fast_shadow" if self.fast else "shadow"} rows={rows} eligible={eligible} overflow={overflow} invalid={invalid} proven={proven} ({pct:.2f}%) token_mismatch={mismatch} initial_candidates={initial} proved_candidates={proved_candidates} skipped_candidates={proved_candidates if self.report_early_exit else 0}',flush=True)
        if not self.pending and (self.steps==1 or self.steps%16==0):
            self.buffer.copy_(self.stats,non_blocking=True)
            self.event.record()
            self.pending=True
        if self.mid_probe is not None:self.mid_probe.observe()


def initial_diagnostic_enabled(head,greedy_logits,x):
    if greedy_logits:
        return False
    return (x.dtype==torch.float16 and getattr(head,'softcap',None) is None
            and getattr(head,'split_mode','split')=='split')


def make_initial_certificate(path,head,x,seed_count,greedy_logits=False,*,tile=None,mid=None):
    """One policy for both fixed and dynamic ordinary paths."""
    from lighthead.bounds.screening.sparse_mask import sparse_mask_enabled
    early_requested=os.getenv('LIGHTHEAD_INITIAL_TOKEN_EARLY_EXIT')=='1'
    early_eligible=path.direct_token and sparse_mask_enabled()
    shadow_requested=os.getenv('LIGHTHEAD_INITIAL_TOKEN_DIAGNOSTIC')=='1'
    if (not initial_diagnostic_enabled(head,greedy_logits,x)
            or (early_requested and not early_eligible and not shadow_requested)):
        print('[LightHead] initial token certificate unavailable: requires FP16/non-softcap/unfused screening; early exit also requires direct-token and sparse mask',flush=True)
        return None
    # BatchPath initializes n/m later; only seed_count is required here.
    path.seed_count=seed_count
    mid_requested=(os.getenv('LIGHTHEAD_INITIAL_TOKEN_MID_EXIT')=='1') if mid is None else bool(mid)
    mid_eligible=early_requested and early_eligible and getattr(head,'split_bits',None) is None and len(getattr(head,'planes',()))>1
    if mid_requested and not mid_eligible:
        print('[LightHead] first refinement token exit unavailable: requires initial early exit and multi-plane progressive screening',flush=True)
    return InitialCertificate(path,x,int(os.getenv('LIGHTHEAD_INITIAL_TOKEN_CAP','4096')),
        fast=early_requested or os.getenv('LIGHTHEAD_INITIAL_TOKEN_FAST')=='1',
        early_exit=early_requested and early_eligible,
        tile=int(os.getenv("LIGHTHEAD_INITIAL_TOKEN_TILE","0")) if tile is None else tile,
        mid_cap=int(os.getenv("LIGHTHEAD_MID_TOKEN_CAP","512")) if mid_requested and mid_eligible else 0)
