"""Parallel early-token proof with bounded tiles and seed-only lower storage.

No reduction across tiles is approximate: max/count are exact reductions,
and the upper suffix mass is rounded upward both within and across tiles.
All raw endpoints and unique IDs are checked before any winner is accepted.
"""
import torch
import triton as tr
import triton.language as tl
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature,gumbel_noised_argmax
from lighthead.bounds.directed.kernels import finite
from lighthead.core.compact.kernels import add_hi
from .initial_fast import _prefix_mass_proof,_suffix_mass_upper


@tr.jit
def clear_pack(Seen,Bad,Counts,Count,OriginalCount,WORDS:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(1);tile=tl.program_id(0)
    i=tile*B+tl.arange(0,B)
    tl.store(Seen+row*WORDS+i,0,i<WORDS)
    if tile==0:
        tl.store(Bad+row,0)
        tl.store(Counts+row,0)
        tl.store(OriginalCount+row,tl.load(Count+row))


@tr.jit
def pack_tiles(Seed,SL,SU,Ids,Count,L,U,SM,T,ScreenBad,
               Keys,SeedLower,Upper,Bad,Counts,Overflow,Seen,
               N:tl.constexpr,S:tl.constexpr,C:tl.constexpr,B:tl.constexpr,
               WORDS:tl.constexpr,ROWWISE:tl.constexpr,ActualM=None):
    row=tl.program_id(1);tile=tl.program_id(0)
    real=True if ActualM is None else row<tl.load(ActualM)
    count=tl.load(Count+row)
    room=(count>=0)&(count<=N-S)&(count+S<=C)
    good=real&room&(tl.load(ScreenBad+(row if ROWWISE else 0))==0)
    i=tile*B+tl.arange(0,B)
    active=good&(i<C)&(i<count+S)
    seed=i<S
    # Each unique candidate slot is owned by one CTA. The bitmap's atomic OR
    # detects duplicates within and between tiles without a global sort.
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
    bit=(tl.full((B,),1,tl.uint32)<<(key.to(tl.uint32)&31)).to(tl.int32)
    old=tl.atomic_or(Seen+row*WORDS+key//32,bit,mask=member,sem='relaxed')
    member &= (old&bit)==0
    valid_count=tl.sum(member.to(tl.int32),0)
    if valid_count>0:tl.atomic_add(Counts+row,valid_count,sem='relaxed')
    if tl.sum((active&~member).to(tl.int32),0)>0:tl.atomic_or(Bad+row,1,sem='relaxed')
    if tile==0:
        tl.store(Overflow+row,real&(count>=0)&(count<=N-S)&(count+S>C))
        if ~good:tl.atomic_or(Bad+row,1,sem='relaxed')
    tl.store(Keys+row*C+i,tl.where(member,key,N).to(tl.int32),i<C)
    tl.store(SeedLower+row*S+i,tl.where(member,lo,-float('inf')),i<S)
    tl.store(Upper+row*C+i,tl.where(member,hi,float('inf')),i<C)


@tr.jit
def seed_winner(Keys,Lower,Upper,Count,Counts,Bad,Force,Enabled,
                K,P,Temp,Mapping,Seeds,Pos,Ranked,MetaI,MetaF,
                N:tl.constexpr,S:tl.constexpr,C:tl.constexpr,BS:tl.constexpr,
                FP64:tl.constexpr,DYNAMIC:tl.constexpr,FIXED_P:tl.constexpr):
    row=tl.program_id(0);j=tl.arange(0,BS)
    count=tl.load(Count+row)+S;k=tl.load(K+row);temp=tl.load(Temp+row)
    if DYNAMIC:p=tl.load(P+row)
    else:p=FIXED_P
    ready=((count>=S)&(count<=C)&(k>=1)&(k<=S)&
           (count==tl.load(Counts+row))&(tl.load(Bad+row)==0)&
           ~tl.load(Force)&tl.load(Enabled)&(temp>0.)&finite(temp)&(p>0.)&(p<=1.))
    valid=tl.full((),False,tl.int1)
    if ready:
        sk=tl.load(Keys+row*C+j,j<S,N)
        sl=tl.load(Lower+row*S+j,j<S,-float('inf'))
        su=tl.load(Upper+row*C+j,j<S,float('inf'))
        seed_ok=(j<S)&(sk>=0)&(sk<N)&finite(sl)&finite(su)&(sl<=su)
        ranked=tl.sort(tl.where(seed_ok,sl,-float('inf')),descending=True)
        kth=tl.max(tl.where(j==k-1,ranked,-float('inf')),0)
        sp=seed_ok&(su>=kth)
        req=tl.load(Mapping+row);seed=tl.load(Seeds+req);pos=tl.load(Pos+row)
        lscore,_=gumbel_noised_argmax(sl[None,:],tl.where(sp,sk,0)[None,:],
                                     sp[None,:],seed,pos,temp,False,FP64,False)
        best=tl.max(tl.where(sp,lscore,-float('inf')),0)
        win=tl.min(tl.where(sp&(lscore==best),j,BS),0)
        numeric=tl.sum((sp&~finite(lscore)).to(tl.int32),0)==0
        valid=(tl.sum(seed_ok.to(tl.int32),0)==S)&numeric&finite(kth)&finite(best)&(win<BS)
        if valid:
            wlo=tl.sum(tl.where(j==win,sl,0.),0)
            wkey=tl.sum(tl.where(j==win,sk,0),0)
            top_lo=tl.max(tl.where(seed_ok,sl,-float('inf')),0)
            tl.store(Ranked+row*BS+j,ranked)
            tl.store(MetaI+row*3+1,win)
            tl.store(MetaI+row*3+2,wkey)
            # Store the actual score in f64 even for f32 Gumbel; conversion
            # is lossless. Other fields are exactly representable in f32.
            tl.store(MetaF+row*4,kth.to(tl.float64))
            tl.store(MetaF+row*4+1,wlo.to(tl.float64))
            tl.store(MetaF+row*4+2,top_lo.to(tl.float64))
            tl.store(MetaF+row*4+3,best.to(tl.float64))
    tl.store(MetaI+row*3,valid.to(tl.int32))


@tr.jit
def scan_tiles(Keys,Upper,Count,MetaI,MetaF,P,Temp,Mapping,Seeds,Pos,
               TileI,TileF,N:tl.constexpr,S:tl.constexpr,C:tl.constexpr,
               B:tl.constexpr,NT:tl.constexpr,FP64:tl.constexpr,
               DYNAMIC:tl.constexpr,FIXED_P:tl.constexpr):
    row=tl.program_id(1);tile=tl.program_id(0);out=row*NT+tile
    count=tl.load(Count+row)+S
    ok=tl.load(MetaI+row*3)!=0
    # Neutral partials for unproved rows and padding tiles.
    members=tl.full((),0,tl.int32)
    possibilities=tl.full((),0,tl.int32)
    contenders=tl.full((),0,tl.int32)
    bad=tl.full((),False,tl.int1)
    top_hi=tl.full((),-float('inf'),tl.float32)
    upper_other=tl.full((),-float('inf'),tl.float64)
    sh=tl.full((),0.,tl.float64)
    if ok&(tile*B<count):
        i=tile*B+tl.arange(0,B)
        active=(i<count)&(i<C)
        keys=tl.load(Keys+row*C+i,active,N)
        hi=tl.load(Upper+row*C+i,active,float('inf'))
        kth=tl.load(MetaF+row*4).to(tl.float32)
        wlo=tl.load(MetaF+row*4+1).to(tl.float32)
        top_lo=tl.load(MetaF+row*4+2).to(tl.float32)
        win=tl.load(MetaI+row*3+1)
        # All raw lower endpoints were validated in pack_tiles. Nonseed
        # lower endpoints are not needed thereafter; only upper endpoints
        # determine whether a different token could beat our seed winner.
        member=active&(keys>=0)&(keys<N)&finite(hi)
        possible=member&(hi>=kth)
        other=possible&(i!=win);suffix=other&(hi>=wlo)
        members=tl.sum(member.to(tl.int32),0)
        possibilities=tl.sum(possible.to(tl.int32),0)
        contenders=tl.sum(suffix.to(tl.int32),0)
        bad=tl.sum((active&~member).to(tl.int32),0)>0
        top_hi=tl.max(tl.where(possible,hi,-float('inf')),0)
        if possibilities>0:
            req=tl.load(Mapping+row);seed=tl.load(Seeds+req);pos=tl.load(Pos+row)
            temp=tl.load(Temp+row)
            hscore,_=gumbel_noised_argmax(hi[None,:],tl.where(possible,keys,0)[None,:],
                                         possible[None,:],seed,pos,temp,False,FP64,False)
            bad |= tl.sum((possible&~finite(hscore)).to(tl.int32),0)>0
            upper_other=tl.max(tl.where(other,hscore,-float('inf')),0).to(tl.float64)
        if DYNAMIC:p=tl.load(P+row)
        else:p=FIXED_P
        if (contenders>0)&(p<1.):
            sh=_suffix_mass_upper(hi,suffix,top_lo)
    tl.store(TileI+out*4,members)
    tl.store(TileI+out*4+1,possibilities)
    tl.store(TileI+out*4+2,contenders)
    tl.store(TileI+out*4+3,bad.to(tl.int32))
    tl.store(TileF+out*3,top_hi.to(tl.float64))
    tl.store(TileF+out*3+1,upper_other)
    tl.store(TileF+out*3+2,sh)


@tr.jit
def combine_tiles(Count,MetaI,MetaF,Ranked,TileI,TileF,K,P,Done,Tokens,
                  S:tl.constexpr,BS:tl.constexpr,NT:tl.constexpr,BN:tl.constexpr,
                  DYNAMIC:tl.constexpr,FIXED_P:tl.constexpr):
    row=tl.program_id(0);i=tl.arange(0,BN)
    done=tl.full((),False,tl.int1)
    if tl.load(MetaI+row*3)!=0:
        at=row*NT+i
        count=tl.load(Count+row)+S;k=tl.load(K+row)
        members=tl.sum(tl.load(TileI+at*4,i<NT,0),0)
        m=tl.sum(tl.load(TileI+at*4+1,i<NT,0),0)
        r=tl.sum(tl.load(TileI+at*4+2,i<NT,0),0)
        bad=tl.max(tl.load(TileI+at*4+3,i<NT,0),0)!=0
        hi=tl.max(tl.load(TileF+at*3,i<NT,-float('inf')),0).to(tl.float32)
        upper_other=tl.max(tl.load(TileF+at*3+1,i<NT,-float('inf')),0)
        best=tl.load(MetaF+row*4+3)
        if (members==count)&~bad&(r<k)&(best>upper_other):
            if DYNAMIC:p=tl.load(P+row)
            else:p=FIXED_P
            keep=(r==0)|(p==1.)
            if ~keep:
                sh=tl.reduce(tl.load(TileF+at*3+2,i<NT,0.),0,add_hi)
                j=tl.arange(0,BS)
                ranked=tl.load(Ranked+row*BS+j)
                wlo=tl.load(MetaF+row*4+1).to(tl.float32)
                keep=_prefix_mass_proof(ranked,j,wlo,k,r,hi,p,m.to(tl.float64),sh)
            if keep:
                tl.store(Tokens+row,tl.load(MetaI+row*3+2).to(tl.int64))
                done=True
    tl.store(Done+row,done)


class TiledProof:
    """All temporary buffers have fixed CUDA Graph geometry."""
    def __init__(self,m,n,s,cap,tile,device):
        if tile not in (128,256,512) or tile<s:
            raise ValueError('initial token tile must be 128,256,512 and fit seeds')
        self.m=m;self.n=n;self.s=s;self.cap=cap;self.tile=tile
        self.nt=tr.cdiv(cap,tile);self.bs=tr.next_power_of_2(max(2,s))
        self.seen=torch.zeros((m,tr.cdiv(n,32)),device=device,dtype=torch.int32)
        self.ranked=torch.empty((m,self.bs),device=device,dtype=torch.float32)
        self.meta_i=torch.empty((m,3),device=device,dtype=torch.int32)
        self.meta_f=torch.empty((m,4),device=device,dtype=torch.float64)
        self.tile_i=torch.empty((m,self.nt,4),device=device,dtype=torch.int32)
        self.tile_f=torch.empty((m,self.nt,3),device=device,dtype=torch.float64)

    def pack(self,probe,seed,sl,su,t,sm,ids,count,lo,hi,screen_bad,rowwise,actual):
        words=tr.cdiv(self.n,32)
        clear_pack[(tr.cdiv(words,1024),self.m)](self.seen,probe.bad,probe.counts,count,
            probe.original_count,words,1024,num_warps=4)
        pack_tiles[(self.nt,self.m)](seed,sl,su,ids,count,lo,hi,sm,t,screen_bad,
            probe.keys,probe.lower,probe.upper,probe.bad,probe.counts,probe.overflow,self.seen,
            self.n,self.s,self.cap,self.tile,tr.cdiv(self.n,32),rowwise,actual,num_warps=4)

    def certify(self,probe,count,path):
        s=path.sampler;force=path.force|s.force;p=s.P if s.P is not None else s.K
        if s.dynamic or s.temp!=1.:
            # Native elementwise temperature on both buffers. Seed lower has
            # only M*S elements; not an approximate arithmetic substitution.
            apply_temperature(probe.lower,s.mapping,s.temperature)
            apply_temperature(probe.upper,s.mapping,s.temperature)
        seed_winner[(self.m,)](probe.keys,probe.lower,probe.upper,count,probe.counts,probe.bad,
            force,path.enabled[-1:],s.K,p,s.temperature,s.mapping,s.seeds,s.pos,
            self.ranked,self.meta_i,self.meta_f,self.n,self.s,self.cap,self.bs,
            s.fp64,s.dynamic,s.p,num_warps=4,enable_fp_fusion=False)
        scan_tiles[(self.nt,self.m)](probe.keys,probe.upper,count,self.meta_i,self.meta_f,p,
            s.temperature,s.mapping,s.seeds,s.pos,self.tile_i,self.tile_f,
            self.n,self.s,self.cap,self.tile,self.nt,s.fp64,s.dynamic,s.p,
            num_warps=4,enable_fp_fusion=False)
        combine_tiles[(self.m,)](count,self.meta_i,self.meta_f,self.ranked,self.tile_i,self.tile_f,
            s.K,p,probe.done,probe.tokens,self.s,self.bs,self.nt,tr.next_power_of_2(max(2,self.nt)),
            s.dynamic,s.p,num_warps=4,enable_fp_fusion=False)
