"""Strict compact layout. Arithmetic inherited from sparse screening; fail closed on capacity. M<=16."""
import triton as tr
import triton.language as tl
from lighthead.bounds.directed.kernels import au,ad,mu,md,sq_up,finite
from lighthead.bounds.screening.kernels import residual_step

@tr.jit
def initial_compact(C,QN,WN,R,A,HN,ZL,ZH,L,U,Membership,T,Ids,Count,Bad,N:tl.constexpr,NG:tl.constexpr,G:tl.constexpr,ACC:tl.constexpr,B:tl.constexpr,CAP:tl.constexpr):
    t=tl.program_id(1); i=tl.program_id(0)*B+tl.arange(0,B); g=tl.arange(0,G); p=t*N+i
    c=tl.load(C+p,i<N,0).to(tl.float32);qn=tl.load(QN+i,i<N,0);wn=tl.load(WN+i,i<N,0)
    hn=tl.load(HN+t);a=tl.load(A+t*NG+g,g<NG,0)
    r=tl.load(R+i[:,None]*NG+g[None,:],(i[:,None]<N)&(g[None,:]<NG),0)
    # FP16 RN output inverse-cell radius <= |c|*2^-10 + 2^-25.
    e=au(mu(mu(hn,qn),ACC),au(mu(tl.abs(c),0.0009765625),2.98023223876953125e-8))
    zl=ad(c,-e);zh=au(c,e)
    rad=tl.reduce(mu(r,a[None,:]),1,au);stock=mu(mu(hn,wn),ACC);total=au(rad,stock)
    lo=ad(zl,-total).to(tl.float16,fp_downcast_rounding="rtne").to(tl.float32);hi=au(zh,total).to(tl.float16,fp_downcast_rounding="rtne").to(tl.float32)
    ok=finite(zl)&finite(zh)&finite(lo)&finite(hi)&(lo<=hi)
    if tl.sum(((i<N)&~ok).to(tl.int32),0)>0:tl.atomic_or(Bad,1,sem='relaxed')
    seed=((tl.load(Membership+i,i<N,0)>>t)&1)!=0
    keep=(i<N)&~seed&((hi>=tl.load(T+t))|~ok)
    v=keep.to(tl.int32);nk=tl.sum(v,0);pos=tl.cumsum(v,0)-1
    if nk>0:
        base=tl.atomic_add(Count+t,nk,sem='relaxed');dst=base+pos
        if (base<0)|(base+nk>CAP):tl.atomic_or(Bad,1,sem='relaxed')
        valid=keep&(dst>=0)&(dst<CAP)
        slot=t*CAP+dst
        tl.store(Ids+slot,i,valid)
        tl.store(ZL+slot,zl,valid);tl.store(ZH+slot,zh,valid)
        tl.store(L+slot,lo,valid);tl.store(U+slot,hi,valid)

@tr.jit
def seed_membership(Seed,SL,SU,T,Membership,Bad,N:tl.constexpr,S:tl.constexpr,K:tl.constexpr,B:tl.constexpr):
    t=tl.program_id(0);j=tl.arange(0,B)
    r=tl.load(Seed+t*S+j,j<S,0).to(tl.int32);l=tl.load(SL+t*S+j,j<S,-float('inf'));u=tl.load(SU+t*S+j,j<S,0)
    ids=tl.sort(tl.where(j<S,r,N),descending=False)
    prev=tl.gather(ids,tl.maximum(j-1,0),axis=0)
    if tl.sum(((j>0)&(ids<N)&(ids==prev)).to(tl.int32),0)>0:tl.atomic_or(Bad,1,sem="relaxed")
    valid=(r>=0)&(r<N);good=valid&finite(l)&finite(u)&(l<=u)
    # IDs unique by construction: topk of unique (value,id) keys or torch.topk.
    if tl.sum(((j<S)&~good).to(tl.int32),0)>0:tl.atomic_or(Bad,1,sem='relaxed')
    vals=tl.sort(l,descending=True);threshold=tl.sum(tl.where(j==K-1,vals,0.),0)
    tl.store(T+t,threshold);tl.atomic_or(Membership+r,tl.full((B,),1,tl.int32)<<t,(j<S)&valid,sem="relaxed")

@tr.jit
def norms(H,Perm,Inv,HP,HN,A,Bad,D:tl.constexpr,NG:tl.constexpr,G:tl.constexpr,BD:tl.constexpr,BG:tl.constexpr,W:tl.constexpr):
    t=tl.program_id(1);g=tl.program_id(0)
    # Runtime branches must not share SSA names with different tensor shapes.
    if g==NG:
        j_full=tl.arange(0,BD)
        h=tl.load(H+t*D+j_full,j_full<D,0).to(tl.float32)
        if tl.sum(((j_full<D)&~finite(h)).to(tl.int32),0)>0:tl.atomic_or(Bad,1,sem='relaxed')
        tl.store(HN+t,sq_up(tl.reduce(mu(h,h),0,au)))
    else:
        j_group=tl.arange(0,BG)
        i=g*G+j_group;r=tl.load(Perm+i,j_group<G,0).to(tl.int64)
        v=tl.load(H+t*D+r,j_group<G,0);tl.store(HP+t*D+i,v,j_group<G)
        f=v.to(tl.float32)
        if W:f=f*tl.load(Inv+i,j_group<G,1)
        tl.store(A+t*NG+g,sq_up(tl.reduce(mu(f,f),0,au)))

@tr.jit
def refine_compact(H,A,HN,Ids,Count,P0,S0,R0,P1,S1,R1,WN,ZL,ZH,L,U,T,Membership,Terminal,MidL,MidU,FinalL,FinalU,Bad,N:tl.constexpr,D:tl.constexpr,QG:tl.constexpr,NG:tl.constexpr,ACC:tl.constexpr,B:tl.constexpr,G:tl.constexpr,CTA:tl.constexpr,CAP:tl.constexpr,SNAP:tl.constexpr):
    t=tl.program_id(1);p0=tl.program_id(0);j=tl.arange(0,B);g=tl.arange(0,G)
    raw=tl.load(Count+t)
    if (raw<0)|(raw>CAP):tl.atomic_or(Bad,1,sem='relaxed')
    count=tl.where((raw>=0)&(raw<=CAP),raw,0)
    h=tl.load(H+t*D+j,j<D,0).to(tl.float32);a=tl.load(A+t*NG+g,g<NG,0);hn=tl.load(HN+t);threshold=tl.load(T+t)
    for p in range(p0,count,CTA):
        slot=t*CAP+p;r=tl.load(Ids+slot).to(tl.int64)
        if (r>=0)&(r<N):
            stock=mu(mu(hn,tl.load(WN+r)),ACC)
            zl=tl.load(ZL+slot);zh=tl.load(ZH+slot);l=tl.load(L+slot);u=tl.load(U+slot)
            zl,zh,l,u,ok=residual_step(h,a,stock,j,g,r,P0,S0,R0,zl,zh,l,u,D,QG,NG)
            if ~ok:tl.atomic_or(Bad,1,sem='relaxed')
            if SNAP:tl.store(MidL+slot,l);tl.store(MidU+slot,u)
            if (u>=threshold)|~ok:
                zl,zh,l,u,ok2=residual_step(h,a,stock,j,g,r,P1,S1,R1,zl,zh,l,u,D,QG,NG)
                if ~ok2:tl.atomic_or(Bad,1,sem='relaxed')
                if (u>=threshold)|~ok2:
                    tl.atomic_or(Membership+r,1<<t,sem='relaxed');tl.atomic_add(Terminal+t,1,sem='relaxed')
            if SNAP:tl.store(FinalL+slot,l);tl.store(FinalU+slot,u)
        else:tl.atomic_or(Bad,1,sem='relaxed')

@tr.jit
def compact_union(Membership,Ids,Flags,Count,Bad,N:tl.constexpr,CAP:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);flags=tl.load(Membership+i,i<N,0)
    keep=(i<N)&(flags!=0);v=keep.to(tl.int32);nk=tl.sum(v,0);pos=tl.cumsum(v,0)-1
    if nk>0:
        base=tl.atomic_add(Count,nk,sem='relaxed');dst=base+pos
        if (base<0)|(base+nk>CAP):tl.atomic_or(Bad,1,sem='relaxed')
        valid=keep&(dst>=0)&(dst<CAP)
        tl.store(Ids+dst,i,valid);tl.store(Flags+dst,flags,valid)

@tr.jit
def pack_sparse(Ids,Flags,Count,Values,Keys,Out,Bad,N:tl.constexpr,R:tl.constexpr,CAP:tl.constexpr,B:tl.constexpr):
    t=tl.program_id(1);j=tl.program_id(0)*B+tl.arange(0,B);c=tl.load(Count)
    active=(j<R)&(j<c)&(c>=0)&(c<=R)
    r=tl.load(Ids+j,active,N);flags=tl.load(Flags+j,active,0);valid=(r>=0)&(r<N);keep=active&valid&(((flags>>t)&1)!=0)
    v=tl.load(Values+t*R+j,j<R,0).to(tl.float32)
    if tl.sum((active&(~valid|(keep&~finite(v)))).to(tl.int32),0)>0:tl.atomic_or(Bad,1,sem='relaxed')
    tl.store(Keys+t*CAP+j,tl.where(keep,r,N),j<CAP);tl.store(Out+t*CAP+j,tl.where(keep,v,-float('inf')),j<CAP)

@tr.jit
def scatter(Keys,V,Y,N:tl.constexpr,CAP:tl.constexpr,B:tl.constexpr):
    t=tl.program_id(1);j=tl.program_id(0)*B+tl.arange(0,B);r=tl.load(Keys+t*CAP+j,j<CAP,N);v=tl.load(V+t*CAP+j,j<CAP,0)
    tl.store(Y+t*N+r,v,(j<CAP)&(r>=0)&(r<N))

@tr.jit
def materialize_mask(Membership,Mask,N:tl.constexpr,B:tl.constexpr):
    t=tl.program_id(1);j=tl.program_id(0)*B+tl.arange(0,B);v=tl.load(Membership+j,j<N,0)
    tl.store(Mask+t*N+j,((v>>t)&1)!=0,j<N)

@tr.jit
def validate_counts(Initial,Terminal,T,HN,Bad,CAP:tl.constexpr,M:tl.constexpr,B:tl.constexpr):
    t=tl.arange(0,B);a=tl.load(Initial+t,t<M,0);b=tl.load(Terminal+t,t<M,0);th=tl.load(T+t,t<M,0);hn=tl.load(HN+t,t<M,0)
    ok=(a>=0)&(a<=CAP)&(b>=0)&(b<=a)&finite(th)&finite(hn)
    if tl.sum(((t<M)&~ok).to(tl.int32),0)>0:tl.atomic_or(Bad,1,sem='relaxed')

@tr.jit
def merge_seed(In,Out,L:tl.constexpr,NT:tl.constexpr,S:tl.constexpr,B:tl.constexpr,FINAL:tl.constexpr):
    t=tl.program_id(1);tile=tl.program_id(0);j=tl.arange(0,B);i=tile*B+j
    v=tl.load(In+t*L+i,i<L,-9223372036854775808);s=tl.sort(v,descending=True)
    if FINAL:tl.store(Out+t*S+j,0xffffffff-(s&0xffffffff),j<S)
    else:tl.store(Out+(t*NT+tile)*S+j,s,j<S)

@tr.jit
def flags_from_mask(Mask,Ids,Count,Flags,N:tl.constexpr,M:tl.constexpr,MB:tl.constexpr,CAP:tl.constexpr,B:tl.constexpr):
    j=tl.program_id(0)*B+tl.arange(0,B);t=tl.arange(0,MB);c=tl.load(Count)
    r=tl.load(Ids+j,(j<CAP)&(j<c)&(c<=CAP),N);v=tl.load(Mask+t[:,None]*N+r[None,:],(t[:,None]<M)&(r[None,:]>=0)&(r[None,:]<N),0).to(tl.int32)
    f=tl.sum(v<<t[:,None],0);tl.store(Flags+j,f,j<CAP)

@tr.jit
def legacy_keys(Ids,Count,Values,Mask,Keys,Out,N:tl.constexpr,CAP:tl.constexpr,B:tl.constexpr):
    t=tl.program_id(1);j=tl.program_id(0)*B+tl.arange(0,B);c=tl.load(Count);active=(j<CAP)&(j<c)&(c>=0)&(c<=CAP)
    r=tl.load(Ids+j,active,N);valid=active&(r>=0)&(r<N);keep=tl.load(Mask+t*N+r,valid,0).to(tl.int1)&valid
    v=tl.load(Values+t*CAP+j,keep,-float('inf'));tl.store(Keys+t*CAP+j,tl.where(keep,r,N),j<CAP);tl.store(Out+t*CAP+j,v,j<CAP)

@tr.jit
def stage_inputs(H,I,Seeds,Mapping,Positions,X,S,P,D:tl.constexpr,B:tl.constexpr,real_m=0,ActualM=None):
    t=tl.program_id(0);j=tl.arange(0,B);r=t
    if ActualM is not None:
        # Duplicate a valid row, including its RNG metadata; never read padding
        # from vLLM's buffers. The runner discards the duplicate outputs.
        r=tl.where(t<real_m,t,0)
        tl.store(ActualM,real_m,t==0)
    i=tl.load(I+r).to(tl.int64);req=tl.load(Mapping+r).to(tl.int64)
    tl.store(X+t*D+j,tl.load(H+i*D+j,j<D,0),j<D)
    tl.store(S+t,tl.load(Seeds+req).to(tl.int64));tl.store(P+t,tl.load(Positions+i).to(tl.int64))


@tr.jit
def stage_inputs_dynamic(H,I,Seeds,Mapping,Positions,TopK,TopP,Temp,X,S,P,KOut,POut,TOut,D:tl.constexpr,B:tl.constexpr,real_m=0,ActualM=None):
    t=tl.program_id(0);j=tl.arange(0,B);r=t
    if ActualM is not None:
        r=tl.where(t<real_m,t,0)
        tl.store(ActualM,real_m,t==0)
    i=tl.load(I+r).to(tl.int64);req=tl.load(Mapping+r).to(tl.int64)
    tl.store(X+t*D+j,tl.load(H+i*D+j,j<D,0),j<D)
    tl.store(S+t,tl.load(Seeds+req).to(tl.int64));tl.store(P+t,tl.load(Positions+i).to(tl.int64))
    temp=tl.load(Temp+req).to(tl.float32)
    k=tl.load(TopK+req).to(tl.int32);p=tl.load(TopP+req).to(tl.float32)
    valid=(temp==0.)|((temp>=2.**-80)&(temp<=2.**80)&(p>0.)&(p<=1.)&(k>=1))
    tl.store(KOut+t,tl.where(valid,tl.where(temp==0.,1,k),0))
    tl.store(POut+t,tl.where(temp==0.,1.,p))
    tl.store(TOut+t,temp)


def stage_request(hidden,indices,seeds,mapping,positions,x,out_seeds,out_pos,sampler,states,actual_m=None):
    """No host-device copies or graph recapture for changes in sampling parameters."""
    m,d=x.shape
    stage_inputs_dynamic[(m,)](hidden,indices,seeds,mapping,positions,states.top_k.gpu,states.top_p.gpu,states.temperature.gpu,x,out_seeds,out_pos,sampler.K,sampler.P,sampler.temperature,d,tr.next_power_of_2(d),indices.numel(),actual_m,num_warps=4)


@tr.jit
def dummy_finite(Logits,ActualM,N:tl.constexpr):
    row=tl.program_id(0)
    if row>=tl.load(ActualM):tl.store(Logits+row*N,0.)

@tr.jit
def plan_direct_compact(Done,HeadGood,Force,Threshold,Good,Reason,Need,
                        M:tl.constexpr,B:tl.constexpr,ActualM=None):
    """Neutral sampler state for all-direct rows; otherwise run old kernels."""
    row=tl.arange(0,B)
    live=row<M
    if ActualM is not None:live &= row<tl.load(ActualM)
    n=tl.sum(live.to(tl.int32),0)
    pending=tl.sum((live&~tl.load(Done+row,live,False)).to(tl.int32),0)
    skip=(n>0)&(pending==0)&tl.load(HeadGood)&~tl.load(Force)
    tl.store(Need,~skip)
    if skip:
        # Identical to certify_rows's head&done branch, including neutral
        # padding. No token write: restore_direct_tokens remains the sole
        # writer of proved tokens after the unchanged route/fallback logic.
        tl.store(Threshold+row,float('inf'),row<M)
        tl.store(Good+row,True,row<M)
        tl.store(Reason+row,0,row<M)


@tr.jit
def restore_direct_tokens(Done,Tokens,Out,Route,M:tl.constexpr,B:tl.constexpr):
    row=tl.arange(0,B);route=tl.load(Route)
    use=(row<M)&tl.load(Done+row,row<M,False)&((route==0)|(route==1)|(route==5))
    tl.store(Out+row,tl.load(Tokens+row,use,0),use)


@tr.jit
def dummy_direct_rows(Logits,Done,N:tl.constexpr):
    row=tl.program_id(0)
    if tl.load(Done+row):tl.store(Logits+row*N,0.)


@tr.jit
def plan_query_rescue(Reason,HeadGood,Ids,Count,Flag,Candidate,M:tl.constexpr,Q:tl.constexpr,B:tl.constexpr,ActualM=None):
    # Select only inconclusive top-p certificates. Invalid head/contracts
    # and excessive rescue counts retain the original whole-batch route.
    i=tl.arange(0,B);active=i<M
    if ActualM is not None:active=active&(i<tl.load(ActualM))
    reason=tl.load(Reason+i,active,0)
    retry=active&(reason==1)
    n=tl.sum(retry.to(tl.int32),0)
    other=tl.sum((active&(reason!=0)&(reason!=1)).to(tl.int32),0)
    take=tl.load(HeadGood)&(other==0)&(n>0)&(n<=Q)&(n<tl.sum(active.to(tl.int32),0))
    ordered=tl.sort(tl.where(retry,i,M),descending=False)
    # Safe duplicate row zero for unused slots, including unconditional warmup.
    tl.store(Ids+i,tl.where(take&(ordered<M),ordered,0).to(tl.int64),i<Q)
    tl.store(Count,tl.where(take,n,0));tl.store(Flag,take)
    malformed=tl.sum((active&(reason==4)).to(tl.int32),0)>0
    tl.store(Candidate,tl.load(HeadGood)&(n>0)&~malformed&~take)

@tr.jit
def scatter_query_tokens(Ids,Count,Tokens,Out,Q:tl.constexpr,B:tl.constexpr):
    i=tl.arange(0,B);valid=(i<Q)&(i<tl.load(Count))
    row=tl.load(Ids+i,valid,0);token=tl.load(Tokens+i,valid,0)
    tl.store(Out+row,token,valid)
