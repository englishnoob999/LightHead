"""compact sampler certificate and upstream Gumbel, batched by independent row offsets."""
import triton as tr
import triton.language as tl
from lighthead.core.compact.kernels import p_cut,p_cut_runtime
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax

@tr.jit
def certify_rows(V,Keys,HeadGood,Force,Threshold,Good,Reason,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,P:tl.constexpr,TARGET:tl.constexpr,B:tl.constexpr,KPtr=None,PPtr=None,DYNAMIC:tl.constexpr=False,ActualM=None,ROW_HEAD:tl.constexpr=False,ExpectedCount=None,TopKThreshold=None,TOPK_TIE_POLICY:tl.constexpr=0,TopKTieLimit=None,DirectDone=None):
    row=tl.program_id(0)
    row_active=True
    if ActualM is not None:row_active=row<tl.load(ActualM)
    if row_active:
        V=V+row*M;Keys=Keys+row*M;Threshold=Threshold+row;Good=Good+row;Reason=Reason+row
        i=tl.arange(0,B)
        if DYNAMIC:
            k=tl.load(KPtr+row);p=tl.load(PPtr+row);target=1.0-p
        else:k=K;p=P;target=TARGET
        head=tl.load(HeadGood+row) if ROW_HEAD else tl.load(HeadGood)
        good=False;reason=3;threshold=0.0;kth=float("inf");tie_limit=N
        done=tl.full((),False,tl.int1) if DirectDone is None else tl.load(DirectDone+row)
        if head&done:
            good=True;reason=0;threshold=float('inf')
        elif head:
            x=tl.load(V+i,i<M,-float('inf')).to(tl.float32)
            keys=tl.load(Keys+i,i<M,N)
            valid=(i<M)&(keys>=0)&(keys<N)
            finite=tl.abs(x)<float('inf')
            # Duplicate valid token IDs would violate the head's set semantics.
            sorted_keys=tl.sort(tl.where(valid,keys,N),descending=False)
            prev=tl.gather(sorted_keys,tl.maximum(i-1,0),axis=0)
            duplicate=tl.sum(((i>0)&(sorted_keys<N)&(sorted_keys==prev)).to(tl.int32),0)>0
            n=tl.sum(valid.to(tl.int32),0)
            wellformed=(k>=1)&(n>=k)&(p>0.)&(p<=1.)&(~duplicate)&(tl.sum((valid&~finite).to(tl.int32),0)==0)&(tl.sum(((i<M)&~valid&((keys!=N)|(x!=-float("inf")))).to(tl.int32),0)==0)
            if ExpectedCount is not None:wellformed=wellformed&(n==tl.load(ExpectedCount+row))
            reason=4 # malformed -> full stock
            if wellformed:
                s=tl.sort(tl.where(valid,x,-float('inf')),descending=False)
                top=tl.max(s,0); kth=tl.max(tl.where(i==B-k,s,-float('inf')),0)
                active=(s>=kth)&(tl.abs(s)<float('inf'))
                tie_ok=True
                if TOPK_TIE_POLICY==1:
                    # Qrita/native Triton retains exactly K, selecting
                    # cutoff duplicates in ascending original token order.
                    if tl.sum(active.to(tl.int32),0)>k:
                        above=valid&(x>kth)
                        tied=valid&(x==kth)
                        need=k-tl.sum(above.to(tl.int32),0)
                        tied_ids=tl.sort(tl.where(tied,keys,N),descending=False)
                        tie_limit=tl.min(tl.where(i==need-1,tied_ids,N),0)
                        keep=above|(tied&(keys<=tie_limit))
                        tie_ok=(need>=1)&(tie_limit<N)&(tl.sum(keep.to(tl.int32),0)==k)
                        s=tl.sort(tl.where(keep,x,-float('inf')),descending=False)
                        active=(s>=kth)&(tl.abs(s)<float('inf'))
                    else:
                        tie_limit=tl.max(tl.where(valid&(x==kth),keys,-1),0)
                elif TOPK_TIE_POLICY==2:
                    # Unknown backend's tie semantics: use upstream only on
                    # rows whose Kth tie would actually have to be split.
                    tie_ok=tl.sum(active.to(tl.int32),0)==k
                m=tl.sum(active.to(tl.int32),0).to(tl.float64)
                threshold=kth;good=True;reason=0
                if p<1.0:
                    # Common case: one warp worth of actual top-k support, not
                    # 1024 FP64 lanes. Larger tied supports still use the same proof.
                    if B>32:
                        if m<=32.:
                            small=tl.gather(s,tl.arange(0,32)+B-32,axis=0)
                            if DYNAMIC:threshold,good=p_cut_runtime(small,kth,top,target,32)
                            else:threshold,good=p_cut(small,kth,top,TARGET,32)
                        else:
                            if DYNAMIC:threshold,good=p_cut_runtime(s,kth,top,target,B)
                            else:threshold,good=p_cut(s,kth,top,TARGET,B)
                    else:
                        if DYNAMIC:threshold,good=p_cut_runtime(s,kth,top,target,B)
                        else:threshold,good=p_cut(s,kth,top,TARGET,B)
                    reason=tl.where(good,0,1)
                if not tie_ok:
                    good=False;reason=1
                if tl.load(Force):
                    good=False;reason=1
        tl.store(Threshold,threshold);tl.store(Good,good);tl.store(Reason,reason)
        if TopKThreshold is not None:tl.store(TopKThreshold+row,kth)
        if TopKTieLimit is not None:tl.store(TopKTieLimit+row,tie_limit)
    else:
        # A dummy row is neutral to all batch-level route decisions.
        tl.store(Threshold+row,float('inf'));tl.store(Good+row,True);tl.store(Reason+row,0)
        if TopKThreshold is not None:tl.store(TopKThreshold+row,float('inf'))
        if TopKTieLimit is not None:tl.store(TopKTieLimit+row,N)

@tr.jit
def sample_rows(V,Keys,Threshold,Good,Mapping,Seeds,Pos,Out,M:tl.constexpr,N:tl.constexpr,B:tl.constexpr,FP64:tl.constexpr,TempPtr=None,DYNAMIC:tl.constexpr=False,ActualM=None,DirectDone=None,TopKThreshold=None,TopKTieLimit=None):
    row=tl.program_id(0)
    row_active=True
    if ActualM is not None:row_active=row<tl.load(ActualM)
    if row_active:
        V=V+row*M;Keys=Keys+row*M;Threshold=Threshold+row;Good=Good+row;Mapping=Mapping+row;Pos=Pos+row;Out=Out+row
        done=tl.full((),False,tl.int1) if DirectDone is None else tl.load(DirectDone+row)
        if tl.load(Good)&~done:
            i=tl.arange(0,B)
            keys=tl.load(Keys+i,i<M,N).to(tl.int64)
            # Ascending original token IDs give the native first-maximum tie rule.
            order=tl.sort((keys<<32)|i.to(tl.int64),descending=False)
            slots=(order&0xffffffff).to(tl.int32); ids=(order>>32).to(tl.int32)
            x=tl.load(V+slots,slots<M,-float('inf')).to(tl.float32)
            mask=(ids<N)&(x>=tl.load(Threshold))&(tl.abs(x)<float('inf'))
            if TopKThreshold is not None:
                kth=tl.load(TopKThreshold+row);tie_limit=tl.load(TopKTieLimit+row)
                mask=mask&((x>kth)|((x==kth)&(ids<=tie_limit)))
            req=tl.load(Mapping);seed=tl.load(Seeds+req);pos=tl.load(Pos)
            # Call the upstream JIT helper itself, not a new PRNG or reimplementation.
            if DYNAMIC:
                temp=tl.load(TempPtr+row);x=tl.where(mask,x,-float("inf"))
                value,idx=gumbel_noised_argmax(x,ids,mask,seed,pos,temp,False,FP64,False)
            else:value,idx=gumbel_noised_argmax(x,ids,mask,seed,pos,1.0,False,FP64,False)
            winner=tl.sum(tl.where(i==idx,ids,0),0)
            tl.store(Out,winner.to(tl.int64))
