"""Deduplicate the validated candidate lists without scanning M*N masks.

A single vocabulary bitset tracks union membership (one bit per token, not
one dense mask per row). Each candidate is visited once; atomic OR returns
the previous bit, so only its first occurrence appends an ID. Validated
seed/terminal lists and mask membership remain the certificate. Malformed
lists and capacity overflow retain the existing Native fallback.
"""
import os
import torch
import triton as tr
import triton.language as tl
from .sparse_mask import sparse_mask_enabled


def enabled():
    return sparse_mask_enabled() and os.getenv('LIGHTHEAD_SPARSE_UNION','1')!='0'


def select_spec(path,state):
    """Opt-in speculative sparse union, only with the validated-list path.

    Evaluated at graph construction, not from GPU values on replay. Record
    the selected route so timing/qualification can identify actual usage.
    Ordinary-mode selection and the global sparse-union disable stay intact.
    """
    use=(os.getenv('LIGHTHEAD_SPEC_SPARSE_UNION','0')=='1' and enabled()
         and getattr(path.head,'sparse_initial_store',False))
    if use and not getattr(path,'spec_sparse_union',False):
        print(f'[LightHead] Spec sparse Native rescue union enabled M={path.m} path={type(path).__name__}',flush=True)
    path.spec_sparse_union=use
    state['spec_sparse_union']=use
    return use


@tr.jit
def _union(Seed,Terminal,Count,Mask,Seen,Ids,Total,Bad,
           M:tl.constexpr,N:tl.constexpr,S:tl.constexpr,CAP:tl.constexpr,
           B:tl.constexpr,CTAS:tl.constexpr,ActualM=None,Rows=None,
           GROUP:tl.constexpr=None,Pruned=None,PrunedCount=None,PC:tl.constexpr=0):
    row=tl.program_id(1);pid=tl.program_id(0)
    active=True if ActualM is None else row<tl.load(ActualM)
    if Rows is not None:
        member=tl.load(Rows+row)
        # Legacy callers supply a boolean pending mask. Spec callers supply
        # row_bad for primary group 0, or explicit -1/0/1 retry labels.
        if GROUP is None:active=active&(member!=0)
        else:active=active&(member==GROUP)
    if active:
        raw=tl.load(Count+row)
        count_ok=(raw>=0)&(raw<=N-S)
        if ~count_ok:tl.atomic_or(Bad,1,sem='relaxed')
        count=tl.where(count_ok,raw,0)
        total=S+count
        use_pruned=tl.full((),False,tl.int1)
        if PrunedCount is not None:
            pc=tl.load(PrunedCount+row)
            use_pruned=pc>=0
            pc_ok=(pc>0)&(pc<=PC)&(pc<=total)
            if use_pruned&~pc_ok:tl.atomic_or(Bad,1,sem='relaxed')
            total=tl.where(use_pruned,tl.where(pc_ok,pc,0),total)
        for start in range(pid*B,total,CTAS*B):
            j=start+tl.arange(0,B)
            live=j<total
            seed=j<S
            a=tl.load(Seed+row*S+j,live&seed&~use_pruned,-1).to(tl.int64)
            b=tl.load(Terminal+row*N+j-S,live&~seed&~use_pruned,-1).to(tl.int64)
            key=tl.where(seed,a,b)
            if PrunedCount is not None:
                p=tl.load(Pruned+row*PC+j,live&use_pruned,-1).to(tl.int64)
                key=tl.where(use_pruned,p,key)
            valid=live&(key>=0)&(key<N)
            keep=valid&tl.load(Mask+row*N+key,valid,False)
            if tl.sum((live&~keep).to(tl.int32),0)>0:
                tl.atomic_or(Bad,1,sem='relaxed')
            bit=(tl.full((B,),1,tl.uint32)<<(key.to(tl.uint32)&31)).to(tl.int32)
            old=tl.atomic_or(Seen+key//32,bit,mask=keep,sem='relaxed')
            unique=keep&((old&bit)==0)
            flags=unique.to(tl.int32)
            n=tl.sum(flags,0)
            pos=tl.cumsum(flags,0)-1
            if n>0:
                base=tl.atomic_add(Total,n,sem='relaxed')
                dst=base+pos
                if (base<0)|(base+n>N):tl.atomic_or(Bad,1,sem='relaxed')
                # Route planner sees the full count and takes Stock on
                # overflow. Never claim a partial union as a complete one.
                tl.store(Ids+dst,key.to(tl.int32),unique&(dst>=0)&(dst<CAP))


def compact(state,ids,count,bad,n,m,cap,actual_m=None,rows=None,*,group=None):
    if group is not None and rows is None:raise ValueError('group requires row labels')
    seen=torch.zeros(tr.cdiv(n,32),device=ids.device,dtype=torch.int32)
    s=state['seed'].shape[1]
    ctas=4
    pruned=state.get('pruned_union_keys')
    pruned_count=state.get('pruned_union_count')
    _union[(ctas,m)](state['seed'],state['terminal_ids'],state['terminal'],
        state['mask'],seen,ids,count,bad,m,n,s,cap,64,ctas,actual_m,rows,group,
        Pruned=pruned,PrunedCount=pruned_count,PC=pruned.shape[1] if pruned is not None else 0,num_warps=2)
