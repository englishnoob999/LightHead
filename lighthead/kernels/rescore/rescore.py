"""Graph-safe fixed-capacity gather/linear/scatter and dynamic reference path."""
import torch
import torch.nn.functional as F

BACKENDS=('triton','native_dynamic','native_fixed','hybrid')

def fixed_ids(ids,count,rows,n,cap):
    # Uninitialized entries in ids are never used as an address.
    valid=(torch.arange(rows,device=ids.device)<count.reshape(())) & (count.reshape(())<=cap)
    safe=torch.where(valid,ids[:rows].long(),0)
    return safe,valid

def fixed_native(x,w,ids,count,out,rows,cap,gather='torch',mark=None):
    """out has N+1 entries; last entry is a dummy scatter target. No host sync."""
    n,d=w.shape
    if not 0<rows<=n or cap>rows:raise ValueError('invalid native capacity')
    if gather=='torch':
        safe,valid=fixed_ids(ids,count,rows,n,cap)
        # Torch baseline intentionally reads row 0 for padding. Dummy slots ignored.
        ww=w.index_select(0,safe)
        if mark:mark('native_gather')
        values=F.linear(x,ww).flatten()
        if mark:mark('native_linear')
        dest=torch.where(valid,safe,n)
        out.scatter_(0,dest,torch.where(valid,values,-torch.inf))
    elif gather=='fused':
        import triton as tr
        from .kernels import gather_rows,scatter_rows
        ww=torch.empty((rows,d),device=w.device,dtype=w.dtype)
        gather_rows[(rows,1)](w,ids,count,ww,d,rows,cap,tr.next_power_of_2(d),num_warps=4)
        if mark:mark('native_gather')
        values=F.linear(x,ww).flatten()
        if mark:mark('native_linear')
        scatter_rows[(tr.cdiv(rows,128),)](ids,count,values,out,rows,cap,128)
    else:raise ValueError(gather)
    if mark:mark('native_scatter')
    return out[:n]

def dynamic_native(x,w,ids,count,out,cap,mark=None):
    n=int(count.item())
    if mark:mark('native_count_sync')
    if 0<n<=cap:
        ii=ids[:n].long();ww=w.index_select(0,ii)
        if mark:mark('native_gather')
        v=F.linear(x,ww).flatten()
        if mark:mark('native_linear')
        out.scatter_(0,ii,v)
        if mark:mark('native_scatter')
    return out[:w.shape[0]]

def effective_cap(a,n,cap):
    return min(cap,a.native_rows,n) if a.rescore_backend=='native_fixed' else min(cap,n)
