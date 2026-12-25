"""Startup-only explanation of a failed top-k/native-filter qualification.

This never changes a qualification result or participates in graph replay.
Inspect small row chunks rather than materializing additional Q*N buffers.
"""
def projection_issue(stock,actual,k,path=None,*,limit=4):
    import torch
    if stock.shape!=actual.shape or stock.dtype!=actual.dtype:
        return dict(issue='shape/dtype',stock_shape=list(stock.shape),actual_shape=list(actual.shape))
    rows,n=stock.shape
    totals=dict(missing_rows=0,extra_rows=0,value_rows=0,missing_ids=0,extra_ids=0,value_ids=0)
    details=[]
    for start in range(0,rows,8):
        a=stock[start:start+8];b=actual[start:start+8]
        ak=a.topk(k,dim=1).values[:,-1:]
        bk=b.topk(k,dim=1).values[:,-1:]
        am=a>=ak;bm=b>=bk
        missing=am&~bm;extra=bm&~am
        different=am&bm&(a.view(torch.int16)!=b.view(torch.int16))
        for key,mask in (('missing',missing),('extra',extra),('value',different)):
            counts=mask.sum(dim=1)
            totals[key+'_rows']+=int((counts>0).sum().item())
            totals[key+'_ids']+=int(counts.sum().item())
        bad=(missing|extra|different).any(dim=1).nonzero().flatten().tolist()
        for i in bad:
            if len(details)>=limit:break
            row=start+i
            ids=(missing[i]|extra[i]|different[i]).nonzero().flatten()[:8]
            d=dict(row=row,stock_kth=float(ak[i].item()),actual_kth=float(bk[i].item()),
                   tokens=ids.tolist(),stock=a[i,ids].float().tolist(),
                   actual=b[i,ids].float().tolist())
            if path is not None:
                state=getattr(path,'state',None) or {}
                if 'seed' in state:
                    d['is_seed']=(ids[:,None]==state['seed'][row][None,:]).any(dim=1).tolist()
                    d['seed_cutoff']=float(state['threshold'][row].item())
                    d['initial']=int(state['initial'][row].item())
                    d['terminal']=int(state['terminal'][row].item())
                done=getattr(path,'spec_done',None)
                if done is not None:d['compact_done']=bool(done[row].item())
                packet=getattr(path,'spec_packet_available',None)
                if packet is not None:d['packet_available']=bool(packet[row].item())
                keys=getattr(path,'spec_direct_keys',None)
                raw=getattr(path,'spec_direct_raw',None)
                if keys is not None and raw is not None:
                    d['in_direct_packet']=(ids[:,None]==keys[row][None,:]).any(dim=1).tolist()
                    found=ids[:,None]==keys[row][None,:]
                    vals=torch.where(found,raw[row][None,:].float(),-torch.inf).amax(dim=1)
                    d['direct_raw']=vals.tolist()
            details.append(d)
    return dict(issue='raw top-k' if details else 'native filter or nonfinite support',
                **totals,examples=details)
