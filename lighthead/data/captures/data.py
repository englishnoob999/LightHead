"""Load hidden-only captures without materializing a Q x V logits tensor."""
import json
import torch
from lighthead.data.weights.prepare import load_model
from lighthead.data.geometry_io.experiment import load_capture

def load(a):
    asset=torch.load(a.asset,map_location='cpu',weights_only=True)
    m=json.loads((a.capture/'manifest.json').read_text());meta=json.loads((a.capture/'head_meta.json').read_text())
    if m.get('kind') in ('stock_hidden_rows','prefill_hidden_only_v088'):
        if not m['complete'] or not m['files']:raise ValueError('incomplete prefill capture')
        hs=[];labels=[];left=a.limit or m['rows'];ref=None
        for f in m['files']:
            if left<=0:break
            z=torch.load(a.capture/f,map_location='cpu',weights_only=True);h=z['hidden'][:left]
            if h.ndim!=2 or h.shape[1]!=meta['k'] or h.dtype!=torch.float16 or not torch.isfinite(h).all():raise ValueError('invalid hidden rows')
            hs.append(h);labels.extend((z['request_index'],j) for j in range(len(h)));left-=len(h)
        h=torch.cat(hs)
        if len(h)!=min(a.limit or m['rows'],m['rows']):raise ValueError('row count mismatch')
    else:h,ref,labels,meta=load_capture(a.capture,a.limit,False)
    w,wm=load_model(a.model,a.device)
    if asset.get('version')!=1 or not asset.get('data_free') or any(x[k]!=meta[k] for x in (asset['meta'],wm) for k in ('n','k','vocab','sha256_fp16')):raise ValueError('asset/capture/checkpoint mismatch')
    # Keep capture on CPU; copy one row at a time, no huge GPU reference.
    return asset,w[:meta['vocab']],h,ref,labels
