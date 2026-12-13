import argparse, csv, json, os, time

def write_json(p,d):
    p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n')



def load_capture(root,limit,skip_first):
    import torch
    m=json.loads((root/'manifest.json').read_text()); meta=json.loads((root/'head_meta.json').read_text())
    if not m['complete'] or not m['files']:raise ValueError('incomplete capture')
    h=[];z=[];labels=[]
    for filename in m['files']:
        d=torch.load(root/filename,map_location='cpu',weights_only=True)
        if d['hidden'].ndim!=2 or d['hidden'].shape[1]!=meta['k'] or d['reference'].shape!=(len(d['hidden']),meta['vocab']) or d['hidden'].dtype!=torch.float16 or d['reference'].dtype!=torch.float16 or len(d['tokens'])!=len(d['hidden']):raise ValueError('capture shape/dtype mismatch')
        start=int(skip_first);h.append(d['hidden'][start:]);z.append(d['reference'][start:]);labels.extend((d['request']['index'],i+1) for i in range(start,len(d['hidden'])))
    h=torch.cat(h);z=torch.cat(z)
    if limit:h=h[:limit];z=z[:limit];labels=labels[:limit]
    if not len(h) or not torch.isfinite(h).all() or not torch.isfinite(z).all():raise ValueError('empty/nonfinite capture')
    return h,z,labels,meta



def load_asset(path,meta):
    import torch
    d=torch.load(path,map_location='cpu',weights_only=True)
    if d['sha256_fp16']!=meta['sha256_fp16'] or int(d['vocab'])!=meta['vocab']:raise ValueError('asset not for this captured FP16 head')
    m=d['mapping'];c=d['centroids']
    if m.ndim!=2 or m.dtype not in (torch.int32,torch.int64) or m.numel()!=meta['vocab'] or c.shape!=(len(m),meta['k']) or not torch.equal(m.flatten().long().sort().values,torch.arange(meta['vocab'])) or not torch.isfinite(c).all() or (c.double().norm(dim=1)==0).any():raise ValueError('invalid asset partition/centroids')
    return m.long(),c



def csvwrite(p,rows):
    if not rows:raise ValueError('empty results')
    with p.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)



def intlist(x):
    if x.lower() in ('none',''):return []
    v=[int(s) for s in x.split(',')]
    if min(v)<1 or len(v)!=len(set(v)):raise argparse.ArgumentTypeError('positive unique integers')
    return v



def residual_list(s):
    if s.lower() in ('none',''):return []
    try: specs=[tuple(map(int,x.split(':'))) for x in s.split(',')]
    except ValueError:raise argparse.ArgumentTypeError('use bits:group, e.g. 4:128,4:32')
    if any(len(x)!=2 or x[0] not in (4,8) or x[1]<1 for x in specs) or len(set(specs))!=len(specs):raise argparse.ArgumentTypeError('invalid residual specs')
    return specs


