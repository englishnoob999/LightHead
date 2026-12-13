"""Build independent shard assets from checkpoint; optional stock capture identity check."""
import argparse,json
from pathlib import Path
from .contract import geometry
from lighthead.utils.common import write,sha

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--capture',type=Path);a=p.parse_args()
    from lighthead.integration.vllm.contract import preflight
    n,d,s=geometry(preflight(a.model));a.out.mkdir(parents=True,exist_ok=False)
    import torch
    from lighthead.data.weights.prepare import load_model
    from lighthead.data.norm_weights.basis import load_tensor
    from lighthead.data.channel_layout.prepare import build
    from lighthead.data.checkpoint_tools.capture import digest
    man=dict(complete=False,model=str(a.model.resolve()),n=n,d=d,shard=s,assets={});write(a.out/'manifest.json',man)
    with torch.inference_mode():
        full,_=load_model(a.model,'cpu');norm=load_tensor(a.model,'model.norm.weight').flatten()
        for rank in range(2):
            w=full[rank*s:(rank+1)*s].contiguous();h=digest(w)
            if a.capture:
                meta=json.loads((a.capture/f'rank{rank}'/'head_meta.json').read_text())
                if (meta['sha256_fp16'],meta['n'],meta['k'],meta['rank'],meta['tp'])!=(h,s,d,rank,2):raise RuntimeError('stock capture identity mismatch')
            # FP64 channel statistics run on one GPU if available; asset is saved on CPU.
            q=w.to('cuda:0') if torch.cuda.is_available() else w
            asset=build(q,dict(n=s,k=d,vocab=s,dtype='torch.float16',sha256_fp16=h),norm,[],[],128,1024,42)
            f=a.out/f'asset_rank{rank}.pt';torch.save(asset,f);man['assets'][str(rank)]=dict(file=f.name,sha256=sha(f),weight=h);del q,asset
            write(a.out/'manifest.json',man)
    man['complete']=True;write(a.out/'manifest.json',man)
if __name__=='__main__':main()
