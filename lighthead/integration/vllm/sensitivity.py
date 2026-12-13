"""Raw INT5 vs FP16 on real hidden rows. No language task score or PPL claim."""
import argparse,os,json
from pathlib import Path
from lighthead.utils.common import write,csvwrite,sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','asset','capture','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--tuning-plan',type=Path)
    p.add_argument('--rows',type=int,default=256);p.add_argument('--batch-sizes',nargs='+',type=int,default=[1,2,4,8,16]);p.add_argument('--sample-k',type=int,default=20);a=p.parse_args()
    if min(a.batch_sizes)<1 or max(a.batch_sizes)>16 or a.rows<max(a.batch_sizes):p.error('invalid shape/rows')
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',VLLM_MARLIN_USE_ATOMIC_ADD='0');os.environ.pop('VLLM_BATCH_INVARIANT',None)
    import torch
    import torch.nn.functional as F
    from lighthead.data.captures.data import load
    from lighthead.native.lt_backend.head import NativeRescoreHead
    from lighthead.tuning.runtime import load_plan,bind
    from .contract import preflight
    preflight(a.model);a.device='cuda';a.limit=0
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    if hasattr(torch.backends.cuda.matmul,'allow_fp16_accumulation'):torch.backends.cuda.matmul.allow_fp16_accumulation=False
    a.out.mkdir(parents=True,exist_ok=False);write(a.out/'manifest.json',dict(complete=False))
    with torch.inference_mode():
        asset,w,hs,_,labels=load(a);h=NativeRescoreHead(w,asset,'progressive_int5',256,9,3,512,'humming',pipeline='optimized',warps=4,seed_backend='hierarchical');configs=load_plan(a.tuning_plan,h,sha(a.asset),'progressive_int5',a.batch_sizes);bind(h,configs)
        # Use the end of the capture, independent of the tuning train half.
        start=max(len(hs)//2,len(hs)-a.rows);rows=[]
        for m in a.batch_sizes:
            for i in range(start,len(hs)-m+1,m):
                x=hs[i:i+m].to(w.device).contiguous();ref=F.linear(x,w);q=h.layers[0](x.index_select(1,h.perm).contiguous())[:,:h.n]
                if q.shape!=ref.shape or not bool(torch.isfinite(q).all()):raise RuntimeError('unexpected approximate output')
                rid=ref.topk(a.sample_k,dim=1).indices;qid=q.topk(a.sample_k,dim=1).indices;err=(q.float()-ref.float()).abs()
                recall=(rid[:,:,None]==qid[:,None,:]).any(dim=-1).sum(-1);top1=q.argmax(dim=1)==ref.argmax(dim=1)
                for j in range(m):rows.append(dict(m=m,row=i+j,request=labels[i+j][0],top1_equal=bool(top1[j]),topk_recall=float(recall[j])/a.sample_k,mean_abs=float(err[j].mean()),max_abs=float(err[j].max())))
            csvwrite(a.out/'rows.csv',rows)
        write(a.out/'manifest.json',dict(complete=True,source='raw_int5_only_real_capture_tail',sample_k=a.sample_k,rows=len(rows)))
if __name__=='__main__':main()
