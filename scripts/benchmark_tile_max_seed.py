"""Fast synthetic selector microbenchmark; no model load or sampling claim."""
import argparse
import statistics
import torch
from lighthead.native.lt_backend.tile_max_seed import tile_max_seed_ids


def measure(fn,rounds,iters):
    side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(5):out=fn()
    torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=fn()
    for _ in range(5):graph.replay()
    values=[]
    for _ in range(rounds):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(iters):graph.replay()
        b.record();b.synchronize()
        values.append(a.elapsed_time(b)*1000/iters)
    return statistics.median(values),out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vocab',type=int,default=248320)
    p.add_argument('--rows',type=int,nargs='+',default=[64,128])
    p.add_argument('--seeds',type=int,default=32)
    p.add_argument('--iters',type=int,default=50)
    p.add_argument('--rounds',type=int,default=5)
    a=p.parse_args()
    if min(a.vocab,a.seeds,a.iters,a.rounds,*a.rows)<1 or a.seeds>(a.vocab+127)//128:p.error('invalid geometry')
    torch.manual_seed(127)
    print('Synthetic FP16 CUDA Graph selector only; tile-max includes full coarse-score reread.')
    print('M  PerTile     native_us    tile-max_us    saved_us    seed_overlap')
    for m in a.rows:
        y=torch.randn((m,a.vocab),dtype=torch.float16,device='cuda')
        bad=torch.zeros(m,device='cuda',dtype=torch.int32)
        baseline,reference=measure(lambda:y.topk(a.seeds,dim=1).indices,a.rounds,a.iters)
        for r in (1,2,4):
            pilot,ids=measure(lambda:tile_max_seed_ids(y,a.seeds,bad,per_tile=r),a.rounds,a.iters)
            assert not bool(bad.any())
            overlap=(ids[:,:,None]==reference[:,None,:]).any(-1).float().mean().item()
            print(f'{m:3d} {r:7d} {baseline:13.2f} {pilot:14.2f} {baseline-pilot:11.2f} {overlap:14.2%}',flush=True)


if __name__=='__main__':main()
