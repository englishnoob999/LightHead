"""GPU-only check of the serving sampler, including mixed request parameters.
Run with python -m lighthead.sampling.dynamic_gpu_smoke in the vLLM environment.
This is not a full-model or throughput test.
"""
import torch
from .sampler import BatchSampler
from lighthead.integration.graph_runtime.conditional import capture_if
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature,gumbel_sample
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

@torch.inference_mode()
def main():
    device=torch.device('cuda:0');m,n,cap=4,2048,128
    s=BatchSampler(m,n,cap,device,20,.95,.6,dynamic=True)
    # Distinct FP16 values; shuffled token IDs make the reference tie/RNG
    # indexing independent of the compact slot number.
    gen=torch.Generator(device=device).manual_seed(42)
    dense=torch.stack([torch.randperm(n,device=device,generator=gen).half()/128 for _ in range(m)])
    values,keys=dense.topk(cap,dim=1);keys=keys.int().contiguous()
    head_good=torch.ones((),device=device,dtype=torch.bool)
    def run(if_body):
        s.execute(keys,values,head_good,dense,lambda:dense,if_body)
    side=torch.cuda.Stream(device=device);side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):run(lambda pred,body:body())
    torch.cuda.current_stream(device).wait_stream(side);torch.cuda.synchronize(device)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):run(lambda pred,body:capture_if(graph,pred,body))
    accepted=0;fallbacks=0;cases=0
    for ks,ps,ts in [([1,5,40,128],[1.,.8,.9,1.],[0.,.4,.8,1.5]),([20,64,4,100],[.95,1.,1.,.6],[.6,2.,.1,1.]),([128,32,2,5],[1.,1.,1.,1.],[.25,1.2,.6,0.])]:
        s.K.copy_(torch.tensor(ks,device=device));s.P.copy_(torch.tensor(ps,device=device));s.temperature.copy_(torch.tensor(ts,device=device));s.seeds.copy_(torch.arange(m,device=device)+123);s.pos.add_(1)
        logits=dense.float();apply_temperature(logits,s.mapping,s.temperature)
        filtered=apply_top_k_top_p_pytorch(logits,s.K,s.P,allow_cpu_sync=False)
        reference=gumbel_sample(filtered,s.mapping,s.temperature,s.seeds,s.pos,apply_temperature=False,is_drafting=False,use_fp64=False).reshape(-1)
        # Same graph, no recapture: normal, failed candidate inclusion,
        # and forced sampler-certificate failure. The fallback must return
        # the full reference token, not a previous replay's stale token.
        for case in range(3):
            head_good.fill_(case!=1);s.force.fill_(case==2)
            s.token.fill_(-1)
            graph.replay();cases+=1
            if not torch.equal(s.token,reference):raise RuntimeError(f'dynamic serving/native mismatch case={case}')
            route=int(s.route.item())
            if case and route==0:raise RuntimeError('forced fallback was not taken')
            if case==1 and route!=3:raise RuntimeError('uncertified head must use full projection')
            if case==2 and route!=1:raise RuntimeError('certified distinct candidates must reuse native filtering')
            if route==0:accepted+=1
            else:fallbacks+=1
    if not accepted or not fallbacks:raise RuntimeError('missing compact or fallback coverage')
    print(f'Dynamic serving sampler: PASS ({accepted} compact, {fallbacks} fallback, {cases} graph replays; no recapture)')

if __name__=='__main__':main()
