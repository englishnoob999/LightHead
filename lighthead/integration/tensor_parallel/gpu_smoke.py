"""GPU codec/compact sampler smoke without model or NCCL; not TP2 live qualification."""
import argparse,os

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch-sizes',nargs='+',type=int,default=[1,2,4,8,16]);p.add_argument('--capacity',type=int,default=256);p.add_argument('--vocab',type=int,default=151936);p.add_argument('--sample-k',type=int,default=20);p.add_argument('--top-p',type=float,default=.95);p.add_argument('--temperature',type=float,default=.6);p.add_argument('--fp64-gumbel',action='store_true');a=p.parse_args()
    import torch
    from .packet import encode,decode
    from .wire import encode_local,decode_into,encode_local_topk
    from .local_topk import reference_packet
    from .sampler import DeferredSampler
    from lighthead.sampling.sampler import BatchSampler
    from lighthead.core.compact.graph import qualify_temperature
    if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required')
    if not 1<=a.sample_k<=a.capacity<=2048 or a.vocab%2 or a.vocab//2<a.capacity or min(a.batch_sizes)<1:raise ValueError('invalid geometry')
    dev=torch.device('cuda:0');n=a.vocab;s=n//2;c=a.capacity;gen=torch.Generator(device=dev).manual_seed(13701)
    with torch.inference_mode():
        qualify_temperature(a.temperature,n,dev)
        # Test GPU packet roundtrip on every finite half value, padded only at the end.
        z=torch.arange(65536,device=dev,dtype=torch.int32).to(torch.int16).view(torch.float16);z=z[torch.isfinite(z)];pad=(-z.numel())%c
        vals=torch.nn.functional.pad(z,(0,pad)).reshape(-1,c).contiguous();ids=torch.arange(c,device=dev,dtype=torch.int32).expand_as(vals).contiguous();good=torch.ones((),device=dev,dtype=torch.int32)
        for rank in (0,1):
            packet=encode_local(ids,vals.float(),good,s,rank);ref=encode(ids+rank*s,vals,good.bool(),n)
            if not torch.equal(packet,ref):raise RuntimeError('wire encode bit mismatch')
        p0=encode_local(ids,vals.float(),good,s,0);p1=encode_local(ids,vals.float(),good,s,1);pair=torch.cat((p0,p1),1);out_keys=torch.empty((len(vals),2*c),device=dev,dtype=torch.int32);out_vals=torch.empty_like(out_keys,dtype=torch.float32)
        ok=decode_into(pair,out_keys,out_vals,n,c);rk,rv,rg=decode(pair,n,c)
        if not bool(ok.item()) or not bool(rg.item()) or not torch.equal(out_keys,rk) or not torch.equal(out_vals.half().view(torch.int16),rv.view(torch.int16)):raise RuntimeError('wire decode bit mismatch')
        print('codec finite binary16 bits passed',z.numel(),flush=True)
        # New fused local Top-k wire, including distinct values, signed zero,
        # cutoff ties, padding, failed routes and CUDA graph replay.
        for cap in sorted({a.sample_k,a.sample_k+1,c}):
            if cap>s:continue
            k=a.sample_k;m=5
            keys=torch.arange(cap,device=dev,dtype=torch.int32).expand(m,-1).clone()
            vals=torch.arange(cap,device=dev,dtype=torch.float32).neg().expand(m,-1).clone()
            vals[0,0]=-0.
            if cap>k:vals[1,k]=vals[1,k-1];keys[2,k:]=s;vals[2,k:]=-torch.inf
            vals[3,0]=float('nan');keys[4,0]=s;vals[4,0]=-torch.inf
            route=torch.ones((),device=dev,dtype=torch.int32)
            for rank in (0,1):
                packet=encode_local_topk(keys,vals,route,s,rank,k)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):packet=encode_local_topk(keys,vals,route,s,rank,k)
                for status in (1,0,1):
                    route.fill_(status);graph.replay();ref=reference_packet(keys,vals,route,s,rank,k)
                    if not torch.equal(packet[:,0],ref[:,0]) or not torch.equal(packet[:,1:].sort(1).values,ref[:,1:].sort(1).values):raise RuntimeError('local top-k wire mismatch')
        print('local top-k wire/graph smoke passed',flush=True)
        for m in a.batch_sizes:
            sm=DeferredSampler(m,n,c,dev,a.sample_k,a.top_p,a.temperature,a.fp64_gumbel);native=BatchSampler(m,n,2*c,dev,a.sample_k,a.top_p,a.temperature,a.fp64_gumbel);ids=torch.arange(c,device=dev,dtype=torch.int32).expand(m,-1).contiguous();seed=torch.arange(m,device=dev,dtype=torch.int64)+13701;pos=seed-13691
            # Distinct logits at the top-p boundary are likely; lower omitted logits
            # are truly irrelevant to top-k, not part of the reference approximation.
            v0=(torch.randn((m,c),device=dev,generator=gen)*2).half();v1=(torch.randn((m,c),device=dev,generator=gen)*2).half();p0=encode_local(ids,v0.float(),good,s,0);p1=encode_local(ids,v1.float(),good,s,1);pair=torch.cat((p0,p1),1);ref=torch.full((m,n),-100.,device=dev,dtype=torch.float16);ref[:,:c]=v0;ref[:,s:s+c]=v1
            native.seeds.copy_(seed);native.pos.copy_(pos);native.native(ref)
            def verify(force):
                sm.force.fill_(force);sm.run(pair,seed,pos);r=int(sm.route.item())
                if r>=2:return r # a real live run would use original full projection/sampler
                if not torch.equal(sm.token,native.token) or not torch.equal(sm.materialize(sm.keys).view(torch.int32),native.filtered.view(torch.int32)):raise RuntimeError(f'compact sampler mismatch M={m} force={force}')
                return r
            normal=verify(False);forced=verify(True);sm.force.zero_();bad=pair.clone();bad[:,0]=0;sm.run(bad,seed,pos)
            if int(sm.route.item())!=3:raise RuntimeError('head fallback not deferred')
            bad=pair.clone();bad[:,2]=bad[:,1];sm.run(bad,seed,pos)
            if int(sm.route.item())!=4:raise RuntimeError('duplicate candidate not rejected')
            if normal!=0:print(f'WARNING M={m} ordinary random input required fallback route={normal}; live audit must observe certified route',flush=True)
            # Exercise the new K-slot sampler with globally distinct logits.
            k=a.sample_k;compact=DeferredSampler(m,n,k,dev,k,a.top_p,a.temperature,a.fp64_gumbel)
            v0=(torch.arange(c,device=dev,dtype=torch.float32)*2-c).expand(m,-1).contiguous()
            v1=v0+1
            p0=encode_local_topk(ids,v0,good,s,0,k);p1=encode_local_topk(ids,v1,good,s,1,k);pair_k=torch.cat((p0,p1),1)
            ref.fill_(-100.);ref[:,:c]=v0;ref[:,s:s+c]=v1;native.native(ref)
            compact.run(pair_k,seed,pos);r=int(compact.route.item())
            if r>=2 or not torch.equal(compact.token,native.token) or not torch.equal(compact.materialize(compact.keys).view(torch.int32),native.filtered.view(torch.int32)):raise RuntimeError(f'local top-k global sampler mismatch M={m} route={r}')
            # Single-gather codec and shared certificate: exercise nontrivial
            # mapping, full int64 seed metadata and padded fixed wire rows.
            from .sync_wire import reference_attach
            from .sync_kernels import attach_metadata,decision
            rows=max(a.batch_sizes);mapping=torch.arange(m-1,-1,-1,device=dev,dtype=torch.int64)
            indices=mapping.clone();rev_seed=seed.flip(0).contiguous();rev_pos=pos.flip(0).contiguous()
            wa=torch.empty((rows,k+4),device=dev,dtype=torch.int64);wb=torch.empty_like(wa)
            attach_metadata(p0,rev_seed,mapping,rev_pos,indices,wa);attach_metadata(p1,rev_seed,mapping,rev_pos,indices,wb)
            if not torch.equal(wa,reference_attach(p0,seed,pos,rows)) or not torch.equal(wb,reference_attach(p1,seed,pos,rows)):raise RuntimeError('single-gather metadata codec mismatch')
            sync=DeferredSampler(m,n,k,dev,k,1.,a.temperature,a.fp64_gumbel,sync_rows=rows)
            native_sync=BatchSampler(m,n,2*k,dev,k,1.,a.temperature,a.fp64_gumbel)
            native_sync.seeds.copy_(seed);native_sync.pos.copy_(pos);native_sync.native(ref)
            sync.run(torch.cat((wa,wb),1))
            if not bool(sync.sync_ready.item()) or int(sync.route.item())!=0 or not torch.equal(sync.token,native_sync.token) or not torch.equal(sync.materialize(sync.keys).view(torch.int32),native_sync.filtered.view(torch.int32)):raise RuntimeError('single-gather sampler mismatch')
            buf=torch.empty(4,device=dev,dtype=torch.int32);uc=torch.tensor([c],device=dev,dtype=torch.int32)
            if decision(sync.sync_ready,sync.route,good,uc,buf).tolist()!=[1,0,1,c]:raise RuntimeError('single-gather readback mismatch')
            for col in (k+1,k+2,k+3):
                wrong=wb.clone();wrong[0,col]^=1;sync.run(torch.cat((wa,wrong),1))
                if bool(sync.sync_ready.item()) or int(sync.route.item())!=3:raise RuntimeError('single-gather metadata mismatch not rejected')
            bad=wb.clone();bad[0,0]=0;sync.run(torch.cat((wa,bad),1))
            if not bool(sync.sync_ready.item()) or int(sync.route.item())!=3:raise RuntimeError('single-gather failed-head flag not rejected')
            sync.run(torch.cat((wa,torch.zeros_like(wb)),1))
            if bool(sync.sync_ready.item()) or int(sync.route.item())!=3:raise RuntimeError('single-gather bypass not rejected')
            sync.force.fill_(True);sync.run(torch.cat((wa,wb),1))
            if int(sync.route.item())!=2:raise RuntimeError('single-gather uncertain certificate must defer full stock')
            sync.force.zero_()
            print(f'M={m} normal={normal} forced_candidate={forced} local_failure=3 duplicate=4 passed',flush=True)
if __name__=='__main__':main()
