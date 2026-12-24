"""Same-state directed seed-count A/B; diagnostic only (no token changes).

One temporary set of CUDA graphs per capture Q shares a dedicated scratch
arena, disjoint from serving. Warm/capture runs are excluded. The coarse
projection is computed once per observed hidden-state batch and supplied as
the same cached logits to all S variants. Reported GPU screen time excludes
that coarse projection, but includes input permutation, norms, seed bounds,
screen/refine/validate. The normal norm-overlap stream is disabled only in
diagnostic capture (cached coarse projection makes its overlap irrelevant).
"""
import os
from collections import defaultdict

SEEDS=(32,48,64)


def seed_counts(values):
    if isinstance(values,str):values=values.split(',')
    seeds=tuple(sorted({int(v) for v in values}))
    if not seeds or any(not 1<=v<=256 for v in seeds):
        raise ValueError('seed comparison requires counts within 1..256')
    return seeds


def enabled(env=None):
    env=os.environ if env is None else env
    return env.get('LIGHTHEAD_SEED_COMPARE')=='1'


def eligible_geometry(m,q,n,base_k,ks,seeds=SEEDS):
    return (2<=m<=q and q>=2 and n>=max(seeds)
            and 1<=base_k<=min(seeds)
            and len(ks)==q and all(1<=k<=min(seeds) for k in ks))


def candidate_metrics(seed,initial,terminal,retained):
    n=len(initial)
    if not n or len(terminal)!=n or len(retained)!=n:
        raise ValueError('candidate count geometry')
    return dict(initial_nonseed=sum(initial)/n,terminal_nonseed=sum(terminal)/n,
                initial_with_seed=sum(initial)/n+seed,
                terminal_with_seed=sum(terminal)/n+seed,
                retained=sum(retained)/n,
                initial_with_seed_max=max(initial)+seed,
                terminal_with_seed_max=max(terminal)+seed)


class _GraphBundle:
    def __init__(self,path,m,ks,dynamic,seeds=SEEDS):
        import torch
        from lighthead.native.lt_backend.workspace import SharedWorkspace
        from lighthead.integration.graph_runtime.conditional import capture_if
        self.q=path.m
        self.seeds=seeds
        self.head=path.head
        self.dynamic=dynamic
        self.padded=getattr(path,'active_m',None) is not None
        self.pruned=bool(getattr(path,'prune_bounds',False)) if not dynamic else False
        self.x=path.x.clone()
        self.k=torch.tensor(ks,device=self.x.device,dtype=torch.int32)
        self.actual=torch.full((),m,device=self.x.device,dtype=torch.int32) if self.padded else None
        self.coarse=self.coarse_logits()
        # The memory bound is a conservative preflight, not an allocation
        # guarantee. Avoid consuming the KV-cache budget for diagnostics.
        free,_=torch.cuda.mem_get_info(self.x.device)
        estimate=32*self.q*self.head.n + 256*1024**2
        if free<estimate:
            raise MemoryError(f'need at least {estimate//2**20} MiB free for seed A/B scratch')
        self.workspace=SharedWorkspace(self.head.w,self.q,1,0,dense_scratch=False)
        # Only candidate buffers and two Boolean masks are needed; not the
        # full-vocab logits/sampler/gather buffers in the serving workspace.
        self.workspace.dense={name:torch.empty((self.q,self.head.n),device=self.x.device,dtype=torch.bool)
                              for name in ('mask','seed_mask')}
        self.graphs={}
        had_workspace=hasattr(self.head,'shared_workspace')
        workspace=getattr(self.head,'shared_workspace',None)
        overlap=getattr(self.head,'norm_overlap',None)
        self.head.shared_workspace=self.workspace
        self.head.norm_overlap=None
        try:
            for seed in self.seeds:
                graph=torch.cuda.CUDAGraph()
                events=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(6)]
                def run(if_body):
                    opts=dict(approximate_logits=self.coarse,head_events=events,
                              actual_m=self.actual,seed_mode='directed')
                    # No native GEMM is executed; this synthetic capacity is
                    # merely the candidates() seed geometry argument.
                    capacity=self.q*seed
                    if dynamic:
                        return self.head.candidates_dynamic(
                            self.x,capacity,seed,runtime_k=self.k,max_k=max(seed,min(path.capmax,self.head.n)),
                            if_body=if_body,**opts)
                    return self.head.candidates(self.x,capacity,seed,prune_bounds=self.pruned,**opts)
                side=torch.cuda.Stream(device=self.x.device)
                side.wait_stream(torch.cuda.current_stream(self.x.device))
                with torch.cuda.stream(side):
                    # Compile every captured conditional body before capture;
                    # this warmup is intentionally excluded from measurements.
                    run(lambda pred,body:body())
                side.synchronize()
                with torch.cuda.graph(graph):
                    state=run(lambda pred,body:capture_if(graph,pred,body))
                self.graphs[seed]=(graph,events,state)
        finally:
            if had_workspace:self.head.shared_workspace=workspace
            else:del self.head.shared_workspace
            self.head.norm_overlap=overlap

    def compatible(self,path,dynamic):
        return (self.head is path.head and self.q==path.m and self.dynamic==dynamic
                and self.padded==(getattr(path,'active_m',None) is not None)
                and (dynamic or self.pruned==bool(getattr(path,'prune_bounds',False))))

    def coarse_logits(self):
        x=self.x
        if str(x.dtype)=='torch.bfloat16':
            from lighthead.bounds.bf16 import sanitize
            x,_=sanitize(x)
        return self.head.project_coarse(x.index_select(1,self.head.perm).contiguous())[:,:self.head.n].contiguous()

    def stage(self,path,m,ks):
        import torch
        self.x.copy_(path.x)
        self.k.copy_(torch.tensor(ks,device=self.x.device,dtype=torch.int32))
        if self.actual is not None:self.actual.fill_(m)
        self.coarse.copy_(self.coarse_logits())

    def measure(self,m,repeats,rotation):
        reports={}
        order=self.seeds[rotation:]+self.seeds[:rotation]
        # Rotate variant order to avoid a systematic cold-cache bias.
        # Each variant uses identical staged x, K, actual M and coarse logits.
        for seed in order:
            graph,e,state=self.graphs[seed]
            graph.replay()
            e[5].synchronize() # untimed warm replay for same state
            totals=defaultdict(float)
            for _ in range(repeats):
                graph.replay()
                e[5].synchronize()
                for name,a,b in (('screen_us',0,5),('seed_and_norm_us',1,2),
                                  ('screen_refine_us',2,4),('validate_us',4,5)):
                    totals[name]+=e[a].elapsed_time(e[b])*1000
            bad=bool((state['bad']!=0).any().item())
            vals={name:value/repeats for name,value in totals.items()}
            vals['bad']=int(bad)
            if not bad:
                vals.update(candidate_metrics(seed,state['initial'][:m].tolist(),
                            state['terminal'][:m].tolist(),state['counts'][:m].tolist()))
            reports[seed]=vals
        return reports


class SeedComparison:
    def __init__(self,every=128,repeats=3,limit=4,min_m=16,seeds=SEEDS):
        # limit is per real M / capture Q pair, not global.
        self.every=max(1,int(every));self.repeats=max(1,int(repeats))
        self.limit=max(1,int(limit));self.min_m=max(2,int(min_m))
        self.seeds=seed_counts(seeds)
        self.bundle=None
        self.seen=defaultdict(int)
        self.groups={}
        self.skipped=defaultdict(int)
        self.disabled_shapes=set()

    @classmethod
    def from_env(cls,env=None):
        env=os.environ if env is None else env
        return cls(env.get('LIGHTHEAD_SEED_COMPARE_EVERY','128'),
                   env.get('LIGHTHEAD_SEED_COMPARE_REPEATS','3'),
                   env.get('LIGHTHEAD_SEED_COMPARE_LIMIT','4'),
                   env.get('LIGHTHEAD_SEED_COMPARE_MIN_M','16'),
                   env.get('LIGHTHEAD_SEED_COMPARE_COUNTS',SEEDS))

    def reset(self):
        # Keep graph bundle warm; reset measurement accounting.
        self.seen.clear();self.groups.clear();self.skipped.clear()

    def should_sample(self,m,q):
        key=(m,q)
        self.seen[key]+=1
        n=self.seen[key]
        return (key not in self.disabled_shapes and
                self.groups.get(key,{}).get('samples',0)<self.limit and
                (n==1 or n%self.every==0))

    def observe(self,path,m):
        import torch
        q=path.m
        if m<self.min_m or not self.should_sample(m,q):
            return
        dynamic=bool(getattr(path,'dynamic',False))
        ks=(path.sampler.K.tolist() if dynamic else [path.head.sample_k]*q)
        if not eligible_geometry(m,q,path.head.n,path.head.sample_k,ks,self.seeds):
            self.skipped['shape_or_K']+=1
            return
        try:
            if self.bundle is None or not self.bundle.compatible(path,dynamic):
                self.bundle=None
                self.bundle=_GraphBundle(path,m,ks,dynamic,self.seeds)
            else:self.bundle.stage(path,m,ks)
            values=self.bundle.measure(m,self.repeats,
                                       self.groups.get((m,q),{}).get('samples',0)%len(self.seeds))
        except Exception as exc:
            self.bundle=None
            # A diagnostic capture/JIT/allocation failure is recoverable if
            # the CUDA device still synchronizes. Propagate fatal CUDA errors
            # rather than silently continuing inference on a poisoned context.
            torch.cuda.synchronize(path.x.device)
            self.disabled_shapes.add((m,q))
            reason='memory' if isinstance(exc,(MemoryError,torch.cuda.OutOfMemoryError)) else 'diagnostic_runtime'
            self.skipped[reason]+=1
            print(f'[LightHead] seed compare skipped M={m} Q={q}: {exc}',flush=True)
            return
        self.add(m,q,values,ks[:m])

    def add(self,m,q,values,ks):
        g=self.groups.setdefault((m,q),dict(samples=0,values={},k_min=min(ks),k_max=max(ks)))
        g['samples']+=1
        g['k_min']=min(g['k_min'],min(ks));g['k_max']=max(g['k_max'],max(ks))
        for seed,metrics in values.items():
            a=g['values'].setdefault(seed,dict(sums=defaultdict(float),counts=defaultdict(int)))
            for name,v in metrics.items():
                a['sums'][name]+=v;a['counts'][name]+=1
            view=' '.join(f'{k}={a["sums"][k]/a["counts"][k]:.2f}' for k in a['sums'])
            print(f'[LightHead] seed compare M={m} Q={q} S={seed} samples={g["samples"]} K={g["k_min"]}..{g["k_max"]} {view}',flush=True)

    def summary(self):
        return dict(coarse_cached=True,seed_counts=list(self.seeds),repeats=self.repeats,limit_per_m_q=self.limit,min_m=self.min_m,skipped=dict(self.skipped),
            shapes=[dict(m=m,capture_m=q,samples=g['samples'],k_min=g['k_min'],k_max=g['k_max'],
                seeds={str(seed):{name:a['sums'][name]/a['counts'][name] for name in a['sums']}
                       for seed,a in sorted(g['values'].items())})
                    for (m,q),g in sorted(self.groups.items())])
