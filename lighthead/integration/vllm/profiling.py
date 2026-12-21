"""Opt-in TP1 diagnostics. Timing events live at the root of the CUDA graph.

No events, host waits or profiler buffers are created for normal serving.
Conditional child graphs are timed by their enclosing root-event spans; this
retains the actual graph route and never reads a predicate on the hot path
unless diagnostic profiling is enabled.
"""
from collections import defaultdict
from functools import wraps
import math
from .candidate_oracle import ORACLE_METRICS

ROUTES={0:'fast',1:'compact_sampler_rescue',2:'stock_split_tie',
        3:'stock_head_reject',4:'stock_sampler_reject',5:'query_dense_rescue'}

# Names mark ordered root-stream boundaries, not independent kernel timings.
INTERVALS=(
    ('coarse_gpu','graph_start','coarse_end'),
    ('seed_preparation_gpu','coarse_end','seed_prepare_end'),
    ('seed_gather_gpu','seed_prepare_end','seed_gather_end'),
    ('seed_gemm_gpu','seed_gather_end','seed_gemm_end'),
    ('seed_interval_gpu','seed_gemm_end','threshold_end'),
    ('seed_total_gpu','seed_prepare_end','threshold_end'),
    ('initial_screen_gpu','threshold_end','initial_end'),
    ('refinement_gpu','initial_end','refinement_end'),
    ('screen_refine_gpu','threshold_end','refinement_end'),
    ('validate_gpu','refinement_end','validate_end'),
    ('union_plan_gpu','validate_end','union_end'),
    ('rescore_gpu','union_end','rescore_end'),
    ('dense_head_gpu','rescore_end','dense_head_end'),
    ('compact_sampler_gpu','dense_head_end','compact_end'),
    ('candidate_rescue_gpu','compact_end','candidate_rescue_end'),
    ('dense_sampler_gpu','candidate_rescue_end','dense_sampler_end'),
    ('dense_recompute_gpu','dense_sampler_end','dense_recompute_end'),
    ('account_gpu','dense_recompute_end','graph_end'),
    ('graph_gpu','graph_start','graph_end'),
)
# screen_refine_gpu overlaps initial_screen_gpu + refinement_gpu on split paths.
# seed_total_gpu also overlaps its constituent spans. Never sum all columns.
GPU_METRICS=tuple(name for name,_,_ in INTERVALS)+(
    'staging_gpu','pre_graph_gpu','post_graph_gpu','runner_gpu',
    'stock_runner_gpu','stock_head_gpu','stock_sampler_gpu')
COUNT_METRICS=('used_capacity_count','packed_union_count','max_query_candidates_count',
    'candidate_initial_mean_count','candidate_initial_max_count',
    'candidate_terminal_mean_count','candidate_terminal_max_count',
    'candidate_retained_mean_count','candidate_retained_max_count',
    'stock_head_calls_count','stock_sampler_calls_count','scheduled_m_count','query_dense_rows_count')+ORACLE_METRICS


def distribution(values):
    a=sorted(values);n=len(a)
    return dict(count=n,mean=sum(a)/n,p50=a[(n-1)//2],
                p95=a[max(0,math.ceil(.95*n)-1)],minimum=a[0],maximum=a[-1])


class ProfileSamples:
    def __init__(self):
        self.groups={}

    def reset(self):
        self.groups.clear()

    def add(self,m,q,route,values):
        if m<0 or (q and not 1<=m<=q):raise ValueError('invalid profiling geometry')
        group=self.groups.setdefault((m,q,route),dict(samples=0,metrics=defaultdict(list)))
        group['samples']+=1
        for name,value in values.items():
            value=float(value)
            if not math.isfinite(value) or value<0:
                raise RuntimeError(f'invalid TP1 profile measurement {name}={value}')
            group['metrics'][name].append(value)

    def summary(self):
        return [dict(m=m,capture_m=q,route=route,samples=g['samples'],
                     actual_rows=m*g['samples'],metrics={k:distribution(v) for k,v in g['metrics'].items()})
                for (m,q,route),g in sorted(self.groups.items())]


class GraphProfile:
    def __init__(self):
        import torch
        self.events={name:torch.cuda.Event(enable_timing=True,external=True)
                     for name in dict.fromkeys(mark for _,a,b in INTERVALS for mark in (a,b))}
        self.marks=set()
        self.stage_start=torch.cuda.Event(enable_timing=True)
        self.stage_end=torch.cuda.Event(enable_timing=True)
        self.runner_end=torch.cuda.Event(enable_timing=True)

    def mark(self,name):
        if name=='graph_start':self.marks.clear()
        self.events[name].record()
        self.marks.add(name)

    def begin(self):
        self.stage_start.record()

    def staged(self):
        self.stage_end.record()

    def finish(self,path,m):
        self.runner_end.record()
        self.runner_end.synchronize()
        e=self.events
        required={'graph_start','coarse_end','seed_prepare_end','seed_gather_end','seed_gemm_end',
                  'threshold_end','refinement_end','validate_end','union_end','rescore_end',
                  'dense_head_end','compact_end','candidate_rescue_end','dense_sampler_end',
                  'dense_recompute_end','graph_end'}
        if not required<=self.marks:raise RuntimeError('incomplete captured TP1 timing marks')
        values={name:e[a].elapsed_time(e[b])*1000 for name,a,b in INTERVALS
                if a in self.marks and b in self.marks}
        values.update(staging_gpu=self.stage_start.elapsed_time(self.stage_end)*1000,
                      pre_graph_gpu=self.stage_start.elapsed_time(e['graph_start'])*1000,
                      post_graph_gpu=e['graph_end'].elapsed_time(self.runner_end)*1000,
                      runner_gpu=self.stage_start.elapsed_time(self.runner_end)*1000)
        route=int(path.sampler.route.item())
        if route not in ROUTES:raise RuntimeError(f'unrecognized TP1 sampler route {route}')
        values['used_capacity_count']=int(path.used_capacity[0].item())
        count_metric='max_query_candidates_count' if getattr(path,'direct_fused',False) else 'packed_union_count'
        values[count_metric]=int(path.packed_count.item())
        if route==5:values['query_dense_rows_count']=int(path.sampler.rescue_count.item())
        # Read existing GPU-computed counts only after synchronization. The
        # per-row summaries exclude dummy rows; active-row paths also exclude
        # dummy candidates from the packed union.
        for name,key in (('initial','initial'),('terminal','terminal'),('retained','counts')):
            rows=path.state[key][:m].tolist()
            values['candidate_'+name+'_mean_count']=sum(rows)/m
            values['candidate_'+name+'_max_count']=max(rows)
        return ROUTES[route],values


class StockProfile:
    """Time actual unmodified runner invocations, not a synthetic dense GEMM."""
    def __init__(self):
        import torch
        self.event=lambda:torch.cuda.Event(enable_timing=True)
        self.spans=defaultdict(list)
        self.start=self.event();self.end=self.event()

    def call(self,name,fn,*args,**kwargs):
        a,b=self.event(),self.event()
        a.record();value=fn(*args,**kwargs);b.record()
        self.spans[name].append((a,b))
        return value

    def finish(self):
        self.end.record();self.end.synchronize()
        total=self.start.elapsed_time(self.end)*1000
        result=dict(runner_gpu=total,stock_runner_gpu=total)
        for name in ('stock_head','stock_sampler'):
            spans=self.spans[name]
            result[name+'_calls_count']=len(spans)
            if spans:result[name+'_gpu']=sum(a.elapsed_time(b)*1000 for a,b in spans)
        return result


def install_stock_hooks(state,runner):
    """Only instrument the concrete model-state and sampler during stock calls.

    Installing after native qualification avoids altering its projection
    fingerprint or recording events in startup/graph capture. The active
    context is set only around a profiled call to the old runner.
    """
    for obj,method,label in ((runner.model_state,'compute_sample_logits','stock_head'),
                             (runner.sampler,'sample','stock_sampler')):
        cls=type(obj);original=getattr(cls,method)
        original=getattr(original,'_lighthead_profile_original',original)
        @wraps(original)
        def instrument(self,*args,_original=original,_obj=obj,_label=label,**kwargs):
            active=state.get('active_stock_profile')
            if active is not None and self is _obj:
                return active.call(_label,_original,self,*args,**kwargs)
            return _original(self,*args,**kwargs)
        instrument._lighthead_profile_original=original
        setattr(cls,method,instrument)


def profile_stock(state,m,scheduled_m,route,fn):
    if state.get('active_stock_profile') is not None:raise RuntimeError('nested TP1 stock runner profile')
    span=StockProfile()
    span.start.record();state['active_stock_profile']=span
    try:result=fn()
    finally:state['active_stock_profile']=None
    values=span.finish();values['scheduled_m_count']=scheduled_m
    state['profile_samples'].add(m,0,route,values)
    return result
