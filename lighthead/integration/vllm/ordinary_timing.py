"""Opt-in ordinary TP1 direct-path timing; root graph events only.

Root events delimit conditional child graphs, not kernel-exclusive durations.
Disabled mode allocates no events and performs no host waits. Enabled mode
records events each replay but synchronizes only the sampled diagnostic steps.
Do not use throughput from this opt-in run as the production benchmark.
"""
import os
from collections import defaultdict
import math

MARKS=('start','screen','direct','union','small_start','small_native','native',
       'head_fallback','sampler','end')
SPAN_PAIRS=(
    ('screen_us','start','screen'),
    ('direct_certificate_us','screen','direct'),
    ('unresolved_union_us','union_start','union'),
    ('small_native_rescue_us','small_start','small_native'),
    ('native_rescue_us','native_start','native'),
    ('head_fallback_us','native','head_fallback'),
    ('sampler_us','head_fallback','sampler'),
    ('account_us','sampler','end'),
    ('graph_us','start','end'),
)


def screening_spans(events,fused=False):
    """Elapsed root-graph spans; fused initial/refine is inseparable."""
    pairs=[('coarse_us',0,1),('seed_us',1,2)]
    if fused:pairs.append(('initial_refine_us',2,4))
    else:pairs.extend((('initial_bounds_us',2,3),('refine_us',3,4)))
    pairs.append(('validate_us',4,5))
    return {name:events[a].elapsed_time(events[b])*1000 for name,a,b in pairs}


def enabled(env=None):
    env=os.environ if env is None else env
    return env.get('LIGHTHEAD_ORDINARY_TIMING')=='1'


class OrdinaryGraphTiming:
    """Each captured path owns events; never share between graphs/streams."""
    def __init__(self,head_detail=False,fused_screen=False):
        import torch
        self.head_events=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(6)] if head_detail else None
        self.fused_screen=bool(fused_screen)
        self.events={name:torch.cuda.Event(enable_timing=True,external=True)
                     for name in MARKS+('union_start','native_start')}
        self.marks=[]
        self.flags={}

    def mark(self,name):
        if name=='start':
            self.marks.clear()
            self.flags.clear()
        self.events[name].record()
        self.marks.append(name)

    def bind(self,**tensors):
        """Keep graph-owned predicates and row masks for sampled diagnostics."""
        self.flags.update(tensors)

    def measure(self,m):
        # Only called immediately after the captured replay. Later replays
        # overwrite the same event timestamps, so don't defer these reads.
        required={'start','screen','direct','union','native','head_fallback','sampler','end'}
        if not required<=set(self.marks):
            raise RuntimeError('incomplete ordinary timing marks: '+str(self.marks))
        self.events['end'].synchronize()
        marks=set(self.marks)
        e=self.events
        pairs=list(SPAN_PAIRS)
        # Existing callers may omit explicit begin marks when adjacent phases
        # are contiguous; explicit starts are preferred for small-rescue paths.
        if 'union_start' not in marks:
            j=self.marks.index('union')
            pairs.append(('unresolved_union_us',self.marks[j-1],'union'))
        if 'native_start' not in marks:
            j=self.marks.index('native')
            pairs.append(('native_rescue_us',self.marks[j-1],'native'))
        values={key:e[a].elapsed_time(e[b])*1000 for key,a,b in pairs
                if a in marks and b in marks}
        if self.head_events is not None:
            values.update(screening_spans(self.head_events,self.fused_screen))
        if any(not math.isfinite(x) or x<0 for x in values.values()):
            raise RuntimeError('invalid ordinary GPU timing')
        flags={}
        for key,value in self.flags.items():
            if value.ndim==0 or value.numel()==1:
                flags[key]=int(value.item())
            else:
                # A captured row mask may include padding. Only count actual M.
                flags[key]=int(value[:m].sum().item())
        return values,flags


class OrdinaryTiming:
    def __init__(self,every=32):
        self.every=max(1,int(every))
        self.seen=defaultdict(int)
        self.groups={}

    def reset(self):
        self.seen.clear()
        self.groups.clear()

    def should_sample(self,m,q):
        key=(m,q)
        self.seen[key]+=1
        n=self.seen[key]
        return n==1 or n%self.every==0

    def observe(self,path,m):
        timer=getattr(path,'ordinary_timing',None)
        if timer is None or not self.should_sample(m,path.m):
            return
        values,flags=timer.measure(m)
        # Counts are read only after a sampled replay has completed. Exclude
        # padding rows and preserve the same semantics as speculative timing.
        state=getattr(path,'state',None)
        if state is not None:
            for key in ('initial','terminal'):
                if key in state:
                    values[key+'_candidates_per_row']=float(state[key][:m].float().mean().item())
            if 'tc_survivors' in state:
                values['tc_survivors_per_row']=float(state['tc_survivors'][:m].float().mean().item())
                values['tc_union_total']=float(state['tc_union'].sum().item())
                values['tc_overflow_groups']=float((state['tc_union']>32768).sum().item())
        route=int(path.sampler.route.item())
        self.add(m,path.m,route,values,flags)

    def add(self,m,q,route,values,flags):
        key=(m,q,route)
        g=self.groups.setdefault(key,dict(samples=0,total=defaultdict(float),
            count=defaultdict(int),flags=defaultdict(int),active_total=defaultdict(float),active_count=defaultdict(int)))
        g['samples']+=1
        for name,value in values.items():
            g['total'][name]+=value
            g['count'][name]+=1
        for name,value in flags.items():
            g['flags'][name]+=value
        # Report conditional-body means separately from the all-step spans.
        # Skip absent predicates so the diagnostics do not imply execution.
        for metric,flag in (('unresolved_union_us','union'),
                            ('small_native_rescue_us','small_native'),
                            ('native_rescue_us','full_native')):
            selected=flags.get(flag)
            if metric=='native_rescue_us' and selected is None:
                selected=flags.get('native')
            if selected and metric in values:
                g['active_total'][metric]+=values[metric]
                g['active_count'][metric]+=1
        n=g['samples']
        if n==1 or n%8==0:
            means=' '.join(f'{name}={g["total"][name]/g["count"][name]:.1f}' for name in g['total'])
            branches=' '.join(f'{name}={value}' for name,value in g['flags'].items())
            active=' '.join(f'{name}_active={g["active_total"][name]/count:.1f}' for name,count in g['active_count'].items())
            print(f'[LightHead] ordinary timing M={m} Q={q} route={route} samples={n} {means} {branches} {active}',flush=True)

    def summary(self):
        return [dict(m=m,capture_m=q,route=route,samples=g['samples'],
                     mean_us={name:g['total'][name]/g['count'][name] for name in g['total'] if name.endswith('_us')},
                     candidate_means={name:g['total'][name]/g['count'][name] for name in g['total'] if name.endswith('_candidates_per_row')},
                     branch_totals=dict(g['flags']),
                     conditional_samples=dict(g['active_count']),
                     conditional_mean_us={name:g['active_total'][name]/count
                                          for name,count in g['active_count'].items()})
                for (m,q,route),g in sorted(self.groups.items())]
