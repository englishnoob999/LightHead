"""Untimed sampled A/B profiling on the same speculative hidden states.

Only enabled via LIGHTHEAD_SPEC_TIMING=1. Root graph events bracket child
conditional spans; native reference work is deliberately extra. Do not use
throughput measured with this diagnostic as a performance result.
"""
import os
from collections import defaultdict


class SpecGraphTiming:
    def __init__(self,head_detail=False):
        import torch
        self.head_events=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(6)] if head_detail else None
        self.events={n:torch.cuda.Event(enable_timing=True,external=True)
                     for n in ('start','screen','direct','native','sampler','dense')}

    def mark(self,name):
        self.events[name].record()

    def spans(self):
        e=self.events
        values={name:e[a].elapsed_time(e[b])*1000 for name,a,b in (
            ('screen_us','start','screen'),
            ('direct_us','screen','direct'),
            ('native_union_us','direct','native'),
            ('sampler_rescue_us','native','sampler'),
            ('dense_rescue_us','sampler','dense'),
            ('graph_us','start','dense'))}
        if self.head_events is not None:
            for i,name in enumerate(('coarse_us','seed_us','initial_bounds_us','refine_us','validate_us')):
                values[name]=self.head_events[i].elapsed_time(self.head_events[i+1])*1000
        return values


class SpecTimingProbe:
    def __init__(self,profiler,role,m,path):
        import torch
        self.profiler=profiler;self.role=role;self.m=m;self.path=path
        self.events={n:torch.cuda.Event(enable_timing=True)
            for n in ('start','project','lh_end','stock_head','stock_end')}
        self.events['start'].record()

    def projected(self):
        self.events['project'].record()

    def _finish(self,matched,target):
        e=self.events
        values=dict(lh_us=e['start'].elapsed_time(e['lh_end'])*1000,
                    lh_project_us=e['start'].elapsed_time(e['project'])*1000,
                    lh_post_us=e['project'].elapsed_time(e['lh_end'])*1000,
                    stock_us=e['lh_end'].elapsed_time(e['stock_end'])*1000)
        if target:
            values.update(stock_head_us=e['lh_end'].elapsed_time(e['stock_head'])*1000,
                          stock_reject_us=e['stock_head'].elapsed_time(e['stock_end'])*1000)
            timer=getattr(self.path,'spec_timing',None)
            if timer is not None:values.update(timer.spans())
            # Candidate inflation matters for the initial norm quantization
            # experiment. These diagnostic reductions occur only after the
            # paired timing events have completed; never on normal replay.
            state=getattr(self.path,'state',None)
            if state is not None:
                for key in ('initial','terminal'):
                    if key in state:
                        values[key+'_candidates_per_row']=float(state[key][:self.m].float().mean().item())
                if 'tc_survivors' in state:
                    values['tc_survivors_per_row']=float(state['tc_survivors'][:self.m].float().mean().item())
                    values['tc_union_total']=float(state['tc_union'].sum().item())
                    values['tc_overflow_groups']=float((state['tc_union']>32768).sum().item())
        self.profiler.add(self.role,self.m,self.path.m,values,matched)

    def target(self,runner,batch,hidden,result):
        import torch
        self.events['lh_end'].record()
        stock_logits=runner.model_state.compute_sample_logits(hidden)
        self.events['stock_head'].record()
        reference=runner.rejection_sampler(stock_logits,batch,runner.speculator.draft_logits)
        self.events['stock_end'].record()
        self.events['stock_end'].synchronize()
        out=result[0]
        same_counts=all(torch.equal(getattr(out,k),getattr(reference,k))
                        for k in ('num_sampled','num_rejected'))
        width=min(out.sampled_token_ids.shape[1],reference.sampled_token_ids.shape[1])
        active=torch.arange(width,device=hidden.device)[None,:]<reference.num_sampled[:,None]
        same=bool(same_counts and (reference.num_sampled<=width).all().item()
                  and torch.equal(out.sampled_token_ids[:,:width][active],
                                  reference.sampled_token_ids[:,:width][active]))
        self._finish(same,True)
        if same:return result
        return reference,reference.num_sampled,reference.num_rejected

    def draft(self,output,stock):
        import torch
        self.events['lh_end'].record()
        native=stock()
        self.events['stock_end'].record()
        self.events['stock_end'].synchronize()
        same=torch.equal(output,native)
        self._finish(same,False)
        return output if same else native


class SpecTiming:
    def __init__(self,every=32):
        self.every=max(1,int(every))
        self.seen=defaultdict(int)
        self.groups={}

    def maybe(self,role,m,path):
        if path is None or m<16:return None
        key=(role,path.m)
        self.seen[key]+=1
        count=self.seen[key]
        if count==1 or count%self.every==0:
            return SpecTimingProbe(self,role,m,path)
        return None

    def add(self,role,m,q,values,matched):
        key=(role,q)
        g=self.groups.setdefault(key,dict(n=0,rows=0,bad=0,totals=defaultdict(float)))
        g['n']+=1;g['rows']+=m;g['bad']+=int(not matched)
        for name,value in values.items():g['totals'][name]+=value
        # Report cumulative paired means; first sample and every eight.
        n=g['n']
        if n==1 or n%8==0 or not matched:
            means=' '.join(f'{key}={value/n:.1f}' for key,value in g['totals'].items())
            print(f'[LightHead] spec timing {role} Q={q} samples={n} mean_M={g["rows"]/n:.1f} mismatches={g["bad"]} {means}',flush=True)


def enabled():
    return os.getenv('LIGHTHEAD_SPEC_TIMING')=='1'
