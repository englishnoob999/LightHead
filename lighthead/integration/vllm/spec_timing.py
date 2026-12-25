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
        self.candidate_overlap=os.getenv('LIGHTHEAD_SPEC_CANDIDATE_OVERLAP')=='1'
        self.uncertain_candidates=os.getenv('LIGHTHEAD_SPEC_UNCERTAIN_CANDIDATES')=='1'
        self.head_events=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(6)] if head_detail else None
        self.seed_events=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(5)] if head_detail else None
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
            if self.seed_events is not None:
                se=self.seed_events
                pairs=(('seed_norm_us',self.head_events[1],se[0]),
                       ('seed_select_us',se[0],se[1]),
                       ('seed_setup_us',se[1],se[2]),
                       ('seed_project_us',se[2],se[3]),
                       ('seed_bounds_us',se[3],se[4]),
                       ('seed_finalize_us',se[4],self.head_events[2]))
                for name,a,b in pairs:values[name]=a.elapsed_time(b)*1000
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

    def _finish(self,matched,target,extra=None):
        import torch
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
            values['tiled_seed_active']=float(getattr(self.path,'spec_tiled_seed',False))
            values['tile_max_seed_active']=float(getattr(self.path,'spec_tile_max_seed',False))
            values['tile_max_per_tile']=float(getattr(self.path,'spec_tile_max_per_tile',0))
            values['pruned_union_active']=float(getattr(self.path,'spec_prune_native_union',False))
            union=getattr(self.path,'spec_initial_union_count',None)
            if union is not None:values['native_initial_union_ids']=float(union.item())
            count=getattr(self.path,'spec_dense_count',None)
            if count is not None:
                from lighthead.native.lt_backend.dense_rescue_policy import selected_bucket
                failed=int(count.item())
                route=int(self.path.route.item())
                qs=getattr(self.path,'spec_rescue_qs',())
                bucket=selected_bucket(failed,route==0,self.path.m,qs)
                values.update(dense_failed_rows=failed,dense_computed_rows=bucket,
                              dense_full_pct=100*int(failed>0 and route==0),
                              dense_partial_pct=100*int(route==2))
                # A mean per-bucket indicator yields actual use frequency,
                # while keeping the normal route counters untouched.
                for q in qs:
                    values[f'dense_q{q}_pct']=100*int(route==2 and bucket==q)
            # Candidate inflation matters for the initial norm quantization
            # experiment. These diagnostic reductions occur only after the
            # paired timing events have completed; never on normal replay.
            state=getattr(self.path,'state',None)
            if state is not None:
                for key in ('initial','terminal'):
                    if key in state:
                        values[key+'_candidates_per_row']=float(state[key][:self.m].float().mean().item())
                pruned=state.get('pruned_union_count')
                if pruned is not None:
                    pruned=pruned[:self.m];active=pruned>=0
                    original=state['terminal'][:self.m]+self.path.seed_count
                    values['native_pruned_rows']=float(active.sum().item())
                    values['native_removed_candidates']=float((original[active]-pruned[active]).sum().item())
                cutoff=state.get('threshold')
                if cutoff is not None:
                    cutoff=cutoff[:self.m].float()
                    finite=torch.isfinite(cutoff)
                    values['seed_bound_valid_rows']=float(finite.sum().item())
                    values['seed_bound_sum']=float(cutoff[finite].sum().item())
                for key in ('fused_restore','spec_sparse_union'):
                    flag=state.get(key,False)
                    values[key+'_active']=float(flag.item() if hasattr(flag,'item') else flag)
        if target and self.profiler.uncertain_candidates:
            from .spec_uncertain_candidates import collect
            values.update(collect(self.path,self.m))
        if extra:values.update(extra())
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
        def seed_quality():
            if not self.profiler.seed_quality or self.path.m<64:return {}
            from .spec_seed_quality import compare
            try:
                return compare(self.path,hidden,runner)
            except (RuntimeError,ValueError) as exc:
                torch.cuda.synchronize(hidden.device)
                print(f'[LightHead] spec seed quality Q={self.path.m} unavailable: {exc}',flush=True)
                return {}
        self._finish(same,True,seed_quality if same else None)
        if self.profiler.candidate_overlap and same:
            from .candidate_overlap import collect
            state=getattr(self.path,'state',None)
            if state is not None:
                self.profiler.add_overlap(self.path.m,collect(state,batch,self.m,self.path.n))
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
        self.candidate_overlap=os.getenv('LIGHTHEAD_SPEC_CANDIDATE_OVERLAP')=='1'
        self.uncertain_candidates=os.getenv('LIGHTHEAD_SPEC_UNCERTAIN_CANDIDATES')=='1'
        self.overlap_groups={}
        self.seed_quality=os.getenv('LIGHTHEAD_SPEC_SEED_QUALITY')=='1'

    def maybe(self,role,m,path):
        if path is None or m<16:return None
        key=(role,path.m)
        self.seen[key]+=1
        count=self.seen[key]
        if count==1 or count%self.every==0:
            return SpecTimingProbe(self,role,m,path)
        return None

    def add_overlap(self,q,values):
        from .candidate_overlap import FIELDS,format_line
        for kind,row in values.items():
            key=(q,kind)
            g=self.overlap_groups.setdefault(key,dict(samples=0,total=dict.fromkeys(FIELDS,0)))
            g['samples']+=1
            for name,value in row.items():g['total'][name]+=value
            # Report every sampled replay, so final aggregation is exact even
            # if a server is stopped before an eight-sample boundary.
            print(format_line(q,kind,g['samples'],g['total']),flush=True)

    def add(self,role,m,q,values,matched):
        key=(role,q)
        g=self.groups.setdefault(key,dict(n=0,rows=0,bad=0,totals=defaultdict(float)))
        g['n']+=1;g['rows']+=m;g['bad']+=int(not matched)
        for name,value in values.items():g['totals'][name]+=value
        # Report cumulative paired means; first sample and every eight.
        n=g['n']
        if self.candidate_overlap or self.seed_quality or self.uncertain_candidates or n==1 or n%8==0 or not matched:
            means=' '.join(f'{key}={value/n:.4f}' if key.startswith(('seed_r','seed_bound_','unc_')) else f'{key}={value/n:.1f}' for key,value in g['totals'].items())
            print(f'[LightHead] spec timing {role} Q={q} samples={n} mean_M={g["rows"]/n:.1f} mismatches={g["bad"]} {means}',flush=True)


def enabled():
    return os.getenv('LIGHTHEAD_SPEC_TIMING')=='1'
