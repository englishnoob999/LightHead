"""Untimed paired CUDA event profile of the actual GPU-only TP2 target."""
from collections import defaultdict


class SpecDeviceProbe:
    def __init__(self,path,rows,record):
        import torch
        self.path=path;self.rows=rows;self.record=record
        self.events={name:torch.cuda.Event(enable_timing=True) for name in (
            'start','local','gather','verify','recovery','assembly_start','assembly_end',
            'stock_head_start','stock_head_end','stock_reject_start','stock_reject_end')}
        self.status=None;self.forced=False

    def mark(self,name):self.events[name].record()

    def finish(self):
        def us(a,b):return a.elapsed_time(b)*1000
        e=self.events
        # Native shadow has already finished and checked its result on CPU.
        values={name:us(e[a],e[b]) for name,a,b in (
            ('local_us','start','local'),('gather_us','local','gather'),
            ('verify_us','gather','verify'),('recovery_us','verify','recovery'),
            ('assembly_us','assembly_start','assembly_end'),
            ('stock_head_us','stock_head_start','stock_head_end'),
            ('stock_reject_us','stock_reject_start','stock_reject_end'))}
        values['lh_us']=us(e['start'],e['recovery'])+values['assembly_us']
        values['stock_us']=values['stock_head_us']+values['stock_reject_us']
        heads=getattr(self.path,'paired_head_events',None)
        if heads is not None:
            if getattr(self.path.head,'split_mode','split')!='split':
                values.update(coarse_us=us(heads[0],heads[1]),seed_us=us(heads[1],heads[2]),
                    initial_refine_us=us(heads[2],heads[4]),validate_us=us(heads[4],heads[5]))
            else:
                values.update({name:us(a,b) for name,a,b in zip(
                    ('coarse_us','seed_us','initial_bounds_us','refine_us','validate_us'),
                    heads,heads[1:])})
        routes=getattr(self.path,'paired_route_events',None)
        if routes is not None:
            values.update({name:us(a,b) for name,a,b in zip(
                ('direct_us','union_us','local_dense_us'),routes,routes[1:])})
        state=getattr(self.path,'state',None)
        cutoff_events=getattr(self.path,'paired_cutoff_events',None)
        if cutoff_events is not None:values['cutoff_share_us']=us(*cutoff_events)
        local_cutoff=getattr(self.path,'paired_local_cutoff',None)
        if local_cutoff is not None and state is not None:
            local=local_cutoff[:self.rows];shared=state['threshold'][:self.rows]
            values['local_cutoff']=float(local.mean().item())
            values['shared_cutoff']=float(shared.mean().item())
            values['raised_cutoff_pct']=float((shared>local).float().mean().item())*100.
        if state is not None:
            for key in ('initial','terminal'):
                if key in state:values[key+'_candidates_per_row']=float(state[key][:self.rows].float().mean().item())
        rescue=getattr(self.path,'rescue_state',None)
        if rescue is not None:
            n,bucket,full=rescue.tolist()
            values.update(local_unresolved_rows=n,local_rescue_bucket=bucket,local_full_rows=full)
        self.record(self.path.rank,self.path.m,self.rows,self.status,self.forced,values)


class SpecDeviceProfile:
    def __init__(self,every=8):
        self.every=max(1,int(every));self.seen=defaultdict(int);self.data={}

    def maybe(self,path,rows):
        q=path.m;self.seen[q]+=1
        if self.seen[q]!=1 and self.seen[q]%self.every:return None
        probe=SpecDeviceProbe(path,rows,self.add);probe.mark('start')
        return probe

    def add(self,rank,q,rows,status,forced,values):
        key=(rank,q,status,forced)
        sample=self.data.setdefault(key,dict(count=0,rows=0,sums=defaultdict(float)))
        sample['count']+=1;sample['rows']+=rows
        for name,value in values.items():sample['sums'][name]+=value
        count=sample['count']
        metrics=' '.join(f'{k}={v/count:.1f}' for k,v in sample['sums'].items())
        print(f'[LightHead] TP2 spec paired timing rank={rank} Q={q} status={status} forced={int(forced)} samples={count} mean_M={sample["rows"]/count:.1f} {metrics}',flush=True)
