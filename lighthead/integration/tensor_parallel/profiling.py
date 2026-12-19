"""Opt-in diagnostic timings; NEVER use profiled throughput as normal speed."""
from collections import defaultdict
from time import perf_counter
import math


def add_sample(state,m,values,route=0):
    # Route 0 is the certified graph. Keep fallback costs separate.
    key=f'M={m}/'+('fast' if route==0 else f'route{route}')
    samples=state.setdefault('profile_samples',{}).setdefault(key,defaultdict(list))
    for name,value in values.items():samples[name].append(float(value))
    state['counts']['profile_calls']+=1


def summarize(state):
    out={}
    for key,columns in state.get('profile_samples',{}).items():
        out[key]={}
        for name,values in columns.items():
            a=sorted(values);n=len(a)
            suffix='count' if name.endswith('_count') else 'us'
            out[key][name]={'count':n,'mean_'+suffix:sum(a)/n,'p50_'+suffix:a[(n-1)//2],'p95_'+suffix:a[max(0,math.ceil(.95*n)-1)]}
    return out


def begin_fallback():
    import torch
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    t=perf_counter();a.record();return a,b,t


def end_fallback(state,m,timer):
    a,b,t=timer;b.record();b.synchronize()
    add_sample(state,m,dict(fallback_gpu=a.elapsed_time(b)*1000,fallback_host=(perf_counter()-t)*1e6),route='fallback')


def profile_stock(state,m,fn):
    timer=begin_fallback();a,b,t=timer
    result=fn();b.record();b.synchronize()
    add_sample(state,m,dict(stock_runner_gpu=a.elapsed_time(b)*1000,stock_runner_host=(perf_counter()-t)*1e6),route='stock')
    return result
