"""CPU-only variant specification and summary helpers."""
import re,statistics,math
PLANES={'none':(), 'residual1':(1,), 'residual2':(1,1), 'residual3':(1,1,1), 'direct2':(2,), 'residual2then1':(2,1), 'residual1then2':(1,2)}
DEFAULT=('int4_none','int4_residual1','int4_residual2','int4_residual3','int4_direct2','int4_residual2then1','int4_residual1then2','int5_none','int5_residual1','int5_residual2','int5_residual3','int6_none','int6_residual1','int7_none')
def parse_variant(s):
    m=re.fullmatch(r'int([34567])_([a-z0-9]+)(?:@([0-9]+)x([0-9]+))?',s)
    if not m:raise ValueError('invalid variant: '+s)
    b,method,cta,tile=m.groups();b=int(b);cta=int(cta or 512);tile=int(tile or 1)
    if method not in PLANES or not 1<=cta<=16384 or tile not in (1,2,4,8):raise ValueError('invalid variant: '+s)
    if not PLANES[method] and (cta!=512 or tile!=1):raise ValueError('no residual stage to tune: '+s)
    return b,method,cta,tile

def q(xs,p):
    if not xs:return None
    xs=sorted(xs);i=(len(xs)-1)*p;j=int(i);return xs[j]+(xs[min(j+1,len(xs)-1)]-xs[j])*(i-j)

def timing_summary(rows):
    # Each timed row is a median of repeated graph batches, not per-token ITL.
    rs=[r for r in rows if r.get('graph_us') is not None]
    x=[r['graph_us'] for r in rs];f=[r['graph_us'] for r in rs if r['accepted']];b=[r['graph_us'] for r in rs if not r['accepted']]
    def mean(z):return statistics.mean(z) if z else None
    stock=mean([r['stock_us'] for r in rs]);m=mean(x)
    return dict(timed_rows=len(rs),stock_us=stock,conditional_graph_us_mean=m,conditional_graph_us_p50=q(x,.5),conditional_graph_us_p95=q(x,.95),conditional_graph_us_p99=q(x,.99),conditional_graph_us_p999=q(x,.999),conditional_graph_us_max=max(x) if x else None,speedup=stock/m if m and stock else None,fast_timed_rows=len(f),fallback_timed_rows=len(b),fast_us_mean=mean(f),fallback_us_mean=mean(b),fast_us_p95=q(f,.95),fallback_us_p95=q(b,.95))

def pareto(rows):
    good=[r for r in rows if r.get('status')=='passed' and r.get('conditional_graph_us_mean') is not None]
    def dominates(a,b):
        ks=('additional_mib','conditional_graph_us_mean','fallback_rate')
        return all(a[k]<=b[k] for k in ks) and any(a[k]<b[k] for k in ks)
    return [r['method'] for r in good if not any(dominates(s,r) for s in good if s is not r)]
