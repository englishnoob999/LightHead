"""Diagnostic CUDA kernel trace, outside all measured timing and audits."""
from collections import defaultdict
from lighthead.utils.common import csvwrite,write
import torch,statistics

def profile(path,h,count,out,trace=False):
    out.mkdir(exist_ok=False)
    try:
        xs=[h[i*path.m:(i+1)*path.m].to(path.x.device).contiguous() for i in range(count)]
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as p:
            for x in xs:
                path.x.copy_(x)
                if path.graph is not None:path.graph.replay()
                else:path.execute(lambda pred,body:body() if bool(pred.item()) else None)
            torch.cuda.synchronize()
        ks=defaultdict(list)
        for e in p.events():
            if e.device_type==torch.autograd.DeviceType.CUDA:ks[e.name].append(e.time_range.elapsed_us())
        rows=[dict(kernel=k,calls=len(v),total_us=sum(v),us_per_batch=sum(v)/count,mean_us=statistics.mean(v)) for k,v in ks.items()]
        csvwrite(out/'kernels.csv',sorted(rows,key=lambda r:-r['total_us']))
        if trace:p.export_chrome_trace(str(out/'trace.json'))
        write(out/'summary.json',dict(complete=bool(rows),profile_batches=count,kernel_calls=sum(len(v) for v in ks.values()),kernel_us_per_batch=sum(sum(v) for v in ks.values())/count,note='GPU event sum, not Graph wall time. Includes input copy; sparse audit materialization excluded.'))
    except Exception as e:
        write(out/'summary.json',dict(complete=False,error=repr(e)));print('profile unavailable:',repr(e),flush=True)
