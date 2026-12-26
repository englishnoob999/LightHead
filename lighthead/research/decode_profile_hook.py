"""Untimed ordinary HTTP decode-stage profiler.

Opt-in only, wraps the actual installed runner after load. No shadow, CPU
decision readback or synchronization. CUDA events delimit current-stream
spans; they are not a sum of individual kernel durations.
"""
from __future__ import annotations
from collections import deque
import functools
import json
import os
import threading
import time
from pathlib import Path

_installed=False


class PureDecode:
    def __init__(self):self.prompts={}
    def update(self,s):
        for rid in getattr(s,'finished_req_ids',()) or ():self.prompts.pop(rid,None)
        new=getattr(s,'scheduled_new_reqs',None)
        cached=getattr(s,'scheduled_cached_reqs',None)
        counts=getattr(s,'num_scheduled_tokens',None)
        drafts=getattr(s,'scheduled_spec_decode_tokens',None)
        if new is None or cached is None or counts is None or drafts is None:return 0
        for req in new:
            tokens=getattr(req,'prompt_token_ids',None)
            self.prompts[req.req_id]=len(tokens) if tokens is not None else None
        if new or drafts or not counts or any(x!=1 for x in counts.values()):return 0
        ids=getattr(cached,'req_ids',None);computed=getattr(cached,'num_computed_tokens',None)
        if ids is None or computed is None or len(ids)!=len(counts) or len(computed)!=len(ids) or set(ids)!=set(counts):return 0
        for rid,n in zip(ids,computed):
            prompt=self.prompts.get(rid)
            if prompt is None or n<prompt:return 0
        return len(ids)


class Trace:
    def __init__(self,torch,device,folder,rank,every=8,model_graph=False):
        self.torch=torch;self.device=device;self.folder=Path(folder);self.rank=rank
        self.every=every;self.tracker=PureDecode();self.step=0;self.eligible=0
        self.model_graph=model_graph;self.graph_hook_ready=False;self.policy_hook_ready=False
        self.in_execute=False;self.in_sample=False;self.thread=None
        self.frame=None;self.pending=deque();self.dropped=0
        self.folder.mkdir(parents=True,exist_ok=True)
        self.path=self.folder/f'rank{rank}.jsonl'
        self.path.touch()
    def event(self,stream):
        e=self.torch.cuda.Event(enable_timing=True);e.record(stream);return e
    def stream(self):return self.torch.cuda.current_stream(self.device)
    def poll(self):
        # Event.query() is nonblocking. Never force the host to wait.
        while self.pending and self.pending[0]['last'].query():
            f=self.pending.popleft()
            def us(a,b):return f[a].elapsed_time(f[b])*1000.
            try:
                total=us('start','last');sample=us('sample_start','sample_end')
                if f['nested']:
                    other=max(0.,total-sample);gap=0.
                else:
                    other=us('start','execute_end');gap=max(0.,us('execute_end','sample_start'))
                head=us('head_start','head_end') if f.get('head_end') and f.get('heads')==1 else None
                if total<=0 or sample<0 or sample>total+.5 or other>total+.5 or (head is not None and (head<0 or head>sample+.5)):
                    self.dropped+=1;continue
                row=dict(rank=self.rank,step=f['step'],phase=f['phase'],m=f['m'],
                    total_us=total,head_sample_us=sample,model_other_us=other,
                    inter_call_gap_us=gap,stock_head_us=head,nested=f['nested'],dropped=self.dropped)
                if self.model_graph:
                    row.update(self.model_breakdown(f,other))
                with self.path.open('a') as out:out.write(json.dumps(row)+'\n')
            except RuntimeError:
                self.dropped+=1
    def begin(self,s):
        self.poll()
        if self.frame is not None:
            # Unpaired execute/sample or interleaving: do not invent a span.
            self.frame=None;self.dropped+=1
        self.step+=1
        m=self.tracker.update(s)
        if not m:return
        self.eligible+=1
        if self.eligible%self.every!=0 or len(self.pending)>=16:return
        try:phase=(self.folder/'phase.txt').read_text().strip()
        except OSError:return
        if not phase.startswith('C') or not phase[1:].isdigit():return
        if self.torch.cuda.is_current_stream_capturing():return
        st=self.stream()
        self.frame=dict(step=self.step,m=m,phase=phase,stream=st,start=self.event(st),heads=0)
        if self.model_graph:
            self.frame.update(graphs=[],graph_missed=0,policy_calls=0,policy_ns=0)
            lengths=s.scheduled_cached_reqs.num_computed_tokens
            self.frame.update(context_mean=sum(lengths)/m,context_max=max(lengths))

    def model_frame(self):
        # Never time head graph replays, startup qualification or other
        # threads. Model execution may invoke sample() inside execute_model.
        return (self.frame if self.model_graph and self.in_execute and not self.in_sample
                and self.thread==threading.get_ident() else None)

    def graph_begin(self):
        f=self.model_frame()
        if f is None:return None
        if (self.stream()!=f['stream'] or self.torch.cuda.is_current_stream_capturing()
                or 'sample_start' in f):
            f['graph_missed']+=1;return None
        return f,self.event(f['stream'])

    def graph_end(self,mark,host_ns):
        if mark is None:return
        f,start=mark
        if f is not self.frame:return
        if self.stream()!=f['stream'] or self.torch.cuda.is_current_stream_capturing():
            f['graph_missed']+=1;return
        f['graphs'].append((start,self.event(f['stream']),host_ns))

    def model_breakdown(self,f,other):
        graph=f['graphs']
        observed=self.graph_hook_ready and bool(graph) and not f['graph_missed']
        elapsed=before=residual=submit=None
        if observed:
            # All recorded graph intervals are sequential on the same
            # current stream and before sampler entry.
            elapsed=sum(a.elapsed_time(b)*1000. for a,b,_ in graph)
            before=f['start'].elapsed_time(graph[0][0])*1000.
            residual=other-before-elapsed
            if min(elapsed,before,residual)<-.5 or elapsed>other+.5:
                observed=False
                elapsed=before=residual=None
            else:
                elapsed=max(0.,elapsed);before=max(0.,before);residual=max(0.,residual)
                submit=sum(n for _,_,n in graph)/1000.
        host=f.get('execute_host_ns')
        if host is not None and f['nested']:
            sample_host=f.get('sample_host_ns')
            host=host-sample_host if sample_host is not None else None
        return dict(model_graph_observed=bool(observed),
                    model_graph_calls=len(graph) if self.graph_hook_ready else None,
                    model_graph_missed=f['graph_missed'] if self.graph_hook_ready else None,
                    model_graph_us=elapsed,model_before_graph_us=before,
                    model_outside_graph_after_us=residual,
                    model_graph_submit_cpu_us=submit,
                    model_execute_host_us=max(0.,host/1000.) if host is not None else None,
                    model_policy_calls=f['policy_calls'] if self.policy_hook_ready else None,
                    model_policy_cpu_us=f['policy_ns']/1000. if self.policy_hook_ready else None,
                    context_mean=f['context_mean'],context_max=f['context_max'])

    def finish_execute(self):
        f=self.frame
        if f is None:return
        st=self.stream()
        if st!=f['stream'] or self.torch.cuda.is_current_stream_capturing():self.drop();return
        f['execute_end']=self.event(st)
        if 'sample_end' in f:
            f['nested']=True;self.complete('execute_end')
    def begin_sample(self,batch):
        f=self.frame
        if f is None:return
        if (self.stream()!=f['stream'] or self.torch.cuda.is_current_stream_capturing() or
            'sample_start' in f or batch is None or batch.num_reqs!=f['m'] or
            batch.logits_indices.numel()!=f['m'] or batch.num_draft_tokens):
            self.drop();return
        f['sample_start']=self.event(f['stream'])
    def finish_sample(self):
        f=self.frame
        if f is None or 'sample_start' not in f:return
        if self.stream()!=f['stream']:self.drop();return
        f['sample_end']=self.event(f['stream'])
        if 'execute_end' in f:
            f['nested']=False;self.complete('sample_end')
    def begin_head(self):
        f=self.frame
        if f is None or 'sample_start' not in f:return
        if self.stream()!=f['stream']:self.drop();return
        f['heads']+=1
        if f['heads']==1:f['head_start']=self.event(f['stream'])
    def finish_head(self):
        f=self.frame
        if f is not None and f.get('heads')==1 and 'head_start' in f:
            if self.stream()!=f['stream']:self.drop();return
            f['head_end']=self.event(f['stream'])
    def complete(self,key):
        f=self.frame;f['last']=f[key];self.pending.append(f);self.frame=None
        self.poll()
    def drop(self):
        if self.frame is not None:self.dropped+=1;self.frame=None


def install_model_graph_hooks(trace,torch):
    """Diagnostic-only wrappers. No CUDA synchronization or model state change."""
    try:
        graph_cls=torch.cuda.CUDAGraph
        replay=graph_cls.replay
        @functools.wraps(replay)
        def replay_wrapped(self,*a,**kw):
            mark=trace.graph_begin()
            if mark is None:return replay(self,*a,**kw)
            t=time.perf_counter_ns()
            result=replay(self,*a,**kw)
            ns=time.perf_counter_ns()-t
            trace.graph_end(mark,ns)
            return result
        graph_cls.replay=replay_wrapped
        trace.graph_hook_ready=True
    except (AttributeError,TypeError) as exc:
        print(f'[LightHead] model graph hook unavailable: {exc}',flush=True)

    from lighthead.sampling.policy import Policy
    update=Policy.update
    @functools.wraps(update)
    def update_wrapped(self,*a,**kw):
        f=trace.model_frame()
        if f is None:return update(self,*a,**kw)
        t=time.perf_counter_ns()
        try:return update(self,*a,**kw)
        finally:
            f['policy_calls']+=1;f['policy_ns']+=time.perf_counter_ns()-t
    Policy.update=update_wrapped
    trace.policy_hook_ready=True
    print(f'[LightHead] model graph breakdown hook rank={trace.rank} graph={trace.graph_hook_ready} policy={trace.policy_hook_ready}',flush=True)


def attach_runner(runner,folder,every):
    import torch
    from vllm.distributed import get_tensor_model_parallel_rank
    breakdown=os.getenv('LIGHTHEAD_DECODE_MODEL_GRAPH')=='1'
    trace=Trace(torch,runner.device,folder,get_tensor_model_parallel_rank(),every,model_graph=breakdown)
    if breakdown:install_model_graph_hooks(trace,torch)
    cls=type(runner)
    execute=cls.execute_model;sample=cls.sample
    @functools.wraps(execute)
    def execute_wrapped(self,*a,**kw):
        if self is not runner:return execute(self,*a,**kw)
        trace.begin(a[0] if a else kw.get('scheduler_output'))
        f=trace.frame if breakdown else None
        if f is not None:
            trace.in_execute=True;trace.thread=threading.get_ident()
            started=time.perf_counter_ns()
        try:
            result=execute(self,*a,**kw)
        except BaseException:
            trace.drop();raise
        finally:
            if f is not None:
                f['execute_host_ns']=time.perf_counter_ns()-started
                trace.in_execute=False;trace.thread=None
        trace.finish_execute()
        return result
    @functools.wraps(sample)
    def sample_wrapped(self,*a,**kw):
        if self is not runner:return sample(self,*a,**kw)
        trace.begin_sample(a[1] if len(a)>1 else kw.get('input_batch'))
        f=trace.frame if breakdown else None
        if f is not None:
            trace.in_sample=True;started=time.perf_counter_ns()
        try:result=sample(self,*a,**kw)
        except BaseException:
            trace.drop();raise
        finally:
            if f is not None:
                f['sample_host_ns']=time.perf_counter_ns()-started
                trace.in_sample=False
        trace.finish_sample()
        return result
    cls.execute_model=execute_wrapped
    cls.sample=sample_wrapped
    # Original Stock projection only. LH fused stages are intentionally
    # reported together; fallback-only native calls do not define its head.
    if os.getenv('USE_LIGHTHEAD')=='0' or os.getenv('LIGHTHEAD_TP2_INITIALIZED_STOCK')=='1':
        obj=runner.model_state
        state_cls=type(obj);head=state_cls.compute_sample_logits
        @functools.wraps(head)
        def head_wrapped(self,*a,**kw):
            if self is not obj:return head(self,*a,**kw)
            trace.begin_head()
            try:result=head(self,*a,**kw)
            except BaseException:trace.drop();raise
            trace.finish_head()
            return result
        state_cls.compute_sample_logits=head_wrapped
    graph_control=os.getenv('LIGHTHEAD_DECODE_NCCL_GRAPH_ONLY')=='1'
    if os.getenv('LIGHTHEAD_DECODE_NCCL_GROUP_ONLY')=='1' or graph_control:
        if os.getenv('USE_LIGHTHEAD')!='0':raise RuntimeError('NCCL group control requires Stock')
        from .nccl_group_control import install
        install(runner,torch,trace.rank,capture_graphs=graph_control)
    mm=torch.backends.cuda.matmul
    print(f'[LightHead] decode precision rank={trace.rank} bf16_reduced={mm.allow_bf16_reduced_precision_reduction}',flush=True)
    print(f'[LightHead] decode stage profile ready rank={trace.rank} every={every}',flush=True)


def register():
    global _installed
    folder=os.getenv('LIGHTHEAD_DECODE_PROFILE_DIR')
    if _installed or not folder:return
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    every=int(os.getenv('LIGHTHEAD_DECODE_PROFILE_EVERY','8'))
    if every<1:raise ValueError('decode profile interval must be positive')
    old=GPUModelRunner.load_model
    @functools.wraps(old)
    def load(self,*a,**kw):
        # Public lazy loading installs its production hooks during old().
        # The diagnostic wraps those actual hooks, not their stock originals.
        result=old(self,*a,**kw)
        if not getattr(self,'speculative_config',None):
            attach_runner(self,folder,every)
        else:
            print('[LightHead] decode stage profile unavailable: ordinary decoding only',flush=True)
        return result
    GPUModelRunner.load_model=load
    _installed=True
