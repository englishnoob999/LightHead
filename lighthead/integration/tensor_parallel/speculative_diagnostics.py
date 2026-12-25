"""Nonblocking diagnostic snapshots for distributed speculative decode.

Diagnostics never control a sampling or collective route. They may be
dropped if the bounded queue fills; counters distinguish completed samples
from dropped ones. CUDA events are polled, never synchronized. The pinned CPU
slot is read/reused only after its D2H event completes on the producing stream.
"""
from collections import deque


class _PinnedCudaBackend:
    def allocate(self,width):
        import torch
        return torch.empty(width,dtype=torch.int64,device='cpu',pin_memory=True)

    def size(self,values):
        return values.numel()

    def enqueue(self,slot,values,size):
        import torch
        if values.device.type!='cuda':
            raise ValueError('CUDA diagnostic snapshot requires a CUDA tensor')
        with torch.cuda.device(values.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError('diagnostic copy inside CUDA graph capture')
            stream=torch.cuda.current_stream(values.device)
            source=values.detach().reshape(-1).to(dtype=torch.int64).contiguous()
            slot[:size].copy_(source,non_blocking=True)
            done=torch.cuda.Event(enable_timing=False)
            done.record(stream)
        # Preserve source storage until the D2H event is complete.
        return done,source

    def completed(self,ticket):
        return ticket[0].query()

    def read(self,slot,size):
        # This is pinned CPU memory, never a CUDA .tolist().
        return slot[:size].tolist()


class AsyncIntSnapshots:
    """Bounded pool of CUDA -> pinned CPU diagnostic snapshots.

    `submit` and `poll` never wait for a GPU. Keep callbacks host-only.
    Outstanding slots remain owned until completion (or object teardown).
    An optional backend makes the lifetime/polling protocol CPU-testable.
    """
    def __init__(self,capacity=8,width=1024,backend=None):
        if capacity<1 or width<1:raise ValueError('invalid snapshot ring geometry')
        self.capacity=capacity;self.width=width
        self.backend=backend if backend is not None else _PinnedCudaBackend()
        self.slots=None
        self.free=deque()
        self.pending=[]
        self.completed=0;self.dropped=0;self.errors=0
        self.disabled=False

    def _initialize(self):
        if self.slots is not None:return True
        try:
            self.slots=[self.backend.allocate(self.width) for _ in range(self.capacity)]
            self.free.extend(range(self.capacity))
            return True
        except (RuntimeError,ValueError):
            # Diagnostics must never turn into a synchronous pageable copy.
            self.errors+=1;self.disabled=True
            return False

    def prepare(self):
        """Reserve pinned slots at setup, before the latency-critical path."""
        return not self.disabled and self._initialize()

    def poll(self):
        if not self.pending:return 0
        still=[]
        completed=0
        for index,size,ticket,callback in self.pending:
            try:ready=self.backend.completed(ticket)
            except RuntimeError:
                # A failed event may still own in-flight DMA memory. Retain
                # the slot and disable new work rather than unsafe reuse.
                self.disabled=True;self.errors+=1
                still.append((index,size,ticket,callback))
                continue
            if not ready:
                still.append((index,size,ticket,callback))
                continue
            try:
                result=self.backend.read(self.slots[index],size)
                callback(result)
            except (RuntimeError,ValueError):
                self.errors+=1
            finally:
                self.free.append(index)
            completed+=1
        self.pending=still
        self.completed+=completed
        return completed

    def submit(self,values,callback):
        self.poll()
        size=self.backend.size(values)
        if self.disabled or size<1 or size>self.width or not self._initialize() or not self.free:
            self.dropped+=1
            return False
        index=self.free.popleft()
        try:ticket=self.backend.enqueue(self.slots[index],values,size)
        except (RuntimeError,ValueError):
            # If enqueue failed after starting a copy the slot might still be
            # live. Keep ownership and disable the ring; never reuse it.
            self.errors+=1;self.dropped+=1;self.disabled=True
            return False
        self.pending.append((index,size,ticket,callback))
        return True


class SpecProjectionDiagnostics:
    """Host-side reporting and sampled GPU statistics for a projection."""
    def __init__(self,counts,tp,*,capacity=8,width=1024):
        self.counts=counts;self.tp=tp
        self.snapshots=AsyncIntSnapshots(capacity,width)
        # Host pinning may be expensive on first use; reserve at projection
        # construction rather than on the first benchmark request.
        self.snapshots.prepare()

    def poll(self):
        self.snapshots.poll()
        self.counts['spec_diagnostic_snapshots_completed']=self.snapshots.completed
        self.counts['spec_diagnostic_snapshots_dropped']=self.snapshots.dropped
        self.counts['spec_diagnostic_snapshot_errors']=self.snapshots.errors
        self.counts['spec_diagnostic_snapshots_pending']=len(self.snapshots.pending)

    def submit(self,values,callback):
        """Shared hook for device-path aggregate integer counters."""
        ok=self.snapshots.submit(values,callback)
        self.poll()
        return ok

    def fallback(self,path,rows,gathered,status,replayed,*,first_shape=False):
        import torch
        base=f'spec_sampling_m{rows}_'
        statuses=gathered[:,::path.spec_wire_cap+1]
        bad=(statuses!=1)
        force=getattr(path,'force',None)
        force_value=(force.reshape(1).to(torch.int64) if isinstance(force,torch.Tensor) else
                     bad.new_full((1,),1 if force else 0,dtype=torch.int64))
        status_value=(status.reshape(1).to(torch.int64) if isinstance(status,torch.Tensor)
                      else force_value.new_full((1,),int(status)))
        values=torch.cat((bad.any(1).sum(dtype=torch.int64).reshape(1),
                          bad.sum(0,dtype=torch.int64),force_value,status_value))
        q=path.m;rank=path.rank;name=type(path).__name__;tp=self.tp
        def received(v):
            invalid=int(v[0]);per_rank=v[1:1+tp]
            self.counts[base+'diagnostic_stock_rows']+=rows
            self.counts[base+'invalid_sender_rows']+=invalid
            for r,bad_rows in enumerate(per_rank):
                self.counts[base+f'rank{r}_invalid_sender_rows']+=int(bad_rows)
            if not invalid:self.counts[base+'malformed_payload_rows']+=rows
            if rank==0 and first_shape:
                print(f'[LightHead] TP{tp} spec fallback M={rows} Q={q} status={v[-1]} '
                      f'local_path={name} invalid_rows={invalid}/{rows} '
                      f'per_rank_invalid={per_rank} local_replayed={replayed} force={bool(v[-2])}',flush=True)
        if not self.submit(values,received):
            self.counts[base+'diagnostic_stock_dropped_rows']+=rows

    def local(self,path,rows,steps):
        if steps!=1 and steps%64:return
        last=getattr(path,'rescue_state',None)
        rank=path.rank;q=path.m
        if last is not None:
            def received_local(v):
                print(f'[LightHead] TP{self.tp} spec local rescue rank={rank} M={rows} Q={q} '
                      f'unresolved={v[0]} bucket={v[1]} full_rows={v[2]}',flush=True)
            self.submit(last,received_local)
        trace=getattr(path,'packet_trace',None)
        if trace is not None:
            capacities=tuple(path.rescue_sizes)
            def received_trace(v):
                print(f'[LightHead] TP{self.tp} spec local packet rank={rank} Q={q} '
                      f'direct={v[0]} after_union={v[1]} unresolved_before_bucket={v[2]} '
                      f'buckets={dict(zip(capacities,v[3:3+len(capacities)]))} full_steps={v[-3]} '
                      f'full_rows={v[-2]} final_invalid={v[-1]}',flush=True)
            self.submit(trace,received_trace)

    def timing(self,path,rows,events,status,replayed):
        import torch
        # All four timing events are already recorded on the current stream.
        # Reading elapsed times in the callback is safe only AFTER the D2H
        # completion event, which is recorded after those timing events.
        state=getattr(path,'state',None) if replayed else None
        keys=('fused_restore','spec_sparse_union') if state is not None else ()
        flags=[]
        for key in keys:
            flag=state.get(key,False)
            flags.append(flag.reshape(1).to(torch.int64) if isinstance(flag,torch.Tensor)
                         else path.x.new_full((1,),int(bool(flag)),dtype=torch.int64))
        status_value=(status.reshape(1).to(torch.int64) if isinstance(status,torch.Tensor)
                      else path.x.new_full((1,),int(status),dtype=torch.int64))
        values=torch.cat((*flags,status_value)) if flags else status_value
        q=path.m;tp=self.tp
        def received(v):
            local,gather,verify=(a.elapsed_time(b)*1000 for a,b in zip(events,events[1:]))
            detail=''.join(f' {key}_active={int(value)}' for key,value in zip(keys,v))
            print(f'[LightHead] TP{tp} spec timing M={rows} Q={q} local_us={local:.1f} '
                  f'gather_us={gather:.1f} packet_verify_us={verify:.1f} status={v[-1]}'+detail,flush=True)
        self.submit(values,received)
