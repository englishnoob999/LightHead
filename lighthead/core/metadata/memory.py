"""Startup-only memory pressure control for weight fitting.

No allocator configuration changes or arithmetic changes. The guard releases
unused allocator blocks, never tensors or graph memory that are still live.
It is passed explicitly to public TP1 metadata construction.
"""
MIB=1024**2
GIB=1024**3


class MetadataMemoryGuard:
    def __init__(self,device,*,cuda=None,max_idle_bytes=512*MIB,free_target_bytes=2*GIB,hard_floor_bytes=128*MIB):
        if cuda is None:
            import torch
            cuda=torch.cuda
        if min(max_idle_bytes,free_target_bytes,hard_floor_bytes)<=0:
            raise ValueError('metadata memory limits must be positive')
        self.cuda=cuda;self.device=device
        self.max_idle=max_idle_bytes
        self.initial=self.snapshot()
        # Do not demand a fixed multi-GiB margin on small/near-full devices.
        self.free_target=min(free_target_bytes,max(128*MIB,self.initial['free_bytes']//4))
        self.hard_floor=min(hard_floor_bytes,max(16*MIB,self.free_target//4))
        self.idle_baseline=self.initial['idle_bytes']
        self.peak_reserved=self.initial['reserved_bytes']
        self.peak_allocated=self.initial['allocated_bytes']
        self.min_free=self.initial['free_bytes']
        self.reclaims=0;self.released_bytes=0;self.checkpoints=0
        self.last=self.initial
        self.phase='start'
        self.checkpoint('start',force=True,report=True)

    def snapshot(self):
        free,total=self.cuda.mem_get_info(self.device)
        allocated=self.cuda.memory_allocated(self.device)
        reserved=self.cuda.memory_reserved(self.device)
        return dict(allocated_bytes=allocated,reserved_bytes=reserved,
                    free_bytes=free,total_bytes=total,
                    idle_bytes=max(0,reserved-allocated))

    def _observe(self,s):
        self.peak_reserved=max(self.peak_reserved,s['reserved_bytes'])
        self.peak_allocated=max(self.peak_allocated,s['allocated_bytes'])
        self.min_free=min(self.min_free,s['free_bytes'])
        self.last=s

    def checkpoint(self,label=None,*,force=False,report=False):
        if label is not None:self.phase=label
        self.checkpoints+=1
        before=self.snapshot()
        self._observe(before)
        self.idle_baseline=min(self.idle_baseline,before['idle_bytes'])
        if force or before['idle_bytes']-self.idle_baseline>=self.max_idle or before['free_bytes']<self.free_target:
            self.cuda.synchronize(self.device)
            self.cuda.empty_cache()
            after=self.snapshot()
            self.reclaims+=1
            self.released_bytes+=max(0,before['reserved_bytes']-after['reserved_bytes'])
            self._observe(after)
            # Non-releasable split blocks may remain. Only a NEW buildup
            # beyond this baseline should trigger an idle-cache reclaim.
            self.idle_baseline=after['idle_bytes']
            # Continued allocations at a few MiB free can otherwise produce
            # tens of thousands of allocator retry warnings. Stop before
            # exhausting VRAM if even a synchronized reclaim cannot help.
            if after['free_bytes']<self.hard_floor:
                self.report('pressure after reclaim')
                raise RuntimeError('LightHead metadata memory exhausted during '
                                   +self.phase+'; synchronized allocator reclaim left '
                                   +f"{after['free_bytes']/MIB:.1f} MiB free. "
                                   +'Inspect other GPU processes and live/non-releasable allocations; '
                                   +'not a CUDA Graph capture failure.')
        if report:self.report()

    def report(self,suffix=None):
        label=self.phase+(' ('+suffix+')' if suffix else '')
        values=', '.join(f'{k}={v/GIB:.3f} GiB' for k,v in self.last.items())
        print(f'[LightHead] metadata memory {label}: {values}, '
              f'reclaims={self.reclaims}, released={self.released_bytes/GIB:.3f} GiB',
              flush=True)

    def summary(self):
        return dict(initial=self.initial,final=self.last,
                    sampled_peak_reserved_bytes=self.peak_reserved,
                    sampled_peak_allocated_bytes=self.peak_allocated,
                    sampled_min_free_bytes=self.min_free,
                    reclaims=self.reclaims,released_bytes=self.released_bytes,
                    checkpoints=self.checkpoints,max_idle_bytes=self.max_idle,
                    free_target_bytes=self.free_target,hard_floor_bytes=self.hard_floor)
