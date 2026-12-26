"""Opt-in allocator attribution for the initialized-then-released control."""
from collections import defaultdict
import json
from pathlib import Path


def active_blocks(snapshot,device):
    index=getattr(device,'index',device)
    result={}
    segments=snapshot.get('segments',[]) if isinstance(snapshot,dict) else snapshot
    for segment in segments:
        if index is not None and segment.get('device')!=index:continue
        address=int(segment['address'])
        for block in segment['blocks']:
            addr=int(block.get('address',address))
            size=int(block['size'])
            if block.get('state')=='active_allocated':
                frames=tuple((str(f.get('name','')),str(f.get('filename','')),int(f.get('line') or 0)) for f in block.get('frames',[]))
                result[addr]=(size,frames)
            address+=size
    return result


def summarize_remaining(before,after):
    groups=defaultdict(lambda:dict(bytes=0,blocks=0,sizes=defaultdict(int)))
    for addr,(size,frames) in after.items():
        if addr in before and before[addr][0]==size:continue
        g=groups[frames];g['bytes']+=size;g['blocks']+=1;g['sizes'][size]+=1
    return sorted((dict(g,frames=[dict(name=n,filename=f,line=l) for n,f,l in frames]) for frames,g in groups.items()),key=lambda g:g['bytes'],reverse=True)


def begin(torch,device):
    # State-only history collects the origins of currently live allocations,
    # without keeping the enormous alloc/free event history of qualification.
    try:
        torch.cuda.memory._record_memory_history(enabled='state',context='state',stacks='all',device=device)
        return active_blocks(torch.cuda.memory._snapshot(),device)
    except (AttributeError,RuntimeError,TypeError,ValueError) as e:
        print(f'[LightHead] TP2 allocator attribution unavailable: {e}',flush=True)
        return None


def finish(torch,device,baseline,folder,rank):
    if baseline is None:return
    try:
        groups=summarize_remaining(baseline,active_blocks(torch.cuda.memory._snapshot(),device))
        result=dict(rank=rank,remaining_bytes=sum(g['bytes'] for g in groups),groups=groups)
        Path(folder,f'remaining_allocations_rank{rank}.json').write_text(json.dumps(result,indent=2))
        print(f"[LightHead] TP2 allocator remaining rank={rank} bytes={result['remaining_bytes']} groups={len(groups)}",flush=True)
        for g in groups[:8]:
            # Keep all frames in the JSON, highlight decisive symbols in log.
            names=[f['name'] for f in g['frames']]
            relevant=[x for x in names if any(k in x.lower() for k in ('cublas','workspace','graph','lighthead','scratch'))]
            print(f"[LightHead] TP2 allocator remaining rank={rank} bytes={g['bytes']} blocks={g['blocks']} frames={'; '.join((relevant or names)[:8])}",flush=True)
    except (AttributeError,RuntimeError,TypeError,ValueError,OSError) as e:
        print(f'[LightHead] TP2 allocator attribution failed: {e}',flush=True)


def stop(torch,device):
    try:torch.cuda.memory._record_memory_history(enabled=None,device=device)
    except (AttributeError,RuntimeError,TypeError,ValueError):pass
