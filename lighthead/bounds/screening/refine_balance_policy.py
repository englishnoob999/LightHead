"""Pure-Python policy and scheduling reference for optional refinement balance."""
import os

def balance_config(m,n,*,snapshots=False,profile_counts=False,env=None):
    env=os.environ if env is None else env
    if env.get('LIGHTHEAD_REFINE_BALANCE','0')!='1' or m<16 or snapshots or profile_counts:
        return None
    pool=int(env.get('LIGHTHEAD_REFINE_BALANCE_CTAS','512'))
    chunk=int(env.get('LIGHTHEAD_REFINE_BALANCE_CHUNK','4'))
    if not 32<=pool<=4096 or chunk not in (1,2,4,8,16):
        raise ValueError('refine balance requires CTAS=32..4096 and CHUNK=1/2/4/8/16')
    if m*n+pool>=2**31:
        return None
    return pool,chunk

def reference_jobs(counts,n,active,pool,chunk):
    counts=[max(0,min(c,n)) if i<active else 0 for i,c in enumerate(counts)]
    size=1 if sum(counts)<=2*pool else chunk
    jobs=[(r,lo,min(lo+size,c)) for r,c in enumerate(counts) for lo in range(0,c,size)]
    return size,jobs
