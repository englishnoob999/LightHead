"""Opt-in diagnostics of the real dynamic TP2 server path.

Never set the offline developer diagnostics switch: it changes the runtime
to fixed-request reference sampling. These reports use already collected
row counters and (optionally) the existing CUDA-event profile.
"""


def report(state,m,*,timing=False,force=False):
    if state.get('rank')!=0:return
    counts=state['counts'];steps=counts.get(f'serving_seen_m{m}',0)
    if not force and steps!=1 and steps%64:return
    s=state['shapes'].get(str(m),{})
    names=('attempted_rows','fast_rows','primary_rows','sparse_rescue_rows',
           'dense_fallback_rows','full_stock_rows','compact_sampler_rescue_rows')
    values=' '.join(f'{name}={s.get(name,0)}' for name in names)
    routes=' '.join(f'route{i}={s.get(f"timed_sampler_route{i}",0)}' for i in range(5))
    reasons=' '.join(f'{k}={v}' for k,v in sorted(s.items()) if k.startswith('sampler_reason_'))
    meta=state.get('meta',{})
    print(f'[LightHead] TP2 serving routes M={m} seen_steps={steps} '
          f'bypass_steps={counts.get(f"bypass_m{m}",0)} '
          f'query_mode={meta.get("tp2_query_mode","unknown")} {values} {routes} {reasons}',flush=True)
    if timing:
        prefix=f'M={m}/'
        for key,columns in state.get('profile_samples',{}).items():
            if not key.startswith(prefix) or not columns:continue
            n=max(len(v) for v in columns.values())
            means=' '.join(f'{name}={sum(v)/len(v):.1f}' for name,v in columns.items() if v)
            print(f'[LightHead] TP2 serving timing M={m} route={key[len(prefix):]} samples={n} {means}',flush=True)
