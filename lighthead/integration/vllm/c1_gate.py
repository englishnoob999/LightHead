"""Explicit, evidence-gated C1 MoE exception. CPU-only, no GPU dependencies."""
import json
from pathlib import Path
from lighthead.benchmarks.reproducibility.compare import read_trace, compare_pair


def load(path):
    return json.loads(Path(path).read_text())


def check_evidence(root, *, settings, fingerprint, bank, model, output_len,
                   warmup_len, gpu_mem, kv_bytes, require_speed, allow_incomplete=False):
    root = Path(root).resolve()
    def require(ok, reason):
        if not ok:
            raise RuntimeError('C1 MoE evidence rejected: ' + reason)
    require(load(Path(model)/'config.json').get('model_type') == 'qwen3_moe', 'model is not qwen3_moe')
    m = load(root/'manifest.json')
    args = m['args']
    require(m.get('trace') is True and m['schedule']=='http' and m['concurrency']==1, 'not C1 HTTP trace')
    require(m['settings']==settings and args['model']==str(Path(model).resolve()), 'model/settings differ')
    require(m['warmup']+m['requests']==bank, 'prompt or seed differs')
    require(args['output_len']==output_len and args['warmup_output_len']==warmup_len and args['gpu_memory_utilization']==gpu_mem and args['kv_cache_memory_bytes']==kv_bytes, 'workload/runtime parameters differ')
    names = ['stock1','stock2','audit'] + (['speed1'] if require_speed else [])
    if require_speed and not allow_incomplete:
        require(m.get('complete') is True, 'trace incomplete')
    states = {z['run']:z['returncode'] for z in m['states']}
    runs={}; counts={}
    for name in names:
        require(states.get(name)==0, name+' did not complete')
        folder=root/name
        ids=load(folder/'tokens.json')
        require(len(ids)==len(m['requests']) and all(len(x)==output_len for x in ids), name+' request/token count differs')
        tr,cov=read_trace(folder/'trace.jsonl',m['requests'],ids)
        require(cov.get('complete') is True and cov['expected']==len(ids)*output_len, name+' incomplete trace')
        if name in ('audit','speed1'):
            d=load(folder/'diagnostics.json')
            require(d['loaded']['fingerprint']==fingerprint and d['audit_bad']==0, name+' fingerprint/audit mismatch')
            # Speed counters are asynchronous; derive the exact denominator from trace.
            attempted=sum(cov['attempted_token_hist'].values())
            require(attempted==len(ids)*(output_len-1) and attempted>0 and cov['shadow_checked']==attempted and cov['shadow_bad']==0 and cov['shadow_missing']==0, name+' shadow incomplete')
            if name=='audit':
                require(d['per_shape']['1']['attempted']==attempted and d['per_shape']['1']['audited']==attempted, 'audit count mismatch')
            counts[name]=attempted
        runs[name]=(ids,tr)
    import itertools
    pair_diffs={}
    for a,b in itertools.combinations(names,2):
        ia,ta=runs[a];ib,tb=runs[b]
        stats,diffs=compare_pair(ia,ib,m['requests'],ta,tb)
        require(all(z['kind']=='hidden_diff' and z['first_hidden_diff'] is not None and z['first_hidden_diff']<=z['first_diff'] for z in diffs), a+' vs '+b+' unexplained divergence')
        pair_diffs[a+'_'+b]=len(diffs)
    # Never use this exception if the supposedly non-deterministic baseline did not diverge.
    require(pair_diffs['stock1_stock2']>0, 'Stock repeat did not demonstrate hidden-state divergence')
    return dict(kind='qwen3_moe_c1_hidden_diff', trace_root=str(root), stock_hidden_diffs=pair_diffs['stock1_stock2'], shadow_checked=counts, pair_diffs=pair_diffs)
