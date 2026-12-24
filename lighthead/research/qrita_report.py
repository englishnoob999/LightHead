"""Three-arm throughput report. Qrita is not an equality reference."""
import math
import statistics
from lighthead.utils.common import read, csvwrite


def report_qrita(root,dst,manifest):
    rows=[]
    marker_absent=False
    for c in sorted({j['c'] for j in manifest['jobs']}):
        means={};counts={};baseline=None;expected_tokens=None
        for mode in ('stock','qrita','speed'):
            values=[]
            jobs=[j for j in manifest['jobs'] if j['c']==c and j['mode']==mode]
            if not jobs:raise ValueError(f'C={c}: missing {mode} runs')
            for job in jobs:
                folder=root/job['path'];z=read(folder/'result.json');cfg=read(folder/'config.json')
                if baseline is None:baseline=cfg['settings'];expected_tokens=z['tokens']
                if cfg['settings']!=baseline or z['tokens']!=expected_tokens or not expected_tokens or z['mode']!=mode or not z.get('complete') or z.get('diagnostic_only') or z.get('profile') or not math.isfinite(z['tok_s']) or z['tok_s']<=0:
                    raise ValueError('invalid or incomparable timed result')
                if mode=='qrita':
                    evidence=read(folder/'qrita_evidence.json')
                    marker_absent |= evidence.get('qrita_source_marker') is False
                    if z.get('qrita_dispatch_confirmed') is not True or evidence.get('confirmed') is not True or evidence.get('restored_before_timing') is not True or not evidence.get('dispatches'):
                        raise ValueError('missing Qrita dispatch evidence')
                values.append(z['tok_s'])
            means[mode]=statistics.mean(values);counts[mode]=len(values)
        s,q,h=(means[m] for m in ('stock','qrita','speed'))
        rows.append(dict(c=c,pytorch_tok_s=s,qrita_tok_s=q,lighthead_tok_s=h,
                         qrita_vs_pytorch_pct=100*(q/s-1),lighthead_vs_qrita_pct=100*(h/q-1),lighthead_vs_pytorch_pct=100*(h/s-1),
                         pytorch_repeats=counts['stock'],qrita_repeats=counts['qrita'],lighthead_repeats=counts['speed']))
    csvwrite(dst/'qrita_comparison.csv',rows)
    if marker_absent:
        print('[benchmark] Qrita columns refer to witnessed installed native Triton; Qrita attribution is absent in at least one source.',flush=True)
    print('\nC   vLLM w/o Qrita tok/s   vLLM w/ Qrita tok/s   LightHead tok/s    Gain vs Qrita   Gain w/o Qrita (mean of repeats)',flush=True)
    for r in rows:
        print(f"{r['c']:2d}  {r['pytorch_tok_s']:21.2f}  {r['qrita_tok_s']:20.2f}  {r['lighthead_tok_s']:15.2f}  {r['lighthead_vs_qrita_pct']:+14.2f}%  {r['lighthead_vs_pytorch_pct']:+15.2f}%",flush=True)
    return rows
