"""Compare explicit final presets with actual USE_LIGHTHEAD=1 serving startup.

Untimed short HTTP probes. Validate both ranks' configuration, qualification,
and replay evidence. This is a deployment-parity check, not a new throughput
comparison or a proof of sampled-token equality.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
import sys

from lighthead.integration.defaults import MEASURED_ROUTE_ENV
from lighthead.research import server_benchmark as bench, server_matrix as matrix
from lighthead.utils.common import write


def presets(log,tp):
    by_rank={}
    decoder=json.JSONDecoder()
    for match in re.finditer(r'\[LightHead\] serving preset rank=(\d+) ',log):
        rank=int(match[1])
        try:row,_=decoder.raw_decode(log[match.end():])
        except ValueError as exc:raise ValueError(f'invalid serving configuration rank={rank}') from exc
        if rank in by_rank and by_rank[rank]!=row:
            raise ValueError(f'conflicting serving configurations rank={rank}')
        by_rank[rank]=row
    if set(by_rank)!=set(range(tp)):raise ValueError('missing serving preset configuration on one or more ranks')
    return by_rank


def snapshot(a,case,log):
    """Fail closed on missing flags, qualification, or live dispatch."""
    p=presets(log,case.tp)
    flags=set(matrix.final_flags(case))
    expected={flag:flag in flags for flag in MEASURED_ROUTE_ENV}
    for rank,row in p.items():
        if (row.get('tp')!=case.tp or row.get('variant')!=f'progressive_int{case.bits}'
                or row.get('optimizations')!=expected or row.get('mtp_target')!=case.mtp
                or row.get('flashinfer_sampler') is not False
                or row.get('mode')!='performance'):
            raise ValueError(f'rank {rank}: effective optimization preset differs: {row}')
        if '--bf16-stock-precision' in flags and not row.get('bf16_stock_precision_active'):
            raise ValueError(f'rank {rank}: BF16 Stock precision qualification policy not active')
        if not row.get('shapes'):
            raise ValueError(f'rank {rank}: no configured graph shapes')
        if case.decoding=='plain':
            if row.get('speculative_method') is not None:
                raise ValueError('unexpected speculative serving configuration')
            if case.tp==2 and (row.get('query_mode')!='direct_fused_global' or not row.get('device_fallback')):
                raise ValueError('ordinary TP2 global/device setting not selected')
        else:
            if (row.get('speculative_method') is None or row.get('draft')!=bool(case.draft)
                or row.get('target_sampling')!='stochastic' or row.get('target_k')!=20
                or row.get('sparse_union')!=a.spec_sparse_union):
                raise ValueError(f'rank {rank}: speculative settings differ')
            if case.tp==2 and (not row.get('spec_device_fallback') or not row.get('spec_global_cutoff')
                    or (case.draft and row.get('draft_mode')!='native')):
                raise ValueError('spec TP2 global/device/draft setting not selected')
    evidence={}
    if case.decoding=='plain':
        evidence['ready_shapes']=bench.ready_shapes(log,case.tp)
        if not evidence['ready_shapes']:raise ValueError('no ordinary qualified shapes')
        if '--tp1-radix-cutoff' in flags and 'TP1 Triton radix cutoff qualified' not in log:
            raise ValueError('radix cutoff did not qualify')
        if case.tp==1 and 'TP1 ordinary preset replay M=' not in log:
            raise ValueError('ordinary TP1 live replay not observed')
        if '--tp2-dense-topk-triton' in flags and bench.dense_topk_ranks(log)!=set(range(case.tp)):
            raise ValueError('dense Top-k did not qualify on both ranks')
        if '--tp2-explicit-dense-lt' in flags:
            qual={}
            for rank,m,shapes in re.findall(r'TP2 explicit dense local rank=(\d+) M=(\d+) lt=\[([^\]]*)\]',log):
                qual[f'{rank}:{m}']=sorted(map(int,filter(str.strip,shapes.split(','))))
            if any(not any(k.startswith(f'{rank}:') and v for k,v in qual.items()) for rank in range(case.tp)):
                raise ValueError('explicit dense Lt did not qualify on every rank')
            evidence['explicit_lt_shapes']=qual
    else:
        spec=bench.speculative_evidence(log,case.tp)
        if not spec['target_replay'] or not spec['target_shapes']:
            raise ValueError('speculative target qualification/replay not observed')
        if case.draft and (not spec['draft_shapes'] or not spec['draft_replay']):
            raise ValueError('expected accelerated EAGLE3 draft replay not observed')
        evidence.update({k:spec[k] for k in ('target_shapes','draft_shapes','target_replay','draft_replay','status')})
        if case.draft:
            # Compare qualified modes, not incidental actual M encountered by
            # a different token trajectory. A Native compact startup marker
            # requires observed Native compact replay.
            native_ready=spec.get('draft_native_compact_ready_shapes',[])
            native_replay=bool(spec.get('draft_native_compact_replay_shapes'))
            if native_ready and not native_replay:
                raise ValueError('qualified mapped Native compact draft did not replay')
            evidence.update(draft_native_compact_ready_shapes=native_ready,
                            draft_native_compact_replay=native_replay,
                            draft_certified_replay=bool(spec.get('draft_certified_replay_shapes')))
            if 'draft_selected_route' in spec:evidence['draft_selected_route']=spec['draft_selected_route']
        if case.tp==2:
            evidence['global_cutoff_shapes']=spec.get('global_cutoff_shapes',[])
            if case.mtp:
                modes=spec.get('mtp_verifier_modes_by_rank',{})
                if not modes.get('0') or modes.get('0')!=modes.get('1'):
                    raise ValueError('MTP compact/recovery verifier modes absent or disagree between ranks')
                evidence['mtp_verifier_modes']=modes['0']
    if case.tp==2:
        device=bench.device_fallback_evidence(log) if case.decoding=='plain' else bench.spec_device_evidence(log)
        if not device['ready_shapes'] or not device['replay']:
            raise ValueError('device-only qualification/replay not observed')
        evidence['device_ready_shapes']=device['ready_shapes']
    return dict(presets=p,evidence=evidence)


def compare(explicit,default):
    if explicit!=default:
        raise ValueError('default differs from explicit configuration or qualified/replayed routes')
    return True


def run_case(a,case,folder):
    args=bench.parser().parse_args(matrix.command(a,case,folder)[2:])
    bench.validate(args);metadata=bench.checkpoint_metadata(args)
    results={}
    for name,auto in (('explicit',False),('default',True)):
        arm=copy.copy(args);arm.runtime_defaults=auto;arm.verify_preset=True
        out=folder/name;out.mkdir()
        log=out/'server.log'
        with bench.server(arm,'lighthead',log):
            for c in a.concurrency:
                # Run real short HTTP requests at each C; do not time/compare
                # these probes or inject sampler/coverage instrumentation.
                bench.run_client(arm,c,out/f'c{c}.log',witness=True)
        results[name]=snapshot(arm,case,log.read_text(errors='replace'))
        write(out/'observed.json',results[name])
    compare(results['explicit'],results['default'])
    return dict(passed=True,platform=args.platform,devices=args.devices,kv_cache_gib=args.kv_cache_gib,
                gpu_memory_utilization=args.gpu_memory_utilization,checkpoint=metadata,results=results)


def main(argv=None):
    parser=matrix.parser()
    parser.description=__doc__
    parser.set_defaults(final_qwen=True,out=Path('runs/verify_serving_defaults'))
    a=parser.parse_args(argv)
    matrix.validate(a)
    cases=matrix.cases(a)
    if a.dry_run:
        for c in cases:print(c.key, matrix.final_flags(c), 'vs public defaults')
        return 0
    root=a.out.resolve();root.mkdir(parents=True,exist_ok=True)
    records={}
    for i,case in enumerate(cases,1):
        parent=root/case.key;parent.mkdir(exist_ok=True)
        n=1
        while (parent/f'attempt-{n:03d}').exists():n+=1
        folder=parent/f'attempt-{n:03d}';folder.mkdir()
        print(f'[preset {i}/{len(cases)}] {case.key}',flush=True)
        try:
            record=run_case(a,case,folder)
        except (OSError,ValueError,RuntimeError,TimeoutError) as exc:
            record=dict(passed=False,error=str(exc))
        record['path']=str(folder)
        records[case.key]=record
        write(folder/'result.json',record);write(root/'preset_results.json',records)
        print('PASS' if record['passed'] else f'FAIL: {record["error"]}',flush=True)
    count=sum(r['passed'] for r in records.values())
    print(f'[preset] PASS {count}/{len(cases)}; {root/"preset_results.json"}',flush=True)
    return 0 if count==len(cases) else 1
