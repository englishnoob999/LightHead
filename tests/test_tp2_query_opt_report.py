"""CPU-only comparison-report regression, including union-free metrics."""
import csv
import importlib.util
import json
from pathlib import Path


spec=importlib.util.spec_from_file_location('benchmark_refinement',Path(__file__).resolve().parents[1]/'scripts'/'benchmark_refinement.py')
matrix=importlib.util.module_from_spec(spec);spec.loader.exec_module(matrix)


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))


def arm(root,direct,seed_mode='native',speed=140,query_mode='direct_fused'):
    jobs=[dict(c=2,mode=mode,repeat=1,path=f'c2/{mode}1') for mode in ('stock','speed')]
    write(root/'manifest.json',dict(complete=True,jobs=jobs))
    with (root/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['c','repeat','status','diagnostic_status'])
        w.writeheader();w.writerow(dict(c=2,repeat=1,status='MATCH',diagnostic_status='MATCH_NO_STOCK_REPEAT'))
    write(root/'c2'/'workload.json',dict(prompts=[[1,2]],seed=1))
    for j in jobs:
        d=root/j['path']
        write(d/'tokens.json',[[4,5],[6,7]])
        write(d/'result.json',dict(tok_s=120 if j['mode']=='stock' else speed,
                                  qualified_ms=[2],compact_fast_tokens=4,attempted_tokens=4,tokens=4,
                                  **(dict(tp2_query_mode=query_mode,tp2_seed_mode=seed_mode,primary_rows=0,sparse_rescue_rows=4,
                                          dense_fallback_rows=0,full_stock_rows=0) if direct else {})))
        if j['mode']=='speed':
            z=dict(union_sum=0 if direct else 72,local_steps=2)
            if direct:z.update(rank_local_fused_rows=3,rank_local_tiled_rows=1,
                               rank_local_head_rows=4,rank_local_terminal_candidates=8,
                               rank_local_terminal_valid_rows=4)
            write(d/'diagnostics.json',[dict(shapes={'2':z}),dict(shapes={'2':z})])


def test_direct_no_union_metrics(tmp_path):
    base=tmp_path/'base';direct=tmp_path/'direct'
    arm(base,False);arm(direct,True)
    refs={}
    a=matrix.collect(base,'progressive',refs)[0]
    b=matrix.collect(direct,'progressive_query_direct_fused',refs)[0]
    assert a['mean_packed_union']==36
    assert b['mean_packed_union'] is None
    assert b['mean_terminal_nonseed']==2
    assert b['rank_local_fused_pct']==75
    assert b['rank_local_fused_rows']==6
    assert b['rank_local_tiled_rows']==2
    assert b['primary_rows']==0 and b['sparse_rescue_rows']==4
    assert b['token_match_vs_progressive_pct']==100


def test_seed_gain_uses_like_for_like_query_mode(tmp_path):
    base=tmp_path/'base';native=tmp_path/'native';split=tmp_path/'split'
    arm(base,False,speed=125);arm(native,True,speed=150)
    arm(split,True,seed_mode='rowwise_splitk',speed=165)
    refs={}
    matrix.collect(base,'progressive',refs)
    a=matrix.collect(native,'progressive_query_direct_fused',refs)[0]
    b=matrix.collect(split,'progressive_query_direct_fused_seed_rowwise_splitk',refs)[0]
    assert a['gain_vs_native_seed_pct']==0
    assert abs(b['gain_vs_native_seed_pct']-10)<1e-9
    assert b['tp2_seed_mode']=='rowwise_splitk'
    assert abs(b['gain_vs_progressive_pct']-32)<1e-9


def test_global_comparison(tmp_path):
    base=tmp_path/'base';local=tmp_path/'local';shared=tmp_path/'global'
    arm(base,False,speed=125);arm(local,True,speed=150)
    arm(shared,True,speed=180,query_mode='direct_fused_global')
    refs={}
    matrix.collect(base,'progressive',refs)
    matrix.collect(local,'progressive_query_direct_fused',refs)
    z=matrix.collect(shared,'progressive_query_direct_fused_global',refs)[0]
    assert z['mean_packed_union'] is None
    assert abs(z['gain_vs_direct_fused_pct']-20)<1e-9
