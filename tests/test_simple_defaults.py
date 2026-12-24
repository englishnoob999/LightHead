"""Defaults must agree between the benchmark and the public plugin."""
import os
import tempfile
import pytest
from types import SimpleNamespace as NS
from unittest.mock import patch
from lighthead.integration.defaults import resolve_dtype, serving_query_defaults, tp2_query_defaults
from lighthead.integration.runtime_compat import bf16_enabled, prepare_serving_precision
from lighthead.integration.vllm.contract import validate_config, head_model, projection_issues
from lighthead.integration.public_runtime import final_norm
from lighthead.research.serving_eval import parser, resolve_benchmark_defaults


def test_benchmark_defaults_and_ablation():
    with patch.dict(os.environ, {}, clear=True):
        p=parser(False)
        a=resolve_benchmark_defaults(p.parse_args(['--tp','2','--batch-sizes','1','64']))
        assert (a.progressive_base_bits,a.progressive_refinements)==(5,3)
        assert (a.dtype,a.linear_backend,a.waves,a.stock_repeats,a.speed_repeats)==('auto','auto',1,1,1)
        assert (a.max_m,a.head_shapes,a.tp2_query_fallback,a.tp2_query_mode)==(64,[1,64],True,'direct_fused_global')
        assert resolve_benchmark_defaults(a).tp2_query_mode=='direct_fused_global'
        for retired in ('legacy','hybrid_tiled','direct_tiled'):
            with pytest.raises(ValueError,match='TP2 query mode'):
                tp2_query_defaults(2,fallback=True,mode=retired)
        assert tp2_query_defaults(2,fallback=False,mode='legacy')==(False,None)
        with pytest.raises(ValueError,match='requires query fallback'):
            tp2_query_defaults(2,fallback=False,mode='direct_fused')
        a=resolve_benchmark_defaults(p.parse_args(['--tp','1']))
        assert not a.tp2_query_fallback and a.fixed_m and a.head_shapes==[1,2,4,8,16]
        assert not parser(False,same_state=True).parse_args([]).fixed_m
        assert not parser(True).parse_args([]).fixed_m
        for flags,expected in [(['--no-tp2-query-fallback'],(False,None)),(['--tp2-query-fallback'],(True,'direct_fused_global')),(['--tp2-query-mode','direct_fused'],(True,'direct_fused')),(['--split-int8-high-bits','8'],(False,None))]:
            a=resolve_benchmark_defaults(p.parse_args(['--tp','2',*flags]))
            assert (a.tp2_query_fallback,a.tp2_query_mode)==expected


def test_tp1_direct_fused_opt_in():
    from lighthead.integration.public_runtime import options
    with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'LIGHTHEAD_CACHE_DIR':d},clear=True):
        p=parser(False)
        assert resolve_benchmark_defaults(p.parse_args(['--tp','1'])).tp1_rescore_mode=='auto'
        assert options(1,4)['tp1_rescore_mode']=='auto'
        args=['--tp1-rescore-mode','direct_fused']
        assert resolve_benchmark_defaults(p.parse_args(args)).tp1_rescore_mode=='direct_fused'
        for forbidden in (['--tp','2'],['--lighthead-mode','strict'],['--dtype','bfloat16'],['--split-int8-high-bits','5']):
            with pytest.raises(ValueError,match='TP1 direct_fused'):
                resolve_benchmark_defaults(p.parse_args(args+forbidden))
        os.environ['LIGHTHEAD_TP1_RESCORE_MODE']='direct_fused'
        assert options(1,4)['tp1_rescore_mode']=='direct_fused'
        with pytest.raises(ValueError,match='TP1 direct_fused'):
            options(2,4)


def test_tp1_rescore_matrix_dispatch(tmp_path,monkeypatch):
    import importlib.util
    import json
    import sys
    from pathlib import Path
    script=Path(__file__).resolve().parents[1]/'scripts/benchmark_refinement.py'
    spec=importlib.util.spec_from_file_location('tp1_rescore_matrix',script)
    matrix=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(matrix)
    calls=[]
    def fake_run(args):
        calls.append(args)
        return NS(returncode=0)
    def fake_collect(folder,arm,baseline):
        return [dict(c=16,variant=arm,speed_repeats=1,token_match_vs_progressive_pct=100,
                     stock_matches_progressive=True,mean_tok_s=100,gain_vs_progressive_pct=0,fast_coverage_pct=100)]
    monkeypatch.setenv('VLLM_ENABLE_V1_MULTIPROCESSING','0')
    monkeypatch.setattr(matrix.subprocess,'run',fake_run)
    monkeypatch.setattr(matrix,'collect',fake_collect)
    monkeypatch.setattr('lighthead.integration.vllm.contract.resolve_evaluation_model',lambda model:(tmp_path,{}))
    out=tmp_path/'matrix'
    monkeypatch.setattr(sys,'argv',['benchmark_refinement.py','--model','model','--out',str(out),
        '--tp','1','--tp1-rescore-optimize','--batch-sizes','16','--assume-rn'])
    assert matrix.main()==0
    assert len(calls)==2
    assert '--tp1-rescore-mode' not in calls[0]
    assert calls[1][calls[1].index('--tp1-rescore-mode')+1]=='direct_fused'
    assert all('--fixed-m' in c and '--require-match' in c for c in calls)
    assert [r['variant'] for r in json.loads((out/'matrix.json').read_text())['runs']]==[
        'progressive','progressive_direct_fused']

    # Without the explicit setting, stop before model resolution / launching
    # any arm. The timing-only option permits the same comparison.
    monkeypatch.delenv('VLLM_ENABLE_V1_MULTIPROCESSING')
    calls.clear()
    blocked=tmp_path/'blocked'
    monkeypatch.setattr(sys,'argv',['benchmark_refinement.py','--model','model','--out',str(blocked),
        '--tp','1','--tp1-rescore-optimize','--batch-sizes','16','--assume-rn'])
    with pytest.raises(SystemExit) as exc:
        matrix.main()
    assert exc.value.code==2 and not calls and not blocked.exists()

    def mismatching_collect(folder,arm,baseline):
        rows=fake_collect(folder,arm,baseline)
        rows[0]['token_match_vs_progressive_pct']=99
        rows[0]['stock_matches_progressive']=False
        return rows
    monkeypatch.setattr(matrix,'collect',mismatching_collect)
    monkeypatch.setattr(sys,'argv',[*sys.argv,'--allow-multiprocessing'])
    assert matrix.main()==0
    assert len(calls)==2 and all('--allow-multiprocessing' in c for c in calls)
    assert all('--require-match' not in c for c in calls)
    report=json.loads((blocked/'matrix.json').read_text())
    assert report['settings']['multiprocessing_override']
    assert all(r['cross_arm_mismatch'] for r in report['runs'])


def test_serving_defaults():
    with patch.dict(os.environ, {}, clear=True):
        assert serving_query_defaults(2)==(True,'direct_fused_global')
        assert serving_query_defaults(2,diagnostic=True)==(True,'direct_fused_global')
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'LIGHTHEAD_CACHE_DIR':d}):
            from lighthead.integration.public_runtime import options
            cfg=options(2,4)
            assert cfg['serving_dynamic'] and cfg['tp2_query_mode']=='direct_fused_global'
            with patch.dict(os.environ,{'LIGHTHEAD_TP2_QUERY_MODE':'direct_fused'}):
                assert options(2,4)['tp2_query_mode']=='direct_fused'
        for seed in ('rowwise','rowwise_splitk'):
            with patch.dict(os.environ,{'LIGHTHEAD_TP2_SEED_MODE':seed}):
                assert serving_query_defaults(2,diagnostic=True)==(True,'direct_fused')
                assert serving_query_defaults(2)==(True,'direct_fused')
            a=resolve_benchmark_defaults(parser(False).parse_args(['--tp','2','--tp2-seed-mode',seed]))
            assert a.tp2_query_mode=='direct_fused'
        assert serving_query_defaults(1)==(False,None)
        assert serving_query_defaults(2,performance=False)==(False,None)
        assert serving_query_defaults(2,speculative=True)==(False,None)
        assert bf16_enabled(performance=True) and not bf16_enabled()
        os.environ['LIGHTHEAD_TP2_QUERY_FALLBACK']='0'
        os.environ['LIGHTHEAD_EXPERIMENTAL_BF16']='0'
        assert serving_query_defaults(2)==(False,None)
        assert not bf16_enabled(performance=True)


def test_native_dtype_and_unknown_model():
    c=dict(model_type='future_model',language_config=dict(vocab_size=32768,hidden_size=4096,dtype='bfloat16'))
    hf=NS(model_type=c['model_type'],to_dict=lambda:c)
    assert resolve_dtype('auto',c)=='bfloat16'
    assert resolve_dtype('half',c)=='half'
    assert resolve_dtype('auto',dict(torch_dtype='float32'))=='half'
    assert validate_config(c,performance=True)==(32768,4096)
    w=NS(dtype='bf16',shape=(32768,4096),is_contiguous=lambda:True,new_ones=lambda n:('ones',n))
    lm=NS(weight=w);lp=NS(scale=1.)
    model=NS(lm_head=lm,logits_processor=lp)
    assert head_model(NS(model=NS(language_model=model)),hf,performance=True) is model
    assert final_norm(model,hf,performance=True)==('ones',4096)
    kw=dict(shape=w.shape,vocab=32768,tp=1,model_dtype='bf16',allowed_dtypes=('bf16',),quant_methods=(),performance=True)
    assert projection_issues(model,hf,lm,lp,**kw)==[]
    w.dtype='packed_int4'
    assert any('weight dtype' in e for e in projection_issues(model,hf,lm,lp,**kw))


def test_bf16_precision_opt_out():
    matmul=NS(allow_bf16_reduced_precision_reduction=True)
    torch=NS(bfloat16='bf16',backends=NS(cuda=NS(matmul=matmul)))
    with patch.dict(os.environ,{'LIGHTHEAD_PRESERVE_MATMUL_PRECISION':'1'},clear=True):
        prepare_serving_precision(torch,'bf16',performance=True)
        assert matmul.allow_bf16_reduced_precision_reduction
        del os.environ['LIGHTHEAD_PRESERVE_MATMUL_PRECISION']
        prepare_serving_precision(torch,'bf16',performance=True)
        assert not matmul.allow_bf16_reduced_precision_reduction
