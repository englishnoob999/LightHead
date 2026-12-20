import json
import math
import pytest

from lighthead.integration.vllm.profiling import ProfileSamples, distribution
from lighthead.research.tp1_profile_report import validate_profile, shape_rows, summary_rows, collect


def sample_data():
    x=ProfileSamples()
    x.add(17,24,'fast',dict(runner_gpu=60,graph_gpu=50,packed_union_count=100))
    x.add(17,24,'fast',dict(runner_gpu=40,graph_gpu=30,packed_union_count=120))
    x.add(32,32,'stock_split_tie',dict(runner_gpu=200,graph_gpu=180,dense_recompute_gpu=100))
    x.add(2,2,'compact_sampler_rescue',dict(runner_gpu=100,graph_gpu=80,candidate_rescue_gpu=30))
    x.add(5,0,'bypass_policy_m0',dict(runner_gpu=20,stock_runner_gpu=20,stock_head_gpu=10,stock_head_calls_count=1))
    return x


def test_geometry_routes_and_weighted_summary():
    x=sample_data()
    groups=x.summary()
    validate_profile(groups,'speed',68,34)
    kw=dict(c=32,mode='speed',path='c32/speed1')
    rows=shape_rows(groups,**kw)
    row=next(r for r in rows if r['route']=='fast')
    assert (row['m'],row['capture_m'],row['actual_rows'],row['padding_rows'])==(17,24,34,14)
    assert row['runner_gpu_us']==50
    assert row['runner_gpu_p95_us']==60
    assert row['packed_union_count']==110
    summary=summary_rows(groups,**kw)[0]
    assert summary['route']=='all_observed'
    assert summary['samples']==5 and summary['actual_rows']==73
    assert summary['runner_gpu_us']==84
    assert summary['runner_total_gpu_us']==420
    assert summary['runner_gpu_us_per_actual_row']==pytest.approx(420/73)
    assert summary['graph_gpu_us']==85
    assert summary['graph_gpu_us_samples']==4
    assert summary['dense_recompute_gpu_us']==100
    assert summary['dense_recompute_gpu_us_samples']==1
    assert summary['runner_gpu_p95_us'] is None
    assert summary['padding_rows']==14
    x.reset()
    assert x.summary()==[]


def test_validation_rejects_incomplete_or_miscounted_profile():
    groups=sample_data().summary()
    with pytest.raises(RuntimeError,match='counter disagreement'):
        validate_profile(groups,'speed',68,36)
    with pytest.raises(RuntimeError,match='missing'):
        validate_profile([],'speed',0,0)
    with pytest.raises(RuntimeError,match='unexpected captured route'):
        validate_profile(groups,'stock',0,0)
    with pytest.raises(ValueError):
        ProfileSamples().add(25,24,'fast',{})
    with pytest.raises(RuntimeError,match='invalid TP1 profile measurement'):
        ProfileSamples().add(1,1,'fast',{'runner_gpu':math.nan})


def test_stock_and_collect(tmp_path):
    x=ProfileSamples()
    x.add(2,0,'stock',dict(runner_gpu=120,stock_runner_gpu=120,stock_head_gpu=90,
                          stock_head_calls_count=1,stock_sampler_gpu=20,stock_sampler_calls_count=1))
    x.add(0,0,'stock_non_decode',dict(runner_gpu=5,stock_runner_gpu=5,stock_head_calls_count=0))
    validate_profile(x.summary(),'stock',0,0)
    p=tmp_path/'c2'/'stock1';p.mkdir(parents=True)
    def write(path,obj):path.write_text(json.dumps(obj))
    write(tmp_path/'manifest.json',dict(profile=True,jobs=[dict(c=2,mode='stock',repeat=1,path='c2/stock1')]))
    write(p/'diagnostics.json',dict(loaded=dict(lighthead_runtime=dict(profile=x.summary()))))
    write(p/'result.json',dict(attempted_tokens=0,compact_fast_tokens=0))
    detail,summary=collect(tmp_path)
    assert len(detail)==2
    assert summary[0]['stock_head_gpu_us']==90
    assert summary[0]['stock_head_gpu_us_samples']==1
    assert summary[0]['runner_total_gpu_us']==125
    x.reset()
    x.add(1,0,'stock',dict(runner_gpu=10,stock_runner_gpu=10,stock_head_calls_count=0))
    with pytest.raises(RuntimeError,match='no projection calls'):
        validate_profile(x.summary(),'stock',0,0)


def test_stock_profile_hooks_cuda():
    torch=pytest.importorskip('torch')
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from types import SimpleNamespace
    from lighthead.integration.vllm.profiling import install_stock_hooks,profile_stock
    class Model:
        def compute_sample_logits(self,x):return x*2
    class Sampler:
        def sample(self,x):return x+1
    runner=SimpleNamespace(model_state=Model(),sampler=Sampler())
    state=dict(profile_samples=ProfileSamples())
    install_stock_hooks(state,runner)
    x=torch.ones(16,device='cuda')
    out=profile_stock(state,1,1,'stock',lambda:runner.sampler.sample(runner.model_state.compute_sample_logits(x)))
    assert torch.equal(out,torch.full_like(x,3))
    rows=state['profile_samples'].summary()
    validate_profile(rows,'stock',0,0)
    assert rows[0]['metrics']['stock_sampler_calls_count']['mean']==1


def test_root_events_across_conditional_graph_replay():
    torch=pytest.importorskip('torch')
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from types import SimpleNamespace
    from lighthead.integration.vllm.profiling import GraphProfile,INTERVALS,ROUTES
    from lighthead.integration.graph_runtime.conditional import capture_if
    graph=torch.cuda.CUDAGraph()
    if not hasattr(graph,'begin_capture_to_if_node'):pytest.skip('conditional CUDA graphs unavailable')
    timer=GraphProfile()
    predicate=torch.zeros((),device='cuda',dtype=torch.bool)
    route=torch.zeros((),device='cuda',dtype=torch.int32)
    x=torch.zeros(64,device='cuda')
    ct=torch.tensor([4,7,99,99],device='cuda',dtype=torch.int32)
    path=SimpleNamespace(sampler=SimpleNamespace(route=route),used_capacity=ct,
                         packed_count=ct[:1],state={k:ct for k in ('initial','terminal','counts')})
    marks=list(dict.fromkeys(mark for _,a,b in INTERVALS for mark in (a,b)))
    def head(if_body):
        for mark in marks:
            if mark=='graph_start':
                timer.mark(mark);route.zero_()
            elif mark=='dense_head_end':
                def fallback():
                    x.add_(1);route.fill_(3)
                if_body(predicate,fallback);timer.mark(mark)
            else:timer.mark(mark)
    side=torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):head(lambda _,body:body())
    torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        head(lambda pred,body:capture_if(graph,pred,body))
    for flag,expected in ((False,'fast'),(True,'stock_head_reject'),(False,'fast')):
        timer.begin();predicate.fill_(flag);timer.staged();graph.replay()
        actual,values=timer.finish(path,2)
        assert actual==expected
        assert all(v>=0 and math.isfinite(v) for v in values.values())
        assert values['candidate_initial_max_count']==7
        assert values['candidate_terminal_mean_count']==5.5
