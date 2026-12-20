"""TP1 bounded rescue route, row accounting, and pruned bound replay."""
import pytest
from lighthead.research.fallback_report import fallback_report,tp1_row_counts
from lighthead.integration.vllm.profiling import ProfileSamples
from lighthead.research.tp1_profile_report import validate_profile


def test_query_accounting():
    counts={'lighthead_runtime_m32_attempted':8,
            'lighthead_runtime_m32_route0':5,
            'lighthead_runtime_m32_route5':2,
            'lighthead_runtime_m32_query_dense_rows':5,
            'lighthead_runtime_m32_route2':1}
    row=tp1_row_counts(counts,32)
    assert row['compact_fast_tokens']==219 and row['query_saved_rows']==59
    s,shapes=fallback_report(dict(counts=counts),1,[32],256,256,219)
    assert s['fallback_accounting_complete']
    assert (s['dense_fallback_rows'],s['full_stock_rows'],s['query_rescue_steps'],s['query_saved_rows'])==(5,32,2,59)
    assert s['dense_head_pct_of_attempted']==pytest.approx(100*37/256)
    counts['lighthead_runtime_m32_query_dense_rows']=9
    s,_=fallback_report(dict(counts=counts),1,[32],256,256,215)
    assert not s['fallback_accounting_complete']


def test_profile_mixed_route():
    p=ProfileSamples()
    for n in (1,4):
        p.add(20,32,'query_dense_rescue',dict(graph_gpu=80,runner_gpu=90,query_dense_rows_count=n))
    p.add(20,32,'fast',dict(graph_gpu=40,runner_gpu=50))
    validate_profile(p.summary(),'speed',60,55)
    with pytest.raises(RuntimeError,match='counter disagreement'):
        validate_profile(p.summary(),'speed',60,60)


def cuda():
    torch=pytest.importorskip('torch')
    pytest.importorskip('triton')
    if not torch.cuda.is_available():pytest.skip('requires CUDA')
    return torch


def capture(torch,fn):
    side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):fn()
    torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):fn()
    return g


def test_query_planner_and_scatter_replay():
    torch=cuda()
    from lighthead.sampling.kernels import plan_query_rescue,scatter_query_tokens
    m,q=16,4;device='cuda'
    reasons=torch.zeros(m,device=device,dtype=torch.int32)
    real=torch.full((),m,device=device,dtype=torch.int32)
    ids=torch.zeros(q,device=device,dtype=torch.int64)
    count=torch.zeros((),device=device,dtype=torch.int32)
    head=torch.ones((),device=device,dtype=torch.bool)
    flag=torch.zeros_like(head);candidate=torch.zeros_like(head)
    tokens=torch.arange(q,device=device,dtype=torch.int64)+100
    out=torch.zeros(m,device=device,dtype=torch.int64)
    def run():
        out.fill_(-1)
        plan_query_rescue[(1,)](reasons,head,ids,count,flag,candidate,m,q,m,real,num_warps=1)
        scatter_query_tokens[(1,)](ids,count,tokens,out,q,q,num_warps=1)
    g=capture(torch,run)
    for actual,rows,malformed,ok,expected,old in (
            (16,[2,7],[],True,[2,7],False),
            (16,[1,3,5,9],[],True,[1,3,5,9],False),
            (16,[1,3,5,9,11],[],True,[],True),
            (8,[1,9,10,11,12,13],[],True,[1],False),
            (16,[2],[1],True,[],False),
            (16,[2],[],False,[],False),
            (1,[0],[],True,[],True),
            (16,[],[],True,[],False)):
        real.fill_(actual);reasons.zero_();head.fill_(ok)
        if rows:reasons[rows]=1
        if malformed:reasons[malformed]=4
        g.replay()
        assert bool(flag.item())==bool(expected) and bool(candidate.item())==old
        assert count.item()==len(expected)
        assert ids[:len(expected)].tolist()==expected
        want=[-1]*m
        for i,r in enumerate(expected):want[r]=100+i
        assert out.tolist()==want


@pytest.mark.parametrize('dynamic',[False,True])
def test_native_query_rng_and_tokens(dynamic):
    torch=cuda()
    pytest.importorskip('vllm')
    from lighthead.sampling.sampler import BatchSampler
    from lighthead.integration.graph_runtime.conditional import capture_if
    if not hasattr(torch.cuda.CUDAGraph(),'begin_capture_to_if_node'):pytest.skip('conditional graphs unavailable')
    m,n,q=16,1024,4;dev='cuda'
    # Distinct logits avoid dependence on sort tie ordering across shapes.
    values=(torch.arange(n,device=dev,dtype=torch.float32)*.01-4).repeat(m,1)
    values=values.roll(11,1)
    sam=BatchSampler(m,n,32,values.device,20,.95,.6,dynamic=dynamic,dtype=torch.float16)
    sam.enable_query_rescue(q,torch.float16)
    assert sam.rescue.filtered.data_ptr()==sam.filtered.data_ptr()
    sam.seeds.copy_(torch.arange(m,device=dev,dtype=torch.int64)+81)
    sam.pos.copy_(torch.arange(m,device=dev,dtype=torch.int64)+5)
    if dynamic:
        sam.K.copy_(torch.arange(m,device=dev,dtype=torch.int32)+10)
        sam.temperature.copy_(torch.linspace(.5,.8,m,device=dev))
        sam.P.copy_(torch.linspace(.8,.99,m,device=dev))
    sam.native(values);expected=sam.token.clone()
    head=torch.ones((),device=dev,dtype=torch.bool)
    reason=torch.zeros(m,device=dev,dtype=torch.int32)
    def run(if_body):
        sam.reason.copy_(reason);sam.token.fill_(-1);sam.route.zero_()
        flag=sam.plan_query_rescue(head)
        if_body(flag,lambda:sam.query_native(values,lambda x:x))
    side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):run(lambda pred,body:body())
    torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):run(lambda pred,body:capture_if(g,pred,body))
    for selected in ([3,7,12],[1],[],[1,3,8,14],[0,1,2,3,4],[]):
        reason.zero_()
        if selected:reason[selected]=1
        g.replay();want=torch.full_like(expected,-1)
        if 0<len(selected)<=q:want[selected]=expected[selected]
        assert torch.equal(sam.token,want)
        assert sam.route.item()==(5 if 0<len(selected)<=q else 0)


def test_pruned_screen_matches_dense_with_stale_bounds():
    torch=cuda()
    from lighthead.bounds.screening.kernels import initial_emit,validate_mask
    m,n=4,256;dev='cuda'
    y=torch.arange(n,device=dev,dtype=torch.float16).repeat(m,1)
    z=torch.zeros(n,device=dev);r=torch.zeros((n,1),device=dev)
    hn=torch.ones(m,device=dev);an=torch.zeros((m,1),device=dev)
    sm=torch.zeros((m,n),device=dev,dtype=torch.bool);sm[:,0]=True
    t=torch.full((m,),200.,device=dev);real=torch.full((),m,device=dev,dtype=torch.int32)
    def build(prune):
        zl=torch.full((m,n),float('nan'),device=dev);zh=zl.clone();lo=zl.clone();hi=zl.clone()
        mask=torch.ones_like(sm);ids=torch.empty((m,n),device=dev,dtype=torch.int32)
        ct=torch.zeros(m,device=dev,dtype=torch.int32);kept=torch.zeros_like(ct)
        bad=torch.zeros(1,device=dev,dtype=torch.int32)
        def step():
            ct.zero_();kept.zero_();bad.zero_()
            # Stale bounds from previous requests must never be loaded for pruned lanes.
            lo.fill_(float('nan'));hi.fill_(float('nan'));mask.fill_(True)
            initial_emit[(4,m)](y,z,z,r,an,hn,zl,zh,lo,hi,sm,t,ids,ct,bad,n,1,1,0.,64,False,False,mask,prune,ActualM=real,num_warps=4,enable_fp_fusion=False)
            validate_mask[(1,m)](lo,hi,sm,t,mask,kept,bad,n,256,False,prune,ActualM=real,num_warps=4)
        return capture(torch,step),mask,ct,kept,bad
    full=build(False);pruned=build(True)
    for actual,threshold in ((4,220),(2,60),(4,230),(1,190),(4,200)):
        real.fill_(actual);t.fill_(threshold)
        full[0].replay();pruned[0].replay()
        for i in (1,2,3):assert torch.equal(full[i][:actual],pruned[i][:actual])
        assert full[4].item()==pruned[4].item()==0
