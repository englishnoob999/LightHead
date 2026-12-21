"""GPU regressions for the TP1 direct rescore kernels and route."""
from types import SimpleNamespace

import pytest

torch=pytest.importorskip('torch')
if not torch.cuda.is_available():
    pytest.skip('requires CUDA',allow_module_level=True)
pytest.importorskip('triton')

from lighthead.native.lt_backend.direct_rescore import execute_direct


def fixture(device='cuda',cap=24):
    m,n,d,seed_count=4,64,32,4
    x=torch.ones(m,d,device=device,dtype=torch.float16)
    x[2].neg_()
    w=(torch.arange(n,device=device)//2).to(torch.float16)[:,None].expand(n,d).contiguous()
    seed=torch.arange(4,device=device,dtype=torch.int64).expand(m,-1).contiguous()
    terminal=torch.zeros(m,n,device=device,dtype=torch.int32)
    counts=torch.tensor([0,1,8,13],device=device,dtype=torch.int32)
    mask=torch.zeros(m,n,device=device,dtype=torch.bool)
    mask[:,:4]=True
    for row,count in enumerate(counts.tolist()):
        terminal[row,:count]=torch.arange(4,4+count,device=device,dtype=torch.int32)
        mask[row,4:4+count]=True
    logits=torch.nn.functional.linear(x,w)
    state=dict(seed=seed,seed_values=logits.gather(1,seed).float(),
               terminal_ids=terminal,terminal=counts,mask=mask)
    path=SimpleNamespace(x=x,head=SimpleNamespace(w=w,n=n),capmax=cap,seed_count=seed_count,
        _keys={cap:torch.full((m,cap),n,device=device,dtype=torch.int32)},
        _values={cap:torch.full((m,cap),-torch.inf,device=device,dtype=torch.float16)},
        route=torch.zeros((),device=device,dtype=torch.int32),
        used_capacity=torch.zeros(m,device=device,dtype=torch.int32),
        force=torch.zeros((),device=device,dtype=torch.bool),
        enabled=torch.ones(1,device=device,dtype=torch.bool),active_m=None)
    bad=torch.zeros(1,device=device,dtype=torch.int32)
    return path,state,bad,logits


def eager(flag,body):
    if bool(flag.item()):
        body()


def check_output(path,state,logits,active=4):
    keys=path._keys[path.capmax]
    values=path._values[path.capmax]
    n=path.head.n
    for row in range(active):
        expected=state['mask'][row].nonzero().flatten()
        valid=keys[row]<n
        actual=keys[row,valid].long()
        assert torch.equal(actual.sort().values,expected)
        assert torch.equal(values[row,valid],logits[row,actual])
        assert bool((values[row,~valid]==-torch.inf).all())
    assert bool((keys[active:]==n).all())


def test_complete_candidate_lists_and_cutoff_ties():
    path,state,bad,logits=fixture()
    execute_direct(path,state,bad,eager)
    assert path.route.item()==1 and bad.item()==0 and path.packed_count.item()==17
    assert path.used_capacity[0].item()==path.capmax
    check_output(path,state,logits)


@pytest.mark.parametrize('failure',['force','overflow','invalid_id','mask_mismatch','upstream_bad','disabled'])
def test_direct_fused_rejects_invalid_attempts(failure):
    path,state,bad,_=fixture(cap=12 if failure=='overflow' else 24)
    if failure=='force':path.force.fill_(True)
    if failure=='invalid_id':state['terminal_ids'][1,0]=-1
    if failure=='mask_mismatch':state['mask'][1,4]=False
    if failure=='upstream_bad':bad.fill_(1)
    if failure=='disabled':path.enabled.fill_(False)
    execute_direct(path,state,bad,eager)
    assert path.route.item()==0 and path.used_capacity[0].item()==0


def test_padding_ignores_invalid_dummy_rows():
    path,state,bad,logits=fixture()
    path.active_m=torch.tensor(2,device=path.x.device,dtype=torch.int32)
    state['terminal'][2:]=-1
    execute_direct(path,state,bad,eager)
    assert path.route.item()==1 and bad.item()==0 and path.packed_count.item()==5
    check_output(path,state,logits,2)


def test_conditional_graph_replay_and_force():
    graph=torch.cuda.CUDAGraph()
    if not hasattr(graph,'begin_capture_to_if_node'):
        pytest.skip('conditional CUDA graphs unavailable')
    from lighthead.integration.graph_runtime.conditional import capture_if
    path,state,bad,logits=fixture()
    side=torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        execute_direct(path,state,bad,lambda flag,body:body())
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        bad.zero_()
        execute_direct(path,state,bad,lambda flag,body:capture_if(graph,flag,body))
    graph.replay()
    assert path.route.item()==1
    check_output(path,state,logits)
    path.force.fill_(True)
    graph.replay()
    assert path.route.item()==0
    path.force.zero_()
    graph.replay()
    assert path.route.item()==1
    check_output(path,state,logits)
