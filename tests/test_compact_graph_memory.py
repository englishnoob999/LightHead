"""Policy and CUDA conditional replay regression for compact TP1 storage."""
import pytest
from lighthead.native.lt_backend.workspace import resolve_graph_memory


def test_graph_memory_policy():
    assert resolve_graph_memory(None,1,'performance')=='compact'
    assert resolve_graph_memory(None,1,'strict')=='legacy'
    assert resolve_graph_memory(None,2,'performance')=='legacy'
    assert resolve_graph_memory(None,1,'performance',speculative=True)=='legacy'
    assert resolve_graph_memory('legacy',1,'performance')=='legacy'
    assert resolve_graph_memory('compact',1,'strict')=='compact' # explicit audit
    with pytest.raises(ValueError):resolve_graph_memory('compact',2,'performance')
    with pytest.raises(ValueError):resolve_graph_memory('compact',1,'performance',speculative=True)
    with pytest.raises(ValueError):resolve_graph_memory('bad',1,'performance')


def cuda():
    torch=pytest.importorskip('torch')
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    return torch


def test_dense_scratch_is_disjoint_with_contiguous_shape_views():
    torch=cuda()
    from lighthead.native.lt_backend.workspace import SharedWorkspace
    w=torch.empty((1024,64),device='cuda',dtype=torch.float16)
    old=SharedWorkspace(w,8,64,0)
    arena=SharedWorkspace(w,8,64,0,dense_scratch=True)
    assert old.dense_view('logits',1,1024) is None
    views=[arena.dense_view(name,3,1024) for name in ('logits','filtered','seed_mask','mask')]
    assert len({v.data_ptr() for v in views})==4
    for name,v in zip(('logits','filtered','seed_mask','mask'),views):
        assert v.shape==(3,1024) and v.is_contiguous() and v.stride()==(1024,1)
        assert v.data_ptr()==arena.dense_view(name,8,1024).data_ptr()
    assert arena.bytes-old.bytes==8*1024*(2+4+1+1)
    arena.dense_view('seed_mask',8,1024).fill_(True)
    arena.dense_view('mask',8,1024).zero_()
    assert bool(arena.dense_view('seed_mask',3,1024).all().item())
    assert not bool(arena.dense_view('mask',3,1024).any().item())
    with pytest.raises(ValueError):arena.dense_view('logits',9,1024)


def test_compact_dense_conditional_matches_legacy_routes():
    torch=cuda()
    pytest.importorskip('vllm')
    from lighthead.sampling.sampler import BatchSampler
    from lighthead.integration.graph_runtime.conditional import capture_if
    if not hasattr(torch.cuda.CUDAGraph(),'begin_capture_to_if_node'):pytest.skip('conditional graphs unavailable')
    m,n,k,cap=2,1024,20,32
    # Same full logits, candidate logits, seeds and positions for both layouts.
    full=torch.linspace(-2,4,n,device='cuda',dtype=torch.float16).repeat(m,1)
    candidate=full.float().clone()
    keys=torch.arange(cap,device='cuda',dtype=torch.int32).repeat(m,1)
    values=full[:,:cap].contiguous()
    good=torch.ones((),device='cuda',dtype=torch.bool)
    reason=torch.zeros(m,device='cuda',dtype=torch.int32)
    tie=torch.zeros((),device='cuda',dtype=torch.bool)

    def build(compact):
        sam=BatchSampler(m,n,cap,full.device,k,.95,.6,dtype=full.dtype)
        sam.seeds.fill_(101);sam.pos.fill_(7)
        # Force each sampler route without relying on random search for rare
        # split ties. Actual vLLM native filter and Gumbel are unchanged.
        def certify(_keys,_head_good):
            sam.reason.copy_(reason);sam.token.fill_(42)
        def rescue(_keys):
            sam.native(candidate);sam.route.copy_(torch.where(tie,2,1))
        sam.certify_and_draw=certify;sam.candidate_native=rescue
        def run(if_body):
            sam.execute(keys,values,good,full,lambda:full,if_body,compact_dense=compact)
        side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):run(lambda pred,body:body())
        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):run(lambda pred,body:capture_if(graph,pred,body))
        return sam,graph

    old,g0=build(False);new,g1=build(True)
    for head_ok,sampler_reason,split,expected in (
            (True,0,False,0),(True,1,False,1),(True,1,True,2),
            (False,0,False,3),(True,4,False,4),(True,0,False,0)):
        good.fill_(head_ok);reason.fill_(sampler_reason);tie.fill_(split)
        g0.replay();g1.replay();torch.cuda.synchronize()
        assert old.route.item()==new.route.item()==expected
        assert torch.equal(old.token,new.token)
        if expected:assert torch.equal(old.filtered.view(torch.int32),new.filtered.view(torch.int32))


def test_branch_route_truth_table_without_cuda():
    # Exercise the real Python orchestration with scalar/vector predicate
    # stand-ins; the CUDA test below independently exercises actual capture.
    import ast
    from pathlib import Path
    from types import SimpleNamespace
    source=Path(__file__).resolve().parents[1]/'lighthead'/'sampling'/'sampler.py'
    tree=ast.parse(source.read_text())
    cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='BatchSampler')
    method=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='execute')
    class V:
        def __init__(self,v):self.v=v
        def __eq__(self,other):return V([i==other for i in self.v] if isinstance(self.v,list) else self.v==other)
        def __ne__(self,other):return ~(self==other)
        def __and__(self,other):return V(bool(self) and bool(other))
        def __or__(self,other):return V(bool(self) or bool(other))
        def __invert__(self):return V([not i for i in self.v] if isinstance(self.v,list) else not self.v)
        def __bool__(self):return bool(self.v)
        def any(self):return V(any(self.v))
        def all(self):return V(all(self.v))
        def zero_(self):self.v=0
        def fill_(self,v):self.v=v
        def copy_(self,v):self.v=v.v if isinstance(v,V) else v
    ns={'torch':SimpleNamespace(where=lambda pred,a,b:a if bool(pred) else b)}
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(source),'exec'),ns)
    for head_good,reason,tie,expected in (
            (True,[0,0],False,0),(True,[1,0],False,1),
            (True,[1,0],True,2),(False,[1,4],True,3),
            (True,[4,0],False,4),(True,[1,4],True,4)):
        observed=[]
        for compact in (False,True):
            calls=[]
            sam=SimpleNamespace(scaled=V(0),route=V(0),reason=V(reason),dynamic=False)
            sam.certify_and_draw=lambda *_:None
            sam.native=lambda logits:calls.append(logits)
            def rescue(_):
                calls.append('candidate');sam.route.fill_(2 if tie else 1)
            sam.candidate_native=rescue
            ns['execute'](sam,None,0,V(head_good),'stock',lambda:'stock',
                          lambda pred,body:body() if bool(pred) else None,compact_dense=compact)
            observed.append((sam.route.v,calls))
        assert observed[0]==observed[1]
        assert observed[1][0]==expected
        assert observed[1][1].count('stock')==(expected in (2,3,4))

    # The new partial route must bypass both old dense branches, while the
    # exact same overflow and malformed cases retain their original routes.
    for head_good,reason,partial,tie,expected in (
            (True,[1,0],True,True,5),(True,[1,0],False,True,2),
            (True,[1,1],False,False,1),(False,[1,0],False,True,3),
            (True,[1,4],False,True,4),(True,[0,0],False,False,0)):
        calls=[]
        sam=SimpleNamespace(scaled=V(0),route=V(0),reason=V(reason),dynamic=False)
        sam.certify_and_draw=lambda *_:None
        sam.native=lambda logits:calls.append(logits)
        def plan(_):
            sam.candidate_flag=V(head_good and 1 in reason and 4 not in reason and not partial)
            return V(partial)
        sam.plan_query_rescue=plan
        def rescue(_):
            calls.append('candidate');sam.route.fill_(2 if tie else 1)
        def query(*_):
            calls.append('query');sam.route.fill_(5)
        sam.candidate_native=rescue;sam.query_native=query
        ns['execute'](sam,None,0,V(head_good),'stock',lambda:'stock',
                      lambda pred,body:body() if bool(pred) else None,compact_dense=True,query=(None,None))
        assert sam.route.v==expected
        assert calls.count('query')==(expected==5)
        assert calls.count('stock')==(expected in (2,3,4))
        if expected==5:assert calls==['query']
