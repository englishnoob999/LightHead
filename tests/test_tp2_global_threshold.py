"""Check the global cutoff contract and optional GPU implementation."""
import random
import pytest


def test_global_cutoff_preserves_global_k_with_local_packet_width():
    rng=random.Random(1729)
    for k in (1,4,20,32):
        for _ in range(100):
            # Unequal shard distributions and ties. Seed choices need not be
            # the true top-k; only their lower endpoints must be valid.
            shards=[[rng.randrange(-20,20)+shift for _ in range(128)] for shift in (0,-20)]
            seeds=[set(rng.sample(range(128),32)) for _ in shards]
            lower=[[v-rng.randrange(5) for v in shard] for shard in shards]
            upper=[[v+rng.randrange(5) for v in shard] for shard in shards]
            cutoff=max(sorted((lower[r][i] for i in seeds[r]),reverse=True)[k-1] for r in range(2))
            packets=[]
            for r in range(2):
                keep=[(v,r*128+i) for i,v in enumerate(shards[r]) if i in seeds[r] or upper[r][i]>=cutoff]
                assert len(keep)>=k
                packets+=sorted(keep,key=lambda p:(-p[0],p[1]))[:32]
            expected=sorted([(v,r*128+i) for r,shard in enumerate(shards) for i,v in enumerate(shard)],
                            key=lambda p:(-p[0],p[1]))[:k]
            assert sorted(packets,key=lambda p:(-p[0],p[1]))[:k]==expected


def test_global_cutoff_vector_with_independent_dynamic_k():
    rng=random.Random(4096)
    ks=(1,2,7,20,32)
    for _ in range(100):
        for row,k in enumerate(ks):
            shards=[[rng.randrange(-50,51)+shift*(row+1) for _ in range(128)] for shift in (0,-20)]
            seeds=[set(rng.sample(range(128),32)) for _ in shards]
            lower=[[v-rng.randrange(10) for v in shard] for shard in shards]
            upper=[[v+rng.randrange(10) for v in shard] for shard in shards]
            local=[sorted((lower[r][i] for i in seeds[r]),reverse=True)[k-1] for r in range(2)]
            cutoff=max(local)
            expected=sorted([(v,r*128+i) for r,shard in enumerate(shards) for i,v in enumerate(shard)],
                            key=lambda p:(-p[0],p[1]))[:k]
            assert cutoff<=expected[-1][0]
            packet=[]
            for r,shard in enumerate(shards):
                keep=[(v,r*128+i) for i,v in enumerate(shard) if i in seeds[r] or upper[r][i]>=cutoff]
                assert len(keep)>=k
                packet+=sorted(keep,key=lambda p:(-p[0],p[1]))[:32]
            assert sorted(packet,key=lambda p:(-p[0],p[1]))[:k]==expected


def test_cutoff_masks_invalid_and_bypass(monkeypatch):
    torch=pytest.importorskip('torch')
    pytest.importorskip('triton')
    from lighthead.integration.tensor_parallel import global_threshold as g
    out=[]
    def mocked_all_reduce(z,op,group):
        out.append(z.clone())
        z.copy_(torch.maximum(z,torch.tensor([5.,8.,7.,9.])))
    monkeypatch.setattr(g.dist,'all_reduce',mocked_all_reduce)
    t=torch.tensor([1.,2.,float('inf'),4.]);bad=torch.tensor([0,1,0,0])
    g.share_cutoff(t,bad,torch.tensor(False),object())
    assert t.tolist()==[5.,2.,float('inf'),9.]
    assert out[0].tolist()==[1.,-float('inf'),-float('inf'),4.]
    t=torch.tensor([1.,2.,3.,4.])
    g.share_cutoff(t,bad,torch.tensor(True),object())
    assert t.tolist()==[1.,2.,3.,4.]
    assert out[1].tolist()==[-float('inf')]*4
    t=torch.tensor([1.,2.,3.,4.]);bad=torch.zeros(4,dtype=torch.int32)
    g.share_cutoff(t,bad,torch.tensor(False),object(),actual_m=torch.tensor(2))
    assert out[2].tolist()==[1.,2.,-float('inf'),-float('inf')]
    assert t.tolist()==[5.,8.,3.,4.]


def test_gpu_candidate_summary():
    torch=pytest.importorskip('torch')
    pytest.importorskip('triton')
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    from lighthead.integration.tensor_parallel.global_threshold import candidate_summary
    vals=[torch.tensor(x,device='cuda',dtype=torch.int32) for x in
          ([100,30,200],[75,15,90],[20,9,5],[11,0,4])]
    out=candidate_summary(dict(initial=vals[0],stage_counts=vals[1:]))
    assert out.tolist()==[330,200,180,90,34,20,15,11]
