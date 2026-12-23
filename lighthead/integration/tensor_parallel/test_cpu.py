import unittest,torch
from .packet import encode,decode
from .contract import geometry,choose_cap

class TestCPU(unittest.TestCase):
    def test_speculative_winner_merge_and_fallback(self):
        from .speculative import merge_winners

        ids = torch.tensor([[5, 8], [0, 12], [4, 9], [7, 15]])
        logits = torch.tensor([[-4., -3.], [3., 3.], [-0., 0.], [4., 3.]], dtype=torch.float16)
        packet = (ids << 16) | (logits.view(torch.int16).long() & 65535)
        self.assertEqual(merge_winners(packet, 16, 8, 2).tolist(), [8, 0, 4, 7])
        for invalid in (-1, 5 << 16, 16 << 16, (8 << 16) | 0x7E00):
            broken = packet.clone()
            broken[0, 1] = invalid
            self.assertIsNone(merge_winners(broken, 16, 8, 2))

    def test_speculative_winner_merge_across_padded_shards(self):
        from .speculative import merge_winners, shard_range

        gen = torch.Generator().manual_seed(27)
        for tp in (3, 4, 8):
            with self.subTest(tp=tp):
                stride = 8
                vocab = stride * tp - 3
                logits = torch.randint(-8, 9, (16, vocab), generator=gen).half()
                logits[0, :] = -0.0
                logits[0, -1] = 0.0
                shards = []
                for rank in range(tp):
                    start, end = shard_range(vocab, stride, tp, rank)
                    value, offset = logits[:, start:end].max(dim=1)
                    word = ((start + offset) << 16) | (value.view(torch.int16).long() & 65535)
                    shards.append(word)
                packet = torch.stack(shards, dim=1)
                self.assertTrue(torch.equal(merge_winners(packet, vocab, stride, tp), logits.argmax(1)))
                for rank in range(tp):
                    invalid = packet.clone()
                    invalid[1, rank] = -1
                    self.assertIsNone(merge_winners(invalid, vocab, stride, tp))
                packet[0, -1] = vocab << 16
                self.assertIsNone(merge_winners(packet, vocab, stride, tp))

    def test_speculative_projection_uses_stock_if_either_rank_fails(self):
        from collections import Counter
        from types import SimpleNamespace as NS
        from unittest.mock import Mock
        from .speculative import DistributedGreedyProjection

        x = torch.zeros((2, 8), dtype=torch.float16)
        packet = torch.tensor([[1 << 16], [2 << 16]])
        peer = torch.tensor([[10 << 16], [11 << 16]])
        gather = Mock(return_value=torch.cat((packet, peer), 1))
        path = NS(x=x, m=2, rank=1, run=Mock(return_value=packet))
        drafter = NS(draft_logits=None)
        projection = DistributedGreedyProjection({2: path}, None, Counter(), gather, 16, 8, 2, drafter)
        gather.assert_not_called()
        actual = projection.project(x)
        self.assertEqual(actual.tolist(), [[1, 1, 1], [2, 2, 2]])
        self.assertEqual(actual.stride(1), 0)
        peer[1, 0] = -1
        gather.return_value = torch.cat((packet, peer), 1)
        self.assertIsNone(projection.project(x))
        drafter.draft_logits = object()
        gather.return_value = torch.full_like(gather.return_value, -1)
        self.assertIsNone(projection.project(x))
        self.assertTrue((gather.call_args.args[0] == -1).all())
        self.assertEqual(path.run.call_count, 2)

    def test_padded_speculative_packet_uses_real_rows_and_consensus(self):
        from collections import Counter
        from types import SimpleNamespace as NS
        from unittest.mock import Mock
        from .speculative import DistributedGreedyProjection
        x = torch.ones((2, 8), dtype=torch.float16)
        packet = torch.tensor([[1 << 16],[2 << 16],[-1],[-1]])
        peer = torch.tensor([[10 << 16],[11 << 16]])
        gather = Mock(side_effect=lambda p,**kw:torch.cat((p,peer),1))
        path = NS(x=torch.zeros((4,8),dtype=torch.float16),m=4,rank=1,y=packet,
                  graph=NS(replay=Mock()))
        projection=DistributedGreedyProjection({4:path},None,Counter(),gather,16,8,2,
                                                NS(draft_logits=None),dispatch={2:4,4:4})
        self.assertEqual(projection.project(x).tolist(),[[1,1,1],[2,2,2]])
        self.assertTrue(bool((path.x==1).all()))
        self.assertEqual(gather.call_args.args[0].shape,(2,1))
        self.assertEqual(projection.counts['spec_target_padded_m2_q4'],1)
        peer[1,0]=-1
        self.assertIsNone(projection.project(x))
        self.assertEqual(projection.counts['spec_target_fallback'],1)

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA and Triton')
    def test_speculative_local_winner_cuda(self):
        from .speculative import merge_winners
        from .speculative_wire import encode_union_winners, encode_winners

        device = 'cuda'
        keys = torch.tensor([[5, 0, 8, 3], [7, 2, 8, 4]], device=device, dtype=torch.int32)
        vals = torch.tensor([[0., -0., -torch.inf, -1.], [3., 4., -torch.inf, 0.]], device=device)
        good = torch.tensor(True, device=device)
        left = encode_winners(keys, vals, good, 8, 0)
        right = encode_winners(keys, vals + 1, good, 8, 8)
        tail_keys = torch.tensor([[0, 1, 5, 5], [3, 2, 5, 5]], device=device, dtype=torch.int32)
        tail_vals = torch.tensor([[1., 2., -torch.inf, -torch.inf], [4., 3., -torch.inf, -torch.inf]], device=device)
        tail = encode_winners(tail_keys, tail_vals, good, 5, 16)
        self.assertEqual(merge_winners(torch.cat((left, right, tail), 1), 21, 8, 3).tolist(), [17, 10])
        self.assertEqual((left >> 16).flatten().tolist(), [0, 2])
        union_ids = torch.tensor([5, 0, 2, 7], device=device, dtype=torch.int32)
        count = torch.tensor([4], device=device, dtype=torch.int32)
        union_values = torch.tensor([[0, -0., 9, 9], [9, 9, 4, 3]], device=device, dtype=torch.float16)
        mask = torch.zeros((2, 8), device=device, dtype=torch.bool)
        mask[0, [5, 0]] = True
        mask[1, [2, 7]] = True
        bad = torch.zeros(1, device=device, dtype=torch.int32)
        fused = torch.full_like(left, -1)
        encode_union_winners(union_ids, count, union_values, mask, bad, fused, 0)
        torch.testing.assert_close(fused, left)
        self.assertEqual(int(bad.item()), 0)
        union_values[1, 2] = float("nan")
        fused.fill_(-1)
        encode_union_winners(union_ids, count, union_values, mask, bad, fused, 0)
        self.assertEqual(int(fused[1].item()), -1)
        self.assertEqual(int(bad.item()), 1)
        good.fill_(False)
        invalid = encode_winners(keys, vals, good, 8, 8)
        self.assertIsNone(merge_winners(torch.cat((left, invalid, tail), 1), 21, 8, 3))

    def test_named_worker_rpc(self):
        from unittest.mock import Mock, patch
        from .worker_rpc import LightHeadTP2WorkerExtension, flush_workers, METHOD
        import json
        llm=Mock()
        llm.collective_rpc.return_value=[dict(rank=r,mode='stock',scope='timed_waves') for r in (0,1)]
        self.assertEqual(len(flush_workers(llm,'stock',True)),2)
        llm.collective_rpc.assert_called_once_with(METHOD,timeout=120,args=(True,))
        # The method and arguments are ordinary serializable values.
        json.dumps([METHOD,True])
        ext=LightHeadTP2WorkerExtension()
        with patch('lighthead.integration.tensor_parallel.live.flush_worker',return_value={'rank':0}) as hook:
            self.assertEqual(ext.lighthead_tp2_flush_diagnostics(True),{'rank':0})
            hook.assert_called_once_with(ext,True)
        llm.collective_rpc.return_value=[dict(rank=r,mode='stock',scope='startup') for r in (0,1)]
        with self.assertRaises(RuntimeError):flush_workers(llm,'stock',True)
        with self.assertRaises(RuntimeError):flush_workers(llm,'audit')
        llm.collective_rpc.return_value=[dict(rank=0,mode='stock',scope='timed_waves')]*2
        with self.assertRaises(RuntimeError):flush_workers(llm,'stock')
    def test_approximate_gather_bit_layout(self):
        # Real shard sizes need not be 128 aligned; no padded IDs are transmitted.
        a=torch.arange(128,dtype=torch.int16).view(torch.float16).reshape(2,64)
        b=(torch.arange(128,dtype=torch.int16)+32768).to(torch.int16).view(torch.float16).reshape(2,64)
        full=torch.cat((a,b),dim=-1)
        self.assertTrue(torch.equal(full[:,:64].contiguous().view(torch.int16),a.view(torch.int16)))
        self.assertTrue(torch.equal(full[:,64:].contiguous().view(torch.int16),b.view(torch.int16)))
    def test_geometry(self):
        self.assertEqual(geometry(dict(model_type='qwen3',vocab_size=151936,hidden_size=4096,tie_word_embeddings=False)),(151936,4096,75968))
    def test_model_geometries(self):
        for model,n,d in [("llama",128256,4096),("qwen3_moe",151936,2048)]:
            self.assertEqual(geometry(dict(model_type=model,vocab_size=n,hidden_size=d,tie_word_embeddings=False)),(n,d,n//2))
        self.assertEqual(geometry(dict(model_type="qwen3",vocab_size=151936,hidden_size=4096,tie_word_embeddings=True)),(151936,4096,75968))
    def test_capacity(self):
        self.assertEqual(choose_cap([64,128,512],8,32,128),(512,128))
    def test_roundtrip(self):
        n=128;m=2;c=4;keys=torch.tensor([[1,3,n,0],[2,5,0,n]],dtype=torch.int32);v=torch.tensor([[1.,-0.,-torch.inf,-2.],[65504.,-65504.,0.,-torch.inf]],dtype=torch.float16);good=torch.tensor(True)
        p0=encode(keys,v,good,n);p1=encode(torch.where(keys<n,keys+64,n),v,good,n);ids,val,ok=decode(torch.cat((p0,p1),1),n,c)
        self.assertTrue(bool(ok));self.assertTrue(torch.equal(ids,torch.cat((keys,torch.where(keys<n,keys+64,n)),1)));self.assertTrue(torch.equal(val.view(torch.int16),torch.cat((v,v),1).view(torch.int16)))
    def test_all_finite_half_bits(self):
        x=torch.arange(65536,dtype=torch.int32).to(torch.int16).view(torch.float16);x=x[torch.isfinite(x)];c=x.numel();n=2*c+2;keys=torch.arange(c,dtype=torch.int32)[None,:];good=torch.tensor(True);a=encode(keys,x[None,:],good,n);b=encode(keys+n//2,x[None,:],good,n);_,v,ok=decode(torch.cat((a,b),1),n,c)
        self.assertTrue(bool(ok));self.assertTrue(torch.equal(v.view(torch.int16),torch.cat((x,x)).view(1,-1).view(torch.int16)))
    def test_fail_status(self):
        n=128;c=2;a=encode(torch.tensor([[0,1]],dtype=torch.int32),torch.ones((1,c),dtype=torch.float16),torch.tensor(False),n);b=encode(torch.tensor([[64,65]],dtype=torch.int32),torch.ones((1,c),dtype=torch.float16),torch.tensor(True),n);self.assertFalse(bool(decode(torch.cat((a,b),1),n,c)[2]))
    def test_wrong_shard(self):
        n=128;c=2;k=torch.tensor([[0,1]],dtype=torch.int32);p=encode(k,torch.ones((1,c),dtype=torch.float16),torch.tensor(True),n);self.assertFalse(bool(decode(torch.cat((p,p),1),n,c)[2]))
    def test_nonfinite(self):
        n=128;k=torch.tensor([[0,1]],dtype=torch.int32);v=torch.tensor([[float('nan'),1.]],dtype=torch.float16);a=encode(k,v,torch.tensor(True),n);b=encode(k+64,v,torch.tensor(True),n);self.assertFalse(bool(decode(torch.cat((a,b),1),n,2)[2]))
    def test_corrupt_upper_bits(self):
        n=128;k=torch.tensor([[0,1]],dtype=torch.int32);v=torch.ones((1,2),dtype=torch.float16);a=encode(k,v,torch.tensor(True),n);b=encode(k+64,v,torch.tensor(True),n);b[0,1]|=(1<<48);self.assertFalse(bool(decode(torch.cat((a,b),1),n,2)[2]))
    def test_local_union_including_ties(self):
        z=torch.randint(-4,5,(128,160),generator=torch.Generator().manual_seed(1)).half()
        for k in (1,5,20,64):
            mask=torch.cat([x>=x.topk(k,dim=1).values[:,-1:] for x in z.chunk(2,dim=1)],dim=1);self.assertFalse(bool(((z>=z.topk(k,dim=1).values[:,-1:])&~mask).any()))
    def test_single_gather_metadata_bit_roundtrip(self):
        from .sync_wire import reference_attach,reference_ready,payload
        for m in (1,2,4,8,16):
            n=64;k=20;ids=torch.arange(k)[None,:].expand(m,-1);v=torch.arange(k).float()[None,:].expand(m,-1)
            seeds=torch.arange(m,dtype=torch.int64)-(2**63);pos=torch.arange(m,dtype=torch.int64)+2**40
            a,b=(encode((ids+r*n).to(torch.int32),v.half(),torch.tensor(True),2*n) for r in (0,1))
            w0,w1=(reference_attach(x,seeds,pos,16) for x in (a,b))
            g=torch.cat((w0,w1),1)
            self.assertTrue(bool(reference_ready(g,m,k)))
            self.assertTrue(torch.equal(payload(g,m,k),torch.cat((a,b),1)))
            self.assertTrue(torch.equal(w0[:m,k+2],seeds));self.assertTrue(torch.equal(w0[:m,k+3],pos))
            self.assertEqual(g.numel()*8,16*16*(k+4))
            self.assertEqual(int(w0[m:].abs().sum()),0)
    def test_single_gather_bypass_consensus(self):
        from .sync_wire import reference_attach,reference_ready
        k=20;rows=16
        for a in (0,1,2,4,8,16):
            for b in (0,1,2,4,8,16):
                def wire(m):
                    if not m:return torch.zeros((rows,k+4),dtype=torch.int64)
                    return reference_attach(torch.ones((m,k+1),dtype=torch.int64),torch.arange(m),torch.arange(m),rows)
                g=torch.cat((wire(a),wire(b)),1)
                votes=[False if not m else bool(reference_ready(g,m,k)) for m in (a,b)]
                self.assertEqual(votes,[a==b and a!=0]*2)
    def test_single_gather_seed_position_mismatch(self):
        from .sync_wire import reference_attach,reference_ready,payload
        k=20;m=4;packet=torch.ones((m,k+1),dtype=torch.int64)
        a=reference_attach(packet,torch.arange(m),torch.arange(m),16)
        for col in (k+1,k+2,k+3):
            b=a.clone();b[2,col]^=1;g=torch.cat((a,b),1)
            self.assertFalse(bool(reference_ready(g,m,k)))
            self.assertTrue(torch.equal(payload(g,m,k),torch.cat((packet,packet),1)))
        # A failed local head is NOT a scheduler bypass; it must go through
        # the shared full-projection fallback after the compact certificate.
        b=a.clone();b[2,0]=0;g=torch.cat((a,b),1)
        self.assertTrue(bool(reference_ready(g,m,k)))
    def test_graph_rank_major_layout(self):
        from .sync_wire import rank_major_to_rows,reference_attach,reference_ready
        for m in (1,2,4,8,16):
            k=20;w=k+4
            a=reference_attach(torch.arange(m*(k+1)).reshape(m,k+1),torch.arange(m)-2**62,torch.arange(m)+2**40,m)
            b=reference_attach(torch.arange(m*(k+1)).reshape(m,k+1)+10000,torch.arange(m)-2**62,torch.arange(m)+2**40,m)
            raw=torch.cat((a,b),dim=0);expected=torch.cat((a,b),dim=1)
            got=rank_major_to_rows(raw,m,w)
            self.assertTrue(torch.equal(got,expected));self.assertTrue(bool(reference_ready(got,m,k)))
            self.assertEqual(got.numel()*8,16*m*w)
            for rank in (0,1):
                bad=raw.clone();bad[rank*m:(rank+1)*m].zero_()
                self.assertFalse(bool(reference_ready(rank_major_to_rows(bad,m,w),m,k)))
            with self.assertRaises(ValueError):rank_major_to_rows(raw.float(),m,w)



    def test_profile_summary(self):
        from collections import Counter
        from .profiling import add_sample,summarize
        st={'counts':Counter()};add_sample(st,1,{'a':10},0);add_sample(st,1,{'a':20},0);add_sample(st,1,{'a':90},3)
        self.assertEqual(summarize(st)['M=1/fast']['a']['mean_us'],15)
        self.assertEqual(summarize(st)['M=1/route3']['a']['p95_us'],90)
    def test_reset_measurement_counters(self):
        from collections import Counter
        from .live import reset_counters
        st=dict(bad=0,counts=Counter(attempted=99),profile_samples={'x':[1]},shapes={'1':dict(cap=256,packet_cap=32,seed_cap=64,qualification={'ok':True},audited=50,sparse=40,global_fast=40,global_fallback=10,local_cutoff_tie_rows=5,sampler_reason3_rows=2)})
        reset_counters(st)
        self.assertFalse(st['counts']);self.assertNotIn('profile_samples',st)
        self.assertEqual(st['shapes']['1'],dict(cap=256,packet_cap=32,seed_cap=64,qualification={'ok':True},audited=0,sparse=0,global_fast=0,global_fallback=0,local_cutoff_tie_rows=0,sampler_reason3_rows=0))
        st['bad']=1
        with self.assertRaises(RuntimeError):reset_counters(st)
    def test_collective_graph_selection(self):
        from .strategies import STRATEGY,select_graph
        self.assertEqual(STRATEGY,'full_gather_graph')
        for m in (0,1,3,4,7,16,17):
            self.assertEqual(select_graph(m,[1,3,4,16]),m if m in (1,3,4,16) else 1)
        with self.assertRaises(ValueError):select_graph(1,[])

if __name__=='__main__':unittest.main(verbosity=2)
