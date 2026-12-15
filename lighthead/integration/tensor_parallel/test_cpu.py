import unittest,torch
from .packet import encode,decode
from .contract import geometry,choose_cap,validate_evidence,centralized_fallback
from .plan import shared_capacity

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
    def test_centralized_control(self):
        for route in range(-1,6):
            for ranks in range(3):
                self.assertEqual(centralized_fallback(route,ranks),not(route in (0,1) and ranks==2))
    def test_strategy_cli(self):
        from lighthead.evaluate import parser
        p=parser();self.assertEqual(p.parse_args(['--tp','2']).tp_strategy,'full_gather_graph')
        self.assertEqual(p.parse_args(['--tp','2','--tp-strategy','single_gather_graph']).tp_strategy,'single_gather_graph')
        self.assertEqual(p.parse_args(['--tp','2','--tp-strategy','representative']).tp_strategy,'representative')
        self.assertEqual(p.parse_args(['--tp','2','--tp-strategy','local_topk']).tp_strategy,'local_topk')
        self.assertEqual(p.parse_args(['--tp','2','--tp-strategy','distributed_refinement']).tp_strategy,'distributed_refinement')
        self.assertFalse(p.parse_args(['--tp','2']).tp_staggered)
        self.assertTrue(p.parse_args(['--tp','2','--tp-strategy','single_gather','--tp-staggered']).tp_staggered)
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
        self.assertEqual(shared_capacity([64,96,128,192,256,384,512,768,1024,1536,2048],200),256)
        self.assertEqual(choose_cap([64,128,512],8,32,128),(512,128))
        with self.assertRaises(ValueError):shared_capacity([64,128,2048],2049)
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
    def test_half_sort_key_order_exhaustive(self):
        v=torch.arange(65536,dtype=torch.int32).to(torch.int16).view(torch.float16)
        v=v[torch.isfinite(v)].sort().values
        raw=v.view(torch.int16).to(torch.int32)&65535
        raw=torch.where(v==0,0,raw)
        order=torch.where((raw&32768)!=0,raw^65535,raw^32768)
        self.assertTrue(bool(((order[1:]>order[:-1])|(v[1:]==v[:-1])).all()))
        self.assertTrue(bool(((order[1:]==order[:-1])==(v[1:]==v[:-1])).all()))
    def test_local_topk_packet_contract(self):
        from .local_topk import reference_packet
        n=128;k=20;c=64
        # All values distinct within/across shards. Random permutations of IDs.
        g=torch.Generator().manual_seed(20)
        for m in (1,2,4,8,16):
            dense=torch.stack([torch.randperm(2*n,generator=g) for _ in range(m)]).half()
            packets=[]
            for rank in (0,1):
                ref=dense[:,rank*n:(rank+1)*n]
                vals,ids=ref.topk(c,dim=1)
                perm=torch.randperm(c,generator=g)
                packets.append(reference_packet(ids[:,perm],vals[:,perm].float(),torch.tensor(1),n,rank,k))
            combined=torch.cat(packets,dim=1)
            keys,values,good=decode(combined,2*n,k)
            self.assertTrue(bool(good));self.assertEqual(combined.numel()*8,16*m*(k+1))
            idx=values.topk(k,dim=1).indices;expected=dense.topk(k,dim=1).indices
            self.assertTrue(torch.equal(keys.gather(1,idx).long(),expected))
            self.assertTrue(torch.equal(values,dense.gather(1,keys.long())))
    def test_local_cutoff_ties_and_signed_zero(self):
        from .local_topk import reference_packet
        keys=torch.arange(6)[None,:].expand(3,-1)
        vals=torch.tensor([[5.,4.,3.,3.,1.,0.],[5.,1.,-0.,0.,-1.,-2.],[5.,4.,-0.,-1.,-2.,-3.]])
        p=reference_packet(keys,vals,torch.tensor(1),8,0,3)
        self.assertEqual(p[:,0].tolist(),[0,0,1]);self.assertEqual(int(p[2,3]&65535),32768)
        self.assertTrue(bool(((p[:2,1:]>>16)==16).all()))
    def test_local_packet_padding_failure_and_exact_capacity(self):
        from .local_topk import reference_packet
        ids=torch.tensor([[0,1,8,8],[0,1,2,8],[0,1,8,8],[0,1,2,3]])
        v=torch.tensor([[1.,0.,-torch.inf,-torch.inf],[3.,2.,1.,-torch.inf],[1.,2.,0.,-torch.inf],[1.,2.,float('nan'),4.]])
        p=reference_packet(ids,v,torch.tensor(1),8,1,3)
        self.assertEqual(p[:,0].tolist(),[0,1,0,0]);self.assertEqual(p[1,1:].bitwise_right_shift(16).tolist(),[8,9,10])
        self.assertTrue(bool((reference_packet(ids,v,torch.tensor(0),8,1,3)[:,0]==0).all()))
        # If C==K, all certified candidates are sent, including ties.
        p=reference_packet(torch.tensor([[0,1]]),torch.tensor([[2.,2.]]),torch.tensor(1),8,0,2)
        self.assertEqual(int(p[0,0]),1)
    def test_local_ties_above_cutoff(self):
        from .local_topk import reference_packet
        ids=torch.arange(5)[None,:];v=torch.tensor([[8.,8.,6.,5.,4.]])
        p=reference_packet(ids,v,torch.tensor(1),8,0,3)
        self.assertEqual(int(p[0,0]),1);self.assertEqual(set((p[0,1:]>>16).tolist()),{0,1,2})
    def test_single_gather_metadata_bit_roundtrip(self):
        from .sync_wire import reference_attach,reference_ready,payload
        from .local_topk import reference_packet
        for m in (1,2,4,8,16):
            n=64;k=20;ids=torch.arange(k)[None,:].expand(m,-1);v=torch.arange(k).float()[None,:].expand(m,-1)
            seeds=torch.arange(m,dtype=torch.int64)-(2**63);pos=torch.arange(m,dtype=torch.int64)+2**40
            a,b=(reference_packet(ids,v,torch.tensor(1),n,r,k) for r in (0,1))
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
        from .sync_wire import rank_major_to_rows,reference_attach,reference_ready,payload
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
    def test_representative_wire_and_commit(self):
        from .representative import pack,merge,commit
        k=20;rows=16
        a=torch.empty(1+rows*(k+1),dtype=torch.int64);b=torch.empty_like(a);out=torch.empty(rows+2,dtype=torch.int64)
        for m in (1,2,3,5,8,16,2,1):
            pa=torch.arange(m*(k+1)).reshape(m,k+1);pb=pa+123456
            pack(a,pa,m,k);pack(b,pb,m,k)
            ready,p=merge([a,b],m,k);self.assertTrue(bool(ready));self.assertTrue(torch.equal(p,torch.cat((pa,pb),1)))
            self.assertFalse(bool(a[1+m*(k+1):].any()));self.assertEqual(a.numel()*8,8*(1+rows*(k+1)))
            ids=torch.arange(m)+300
            for r in (0,1,2,3,4):
                commit(out,ready,m,torch.tensor(r),ids)
                self.assertEqual(out[:2].tolist(),[m,r]);self.assertEqual(out[2:2+m].tolist(),ids.tolist() if r in (0,1) else [-1]*m)
            pack(b,None,0,k);ready,_=merge([a,b],m,k);self.assertFalse(bool(ready))
            commit(out,ready,m,torch.tensor(0),ids);self.assertEqual(out[:2].tolist(),[0,3])
            other=1 if m!=1 else 2;pack(b,torch.ones(other,k+1,dtype=torch.int64),other,k)
            self.assertFalse(bool(merge([a,b],m,k)[0]))
    def test_representative_staggered_lengths(self):
        from .representative import lengths_for_wave
        for c in (1,2,4,8,16):
            lengths=lengths_for_wave(c,512);self.assertEqual(len(lengths),c);self.assertEqual(lengths[-1],512);self.assertEqual(len(set(lengths)),c)
            self.assertGreaterEqual(min(b-a for a,b in zip([0]+lengths,lengths)),32)
    def test_new_strategy_geometry(self):
        from .strategies import packet_geometry,select_graph
        from lighthead.evaluate import parser
        for strategy in ('full_gather','full_gather_graph','support_gather','support_gather_graph'):
            args=parser().parse_args(['--tp','2','--tp-strategy',strategy,'--tp-staggered','--tp-profile','--tp-wire-capacity','48'])
            self.assertEqual(args.tp_strategy,strategy);self.assertTrue(args.tp_staggered and args.tp_profile)
            self.assertEqual(packet_geometry(strategy,256,20,48),(48,True) if strategy.startswith('support') else (256,False))
        for m in (0,1,3,4,7,16,17):self.assertEqual(select_graph(m,[1,3,4,16]),m if m in (1,3,4,16) else 1)
        with self.assertRaises(ValueError):packet_geometry('support_gather_graph',64,20,65)

    def test_support_wire_ties_overflow_padding(self):
        from .local_topk import reference_support_packet
        n=128;k=20;w=32;c=64
        ids=torch.arange(c)[None,:].expand(4,-1).clone();vals=torch.arange(c).float()[None,:].expand(4,-1).clone()
        vals[1,c-k-2:c-k+1]=vals[1,c-k];vals[2,:]=1;ids[3,k+3:]=n;vals[3,k+3:]=-torch.inf
        a=reference_support_packet(ids,vals,torch.tensor(1),n,0,k,w)
        b=reference_support_packet(ids,vals+1,torch.tensor(1),n,1,k,w)
        self.assertEqual(a[:,0].tolist(),[1,1,0,1])
        self.assertEqual(((a[:,1:]>>16)<2*n).sum(1).tolist(),[20,22,0,20])
        self.assertEqual(((b[:,1:]>>16)<2*n).sum(1).tolist(),[20,22,0,20])
        self.assertTrue(bool((a[2,1:]>>16==2*n).all()))
        self.assertTrue(bool((reference_support_packet(ids,vals,torch.tensor(0),n,0,k,w)[:,0]==0).all()))

    def test_support_global_containment_random_ties(self):
        from .local_topk import reference_support_packet
        from .sync_wire import reference_attach,reference_ready,payload,rank_major_to_rows
        g=torch.Generator().manual_seed(81);n=128;k=20;w=48
        for m in (1,2,3,4,8,16):
            z=torch.randint(-16,17,(m,2*n),generator=g).half()
            packets=[]
            for rank in (0,1):
                zz=z[:,rank*n:(rank+1)*n];keep=zz>=zz.topk(k,dim=1).values[:,-1:]
                ids=torch.arange(n)[None,:].expand(m,-1).clone();ids[~keep]=n;vv=zz.masked_fill(~keep,-torch.inf)
                packet=reference_support_packet(ids,vv,torch.tensor(1),n,rank,k,w)
                packets.append(reference_attach(packet,torch.arange(m),torch.arange(m),m))
            wire=rank_major_to_rows(torch.cat(packets,0),m,w+4);self.assertTrue(bool(reference_ready(wire,m,w)))
            keys,values,good=decode(payload(wire,m,w),2*n,w);self.assertTrue(bool(good))
            full=torch.full_like(z,-torch.inf);rr,cc=torch.where(keys<2*n);full[rr,keys[rr,cc].long()]=values[rr,cc]
            self.assertFalse(bool(((z>=z.topk(k,dim=1).values[:,-1:])&~torch.isfinite(full)).any()))
            self.assertTrue(torch.equal(full[rr,keys[rr,cc].long()].view(torch.int16),z[rr,keys[rr,cc].long()].view(torch.int16)))

    def test_support_signed_zero_and_nonfinite(self):
        from .local_topk import reference_support_packet
        ids=torch.arange(5)[None,:];vals=torch.tensor([[1.,0.,-0.,-1.,-2.]])
        a=reference_support_packet(ids,vals,torch.tensor(1),8,0,2,3)
        self.assertEqual(int(a[0,0]),1);self.assertEqual(set((a[0,1:]>>16).tolist()),{0,1,2})
        self.assertIn(32768,(a[0,1:]&65535).tolist())
        vals[0,4]=torch.nan;self.assertEqual(int(reference_support_packet(ids,vals,torch.tensor(1),8,0,2,3)[0,0]),0)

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
    def test_evidence(self):
        key={'tp':2,'rank':0};record=dict(key=key,complete=True,bad=0,shapes={'1':dict(audited=16,sparse=8,global_fast=7,sparse_global_fast=7,both_sparse_global_fast=6,compact_certified=5)})
        self.assertEqual(validate_evidence(record,key,[1],16),record['shapes'])
        for bad in (dict(record,bad=1),dict(record,complete=False),dict(record,key={'tp':2,'rank':1}),dict(record,shapes={'1':dict(audited=16,sparse=8,global_fast=7,sparse_global_fast=7,both_sparse_global_fast=6,compact_certified=0)})):
            with self.assertRaises(RuntimeError):validate_evidence(bad,key,[1],16)

if __name__=='__main__':unittest.main(verbosity=2)
