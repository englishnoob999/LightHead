"""Tile maxima are deterministic hints, not a claim of exact global top-k."""
import unittest
try:
    import torch
    CUDA=torch.cuda.is_available()
except ImportError:
    CUDA=False


@unittest.skipUnless(CUDA,'CUDA required')
class TileMaxSeedGPU(unittest.TestCase):
    def test_graph_replay_tail_ties_invalid_and_clustered(self):
        for r in (1,2,4):
            with self.subTest(per_tile=r):self._graph_case(r)

    def _graph_case(self,r):
        from .tile_max_seed import tile_max_seed_ids
        m,n,k,b=16,4097,32,128
        y=torch.empty(m,n,device='cuda',dtype=torch.float16).normal_()
        bad=torch.zeros(m,device='cuda',dtype=torch.int32)
        def run():
            bad.zero_()
            return tile_max_seed_ids(y,k,bad,tile=b,per_tile=r)
        side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):out=run()
        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):out=run()
        def check():
            graph.replay()
            # Independent stable reference: max within each tile, then
            # stable descending order of its score across tiles.
            z=torch.nan_to_num(y,nan=-float('inf'),posinf=float('inf'),neginf=-float('inf'))
            z=torch.nn.functional.pad(z,(0,(-n)%b),value=-float('inf')).reshape(m,-1,b)
            order=z.argsort(dim=-1,descending=True,stable=True)[:,:,:r]
            scores=z.gather(-1,order).reshape(m,-1)
            tokens=(torch.arange(z.shape[1],device=y.device)[None,:,None]*b+order).reshape(m,-1)
            expected=tokens.gather(1,scores.argsort(dim=1,descending=True,stable=True)[:,:k])
            self.assertTrue(torch.equal(out,expected))
            self.assertTrue(bool(((out>=0)&(out<n)).all()))
            self.assertTrue(torch.equal(bad!=0,(~torch.isfinite(y)).any(1)))
        check()
        y.fill_(0.);y[:,::2].fill_(-0.);check()
        y.normal_();y[:,:20]=100.;check()
        # All actual values may be -inf, including the partial tile.
        y[0].fill_(-float('inf'));y[1,3]=float('nan');y[2,-1]=float('inf');check()
        y.normal_();check()

    def test_large_vocabulary_unique_in_range(self):
        from .tile_max_seed import tile_max_seed_ids
        y=torch.randn((128,248320),device='cuda',dtype=torch.float16)
        bad=torch.zeros(128,device='cuda',dtype=torch.int32)
        for r in (1,2,4):
            tile_top=y.reshape(128,-1,128).topk(r,dim=-1).values.reshape(128,-1)
            for k in (1,20,32,48):
                ids=tile_max_seed_ids(y,k,bad,per_tile=r)
                self.assertFalse(bool(bad.any()))
                self.assertTrue(bool(((ids>=0)&(ids<y.shape[1])).all()))
                ordered=ids.sort(dim=1).values
                self.assertTrue(bool((ordered[:,1:]!=ordered[:,:-1]).all()))
                self.assertTrue(torch.equal(y.gather(1,ids),tile_top.topk(k,dim=1).values))

    def test_partial_tile_has_fewer_than_four_ids(self):
        from .tile_max_seed import tile_max_seed_ids
        y=torch.full((2,129),-float('inf'),device='cuda',dtype=torch.float16)
        bad=torch.zeros(2,device='cuda',dtype=torch.int32)
        ids=tile_max_seed_ids(y,5,bad,per_tile=4)
        self.assertEqual(ids.tolist(),[[0,1,2,3,128]]*2)
        self.assertEqual(bad.tolist(),[1,1])


if __name__=='__main__':unittest.main()
