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
        from .tile_max_seed import tile_max_seed_ids
        m,n,k,b=16,4199,32,128
        y=torch.empty(m,n,device='cuda',dtype=torch.float16).normal_()
        bad=torch.zeros(m,device='cuda',dtype=torch.int32)
        def run():
            bad.zero_()
            return tile_max_seed_ids(y,k,bad,tile=b)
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
            scores,local=z.max(dim=-1)
            tile=scores.argsort(dim=1,descending=True,stable=True)[:,:k]
            expected=tile*b+local.gather(1,tile)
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
        for k in (1,20,32,48):
            ids=tile_max_seed_ids(y,k,bad)
            self.assertFalse(bool(bad.any()))
            self.assertTrue(bool(((ids>=0)&(ids<y.shape[1])).all()))
            tiles=(ids//128).sort(dim=1).values
            self.assertTrue(bool((tiles[:,1:]!=tiles[:,:-1]).all()))
            tile_max=y.reshape(128,-1,128).amax(-1)
            self.assertTrue(torch.equal(y.gather(1,ids),tile_max.topk(k,dim=1).values))


if __name__=='__main__':unittest.main()
