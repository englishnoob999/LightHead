"""Exact score selection and stable tie ordering through repeated CUDA replays."""
import unittest
try:
    import torch
    CUDA=torch.cuda.is_available()
except ImportError:
    CUDA=False


@unittest.skipUnless(CUDA,'CUDA required')
class TiledSeedGPU(unittest.TestCase):
    def test_tail_ties_invalid_and_graph_replay(self):
        from .tiled_seed import tiled_seed_ids
        dev='cuda';m,n,k=16,3111,20
        gen=torch.Generator(device=dev).manual_seed(721)
        y=torch.randn((m,n),device=dev,dtype=torch.float16,generator=gen)
        bad=torch.zeros(m,device=dev,dtype=torch.int32)
        def run():
            bad.zero_()
            return tiled_seed_ids(y,k,bad)
        side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):out=run()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):out=run()
        def check():
            graph.replay()
            # Stable reference implements the lower-ID tie policy.
            rank=torch.nan_to_num(y,nan=-float('inf'),posinf=float('inf'),neginf=-float('inf'))
            rank=torch.where(rank==0,0.,rank)
            expected=rank.argsort(dim=1,stable=True,descending=True)[:,:k]
            self.assertTrue(torch.equal(out,expected))
            self.assertTrue(torch.equal(bad!=0,(~torch.isfinite(y)).any(1)))
        check()
        y.fill_(0)
        y[:,::2].fill_(-0.)
        check()
        y.normal_(generator=gen)
        y[0,:].fill_(-float('inf'))
        y[0,3]=float('nan')
        y[1,-1]=float('inf')
        y[2,-2:]=65504.
        check()
        y.normal_(generator=gen)
        check()

    def test_large_vocabulary_signed_scores(self):
        from .tiled_seed import tiled_seed_ids
        gen=torch.Generator(device='cuda').manual_seed(1)
        y=torch.randn((64,248320),device='cuda',dtype=torch.float16,generator=gen)
        bad=torch.zeros(64,device='cuda',dtype=torch.int32)
        for k in (1,32,48):
            ids=tiled_seed_ids(y,k,bad)
            self.assertTrue(torch.equal(y.gather(1,ids),y.topk(k,dim=1).values))
            self.assertFalse(bool(bad.any()))
            ordered=ids.sort(1).values
            self.assertTrue(bool((ordered[:,1:]!=ordered[:,:-1]).all()))


if __name__=='__main__':unittest.main()
