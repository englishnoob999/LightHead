"""CUDA graph smoke test; run on an environment with external graph events."""
import unittest
try:
    import torch
except ImportError:torch=None

@unittest.skipUnless(torch is not None and torch.cuda.is_available(),"CUDA required")
class TestCudaTiming(unittest.TestCase):
    def test_root_events_and_flags(self):
        from .ordinary_timing import OrdinaryGraphTiming
        timer=OrdinaryGraphTiming()
        graph=torch.cuda.CUDAGraph()
        x=torch.zeros(4,device='cuda')
        rows=torch.tensor([True,False,True,True],device='cuda')
        flag=torch.ones((),device='cuda',dtype=torch.bool)
        torch.cuda.synchronize()
        def run():
            for mark in ('start','screen','direct','union_start','union',
                         'small_start','small_native','native_start','native',
                         'head_fallback','sampler','end'):
                timer.mark(mark)
                if mark!='end':x.add_(1)
            timer.bind(union=flag,pending=rows)
        side=torch.cuda.Stream()
        with torch.cuda.stream(side):run()
        side.synchronize()
        with torch.cuda.graph(graph):run()
        graph.replay()
        values,flags=timer.measure(3)
        self.assertEqual(flags,{'union':1,'pending':2})
        self.assertIn('small_native_rescue_us',values)
        self.assertGreaterEqual(values['graph_us'],values['direct_certificate_us'])
if __name__=='__main__':unittest.main()
