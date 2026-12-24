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
    def test_screening_events_split_and_fused(self):
        from .ordinary_timing import OrdinaryGraphTiming
        for fused in (False,True):
            with self.subTest(fused=fused):
                timer=OrdinaryGraphTiming(head_detail=True,fused_screen=fused)
                graph=torch.cuda.CUDAGraph()
                x=torch.zeros(1024,device='cuda')
                def run():
                    timer.mark('start')
                    for i,e in enumerate(timer.head_events):
                        if fused and i==3:continue
                        e.record()
                        if i<5:x.add_(1)
                    timer.mark('screen')
                    for mark in ('direct','union_start','union','small_start',
                                 'small_native','native_start','native',
                                 'head_fallback','sampler','end'):
                        timer.mark(mark)
                    timer.bind(pending=x[:4]>0)
                side=torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):run()
                torch.cuda.current_stream().wait_stream(side)
                torch.cuda.synchronize()
                with torch.cuda.graph(graph):run()
                for _ in range(2):
                    graph.replay()
                    values,flags=timer.measure(3)
                    names=['coarse_us','seed_us','validate_us']
                    names+=['initial_refine_us'] if fused else ['initial_bounds_us','refine_us']
                    self.assertTrue(all(name in values and values[name]>=0 for name in names))
                    self.assertNotIn('initial_bounds_us' if fused else 'initial_refine_us',values)
                    self.assertLessEqual(sum(values[name] for name in names),values['screen_us']+5)
                    self.assertEqual(flags['pending'],3)
if __name__=='__main__':unittest.main()
