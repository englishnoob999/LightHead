from types import SimpleNamespace as NS
import unittest
from .late_init import fixed_kv_bytes,install_post_capture,release_initialized_head


class LateInitTests(unittest.TestCase):
    def test_fixed_cache_required(self):
        self.assertEqual(fixed_kv_bytes(NS(cache_config=NS(kv_cache_memory_bytes=4096))),4096)
        self.assertEqual(fixed_kv_bytes(NS(vllm_config=NS(cache_config=NS(kv_cache_memory_bytes=2048)))),2048)
        for size in (None,0,-1,True,1.2):
            with self.subTest(size=size),self.assertRaises(RuntimeError):
                fixed_kv_bytes(NS(cache_config=NS(kv_cache_memory_bytes=size)))

    def test_real_capture_first_and_once_preserves_graph_memory(self):
        calls=[];pending={}
        class Runner:
            device='gpu'
            cudagraph_manager=NS(needs_capture=lambda:True)
            def capture_model(self,*,profile_only=False):
                calls.append(('capture',profile_only))
                return 512
        runner=Runner();other=Runner();pending['runner']=runner
        infos=iter([(1000,2000),(800,2000)])
        def initialize(obj):
            self.assertIs(obj,runner);calls.append(('init',));return [1,32]
        install_post_capture(Runner,pending,initialize,memory_info=lambda _:next(infos),
                             synchronize=lambda dev:calls.append(('sync',dev)),rank=lambda:0)
        self.assertEqual(runner.capture_model(profile_only=True),512)
        self.assertEqual(other.capture_model(),512)
        self.assertEqual(calls,[('capture',True),('capture',False)])
        self.assertEqual(runner.capture_model(),512)
        self.assertEqual(calls[2:],[('capture',False),('sync','gpu'),('init',),('sync','gpu')])
        self.assertFalse(pending)
        self.assertEqual(runner.capture_model(),512)
        self.assertEqual(calls[-1],('capture',False))

    def test_missing_capture_never_initializes(self):
        class Runner:
            device='gpu'
            cudagraph_manager=NS(needs_capture=lambda:False)
            def capture_model(self,*,profile_only=False):return 0
        runner=Runner()
        install_post_capture(Runner,{'runner':runner},lambda *_:self.fail('unexpected init'),
                             memory_info=lambda _:self.fail('unexpected memory'),synchronize=lambda _:None,rank=lambda:0)
        with self.assertRaisesRegex(RuntimeError,'real decoder'):
            runner.capture_model()

    def test_failed_stock_capture_never_initializes(self):
        class Runner:
            device='gpu'
            cudagraph_manager=NS(needs_capture=lambda:True)
            def capture_model(self,*,profile_only=False):raise ValueError('capture failed')
        runner=Runner()
        install_post_capture(Runner,{'runner':runner},lambda *_:self.fail('unexpected init'),
                             memory_info=lambda _:self.fail('unexpected memory'),synchronize=lambda _:None,rank=lambda:1)
        with self.assertRaisesRegex(ValueError,'capture failed'):
            runner.capture_model()

    def test_release_drops_head_graph_refs_and_preserves_cpu_group(self):
        import weakref
        class Resource:pass
        graph=Resource();ref=weakref.ref(graph);runner=object();group=object();policy=object()
        state=dict(paths={1:graph},device_fallbacks={1:graph},head=graph,
                   collective_graphs={1:graph},runner=runner,graph_group=group,
                   rank=0,policy=policy,meta={'ready':True},counts={})
        del graph
        allocation=iter([1000,105]);reserved=iter([1200,130]);free=iter([800,1900])
        def empty_cache():self.assertIsNone(ref())
        cuda=NS(synchronize=lambda d:None,memory_allocated=lambda d:next(allocation),
                memory_reserved=lambda d:next(reserved),mem_get_info=lambda d:(next(free),2000),empty_cache=empty_cache)
        self.assertEqual(release_initialized_head(state,NS(cuda=cuda),'gpu',100),(1,))
        self.assertIsNone(ref())
        self.assertEqual(state['released_device_shapes'],(1,))
        self.assertIs(state['runner'],runner);self.assertIs(state['graph_group'],group)
        self.assertIs(state['policy'],policy);self.assertFalse(state['meta']['ready'])
        self.assertNotIn('head',state);self.assertNotIn('device_fallbacks',state)

    def test_partial_release_is_labeled_not_complete(self):
        allocation=iter([1000,900]);reserved=iter([1200,1100]);free=iter([800,900])
        cuda=NS(synchronize=lambda d:None,memory_allocated=lambda d:next(allocation),
                memory_reserved=lambda d:next(reserved),mem_get_info=lambda d:(next(free),2000),empty_cache=lambda:None)
        state=dict(rank=0,meta={},device_fallbacks={1:object()})
        self.assertEqual(release_initialized_head(state,NS(cuda=cuda),'gpu',100),(1,))
        self.assertEqual(state['meta']['release_status'],'partial')

    def test_metadata_cut_does_not_fabricate_qualified_shapes(self):
        calls=[]
        class Runner:
            device='gpu'
            cudagraph_manager=NS(needs_capture=lambda:True)
            def capture_model(self,*,profile_only=False):calls.append('model');return 512
        runner=Runner();pending={'runner':runner}
        def initialize(r):calls.append('metadata');return ()
        install_post_capture(Runner,pending,initialize,memory_info=lambda _: (100,200),
                             synchronize=lambda _:None,rank=lambda:0,cut_stage='metadata')
        self.assertEqual(runner.capture_model(),512)
        self.assertEqual(calls,['model','metadata'])
        self.assertFalse(pending)

    def test_unsupported_signature(self):
        class Runner:
            def capture_model(self):return 0
        with self.assertRaisesRegex(RuntimeError,'profile_only'):
            install_post_capture(Runner,{},lambda _:[],memory_info=lambda _:None,synchronize=lambda _:None,rank=lambda:0)


if __name__=='__main__':unittest.main()
