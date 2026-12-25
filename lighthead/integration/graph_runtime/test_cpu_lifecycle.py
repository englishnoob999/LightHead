"""Verify shared capture construction ordering without CUDA or torch."""
from contextlib import contextmanager
from types import SimpleNamespace as NS
from unittest.mock import patch
import sys
import unittest
from .lifecycle import warmup_stream,capture_branches,eager_branch


class LifecycleCPU(unittest.TestCase):
    def test_warmup_stream_order(self):
        events=[]
        class Stream:
            def __init__(self,name):self.name=name
            def wait_stream(self,other):events.append((self.name,'wait',other.name))
        current=Stream('current')
        def stream_ctor(**kwargs):
            events.append(('allocate',kwargs))
            return Stream('side')
        @contextmanager
        def stream(s):
            events.append(('enter',s.name))
            try:yield
            finally:events.append(('exit',s.name))
        cuda=NS(Stream=stream_ctor,current_stream=lambda dev:current,stream=stream,
                synchronize=lambda dev:events.append(('sync',dev)))
        with patch.dict(sys.modules,{'torch':NS(cuda=cuda)}):
            with warmup_stream('gpu') as side:
                eager_branch(object(),lambda:events.append(('compile',side.name)))
        self.assertEqual(events,[('allocate',{'device':'gpu'}),('side','wait','current'),
              ('enter','side'),('compile','side'),('exit','side'),('current','wait','side'),('sync','gpu')])

    def test_conditional_capture_pool_and_exception(self):
        events=[];pred=NS(reshape=lambda shape:'scalar')
        g=NS(begin_capture_to_if_node=lambda scalar:events.append(('if',scalar)),
             end_capture_to_conditional_node=lambda:events.append('endif'))
        @contextmanager
        def graph(obj,**kw):
            self.assertIs(obj,g)
            events.append(('graph',kw))
            try:yield
            finally:events.append('endgraph')
        with patch.dict(sys.modules,{'torch':NS(cuda=NS(graph=graph))}):
            with capture_branches(g,pool='shared') as branch:
                branch(pred,lambda:events.append('body'))
            self.assertEqual(events,[('graph',{'pool':'shared'}),('if','scalar'),'body','endif','endgraph'])
            events.clear()
            def fail():raise ValueError('compile')
            with self.assertRaisesRegex(ValueError,'compile'):
                with capture_branches(g) as branch:branch(pred,fail)
            self.assertEqual(events,[('graph',{}),('if','scalar'),'endif','endgraph'])

if __name__=='__main__':unittest.main()
