import unittest
from .speculative_diagnostics import AsyncIntSnapshots


class FakeBackend:
    def __init__(self):
        self.tickets=[];self.reads=0
    def allocate(self,width):return [0]*width
    def size(self,values):return len(values)
    def enqueue(self,slot,values,size):
        ticket=[False,slot,list(values),size]
        self.tickets.append(ticket)
        return ticket
    def completed(self,ticket):return ticket[0]
    def read(self,slot,size):
        self.reads+=1
        return list(slot[:size])
    def finish(self,i):
        ticket=self.tickets[i]
        _,slot,values,size=ticket
        slot[:size]=values
        ticket[0]=True


class SnapshotQueueTest(unittest.TestCase):
    def test_bounded_no_early_read_and_slot_reuse(self):
        backend=FakeBackend();q=AsyncIntSnapshots(2,4,backend=backend)
        output=[]
        self.assertTrue(q.submit([1,2],output.append))
        self.assertTrue(q.submit([3,4],output.append))
        self.assertEqual(q.poll(),0)
        self.assertEqual(backend.reads,0)
        self.assertFalse(q.submit([5],output.append))
        self.assertEqual(q.dropped,1)
        backend.finish(1)
        self.assertEqual(q.poll(),1)
        self.assertEqual(output,[[3,4]])
        self.assertTrue(q.submit([6],output.append))
        backend.finish(0);backend.finish(2)
        self.assertEqual(q.poll(),2)
        self.assertEqual(output,[[3,4],[1,2],[6]])
        self.assertEqual(len(q.free),2)
        self.assertEqual(q.completed,3)

    def test_enqueue_error_fails_closed(self):
        backend=FakeBackend()
        def fail(*args):raise RuntimeError('copy failed')
        backend.enqueue=fail
        q=AsyncIntSnapshots(1,4,backend=backend)
        self.assertFalse(q.submit([1],lambda _:self.fail('unexpected callback')))
        self.assertTrue(q.disabled)
        self.assertFalse(q.submit([2],lambda _:self.fail('unexpected callback')))
        self.assertEqual(q.errors,1)
        self.assertEqual(q.dropped,2)

    def test_default_projections_do_not_allocate_snapshot_ring(self):
        from unittest.mock import patch
        from collections import Counter
        from lighthead.integration.tensor_parallel.speculative_sampling import DistributedStochasticProjection
        from lighthead.integration.vllm.speculative import GreedyProjection
        with patch.dict('os.environ',{},clear=True),patch(
            'lighthead.integration.tensor_parallel.speculative_diagnostics.SpecProjectionDiagnostics',
            side_effect=AssertionError('unexpected pinned snapshot allocation')):
            a=DistributedStochasticProjection({},None,Counter(),None,10,5,2,None,2)
            self.assertIsNone(a.spec_diag)
            b=GreedyProjection({},None,{},'target_sampling')
            self.assertFalse(b.route_diagnostics)
        with patch.dict('os.environ',{'LIGHTHEAD_SPEC_ROUTE_DIAGNOSTICS':'1'},clear=True),patch(
            'lighthead.integration.tensor_parallel.speculative_diagnostics.SpecProjectionDiagnostics') as diag:
            a=DistributedStochasticProjection({},None,Counter(),None,10,5,2,None,2)
            self.assertIs(a.spec_diag,diag.return_value)
            self.assertTrue(GreedyProjection({},None,{},'draft').route_diagnostics)

    def test_oversize_drops_without_allocating(self):
        backend=FakeBackend();q=AsyncIntSnapshots(1,1,backend=backend)
        self.assertFalse(q.submit([1,2],lambda _:self.fail('unexpected callback')))
        self.assertIsNone(q.slots)
        self.assertEqual(q.dropped,1)

try:
    import torch
    HAS_CUDA=torch.cuda.is_available()
except ImportError:
    HAS_CUDA=False


@unittest.skipUnless(HAS_CUDA,'requires CUDA')
class SnapshotCudaTest(unittest.TestCase):
    def test_snapshot_order_and_pinned_storage(self):
        q=AsyncIntSnapshots(2,8)
        values=torch.tensor([1,2,3],device='cuda',dtype=torch.int32)
        output=[]
        self.assertTrue(q.submit(values,output.append))
        # This mutation follows the D2H on the same producing stream. The
        # callback must see the earlier snapshot even if read much later.
        values.fill_(9)
        self.assertTrue(q.submit(values,output.append))
        # Explicit wait in test only, never in the runtime helper.
        torch.cuda.current_stream().synchronize()
        q.poll()
        self.assertEqual(output,[[1,2,3],[9,9,9]])
        self.assertTrue(all(slot.is_pinned() for slot in q.slots))
