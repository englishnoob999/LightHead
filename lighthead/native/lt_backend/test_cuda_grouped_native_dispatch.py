"""Actual GPU conditional-graph tests for the shared grouped Native planner."""
import unittest
from types import SimpleNamespace
try:
    import torch
    CUDA=torch.cuda.is_available()
except ImportError:
    CUDA=False


@unittest.skipUnless(CUDA,'CUDA required')
class GroupedNativeDispatchGPU(unittest.TestCase):
    def test_capacity_selection_partition_force_and_replay(self):
        from .union_rescue import run_grouped_native_rescue
        from lighthead.integration.graph_runtime.conditional import capture_if
        dev='cuda'
        path=SimpleNamespace(m=3,n=32,x=torch.zeros((3,1),device=dev),
            force=torch.zeros((),device=dev,dtype=torch.bool),
            enabled=torch.ones(2,device=dev,dtype=torch.bool),
            used_capacity=torch.zeros(3,device=dev,dtype=torch.int32))
        rows=torch.zeros(3,device=dev,dtype=torch.int32)
        state={'counts':torch.full((3,),3,device=dev,dtype=torch.int32)}
        count=torch.zeros(1,device=dev,dtype=torch.int32)
        bad=torch.zeros_like(count)
        initial=torch.zeros_like(count)
        output=torch.zeros_like(rows)

        def compact(labels,group):
            count.copy_(torch.where(labels==group,state['counts'],0).sum().reshape(1))
        def rescore(cap,labels,group):
            output.copy_(torch.where(labels==group,cap,output))
        def run(if_body):
            count.copy_(initial)
            output.zero_();path.used_capacity.zero_()
            run_grouped_native_rescue(path,state,rows,count,bad,if_body,
                                      compact,rescore,(4,8),account_capacity=True)
        side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):run(lambda pred,body:body())
        torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):run(lambda pred,body:capture_if(graph,pred,body))
        for size,force,expected,chosen in (
                (3,False,[4,4,4],4),(6,False,[8,8,8],8),
                (9,False,[8,8,8],8),(9,True,[0,0,0],0),
                (0,False,[0,0,0],0),(3,False,[4,4,4],4)):
            initial.fill_(size);path.force.fill_(force);graph.replay()
            self.assertEqual(output.tolist(),expected)
            self.assertEqual(path.used_capacity[0].item(),chosen)
        # Oversized single row does not enter a retry group.
        initial.fill_(15);state['counts'].copy_(torch.tensor([9,3,3],device=dev,dtype=torch.int32))
        graph.replay()
        self.assertEqual(output.tolist(),[0,8,8])


if __name__=='__main__':unittest.main()
