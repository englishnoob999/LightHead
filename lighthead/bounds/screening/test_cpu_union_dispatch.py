"""Capture-time launch contract can be tested without a CUDA installation."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock,patch
import sys


class _Kernel:
    def __init__(self):
        self.launch=Mock()
    def __getitem__(self,grid):
        self.launch(grid)
        return self.call
    call=None


class UnionDispatchCPU(unittest.TestCase):
    def setUp(self):
        self.dense=_Kernel();self.dense.call=Mock();self.sparse=Mock()
        package=__package__
        deps={
            'triton':NS(next_power_of_2=lambda n:1<<(n-1).bit_length(),cdiv=lambda n,d:(n+d-1)//d),
            package+'.kernels':NS(union_compact=self.dense),
            package+'.sparse_union':NS(compact=self.sparse,enabled=lambda:True,select_spec=Mock()),
        }
        spec=importlib.util.spec_from_file_location(package+'._test_union_dispatch',
                Path(__file__).with_name('union_dispatch.py'))
        self.mod=importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,deps):
            spec.loader.exec_module(self.mod)

    def test_ordinary_seed_union_and_legacy_tile(self):
        state={'mask':object()};ids,count,bad,real=(object() for _ in range(4))
        for m,tile in ((4,256),(32,64),(128,32)):
            with self.subTest(m=m):
                self.mod.compact_candidates(state,ids,count,bad,259,m,16,
                    use_sparse=False,actual_m=real)
                self.dense.launch.assert_called_with(((259+tile-1)//tile,))
                self.dense.call.assert_called_with(state['mask'],ids,count,bad,259,m,m,16,tile,
                                                   None,-1,ActualM=real,num_warps=4)
        self.mod.compact_candidates(state,ids,count,bad,259,128,16,use_sparse=False,dense_tile=64)
        self.dense.call.assert_called_with(state['mask'],ids,count,bad,259,128,128,16,64,
                                           None,-1,ActualM=None,num_warps=4)
        self.sparse.assert_not_called()

    def test_sparse_pending_and_dense_labels(self):
        state={'mask':object()};ids,count,bad,real,pending,labels=(object() for _ in range(6))
        args=(state,ids,count,bad,259,17,16)
        self.mod.compact_candidates(*args,use_sparse=True,actual_m=real,rows=pending,dense_rows=labels,dense_group=0)
        self.sparse.assert_called_once_with(*args,real,rows=pending,group=None)
        self.dense.call.assert_not_called()
        self.mod.compact_candidates(*args,use_sparse=False,actual_m=real,rows=pending,dense_rows=labels,dense_group=0)
        self.dense.call.assert_called_once_with(state['mask'],ids,count,bad,259,17,32,16,64,
                                                labels,0,ActualM=real,num_warps=4)

    def test_spec_group_keeps_sparse_padding_and_legacy_dense_specialization(self):
        state={'mask':object()};ids,count,bad,real,labels=(object() for _ in range(5))
        args=(state,ids,count,bad,259,128,16)
        for sparse in (True,False):
            self.mod.compact_candidates(*args,use_sparse=sparse,actual_m=real,rows=labels,
                                        group=1,dense_uses_actual_m=False)
        self.sparse.assert_called_once_with(*args,real,rows=labels,group=1)
        self.dense.call.assert_called_once_with(state['mask'],ids,count,bad,259,128,128,16,32,
                                                labels,1,ActualM=None,num_warps=4)

if __name__=='__main__':unittest.main()
