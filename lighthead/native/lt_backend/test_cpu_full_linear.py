from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
import sys
import unittest
from .native import Native


class FullLinearTests(unittest.TestCase):
    def test_explicit_workspace_prepared_outside_capture(self):
        b=Native.__new__(Native)
        b.m,b.n,b.d,b.index=4,32,8,2
        b.full=Mock();b.full.check.return_value=(0,1024)
        b.workspace=object()
        x=NS(dtype='bf16',device='cuda');w=object();out=object()
        fake=NS(empty=Mock(return_value=out))
        with patch.dict(sys.modules,{'torch':fake}):
            with self.assertRaisesRegex(RuntimeError,'not prepared'):b.full_linear(x,w)
            b.prepare_full_linear()
            self.assertIs(b.full_linear(x,w),out)
            self.assertIs(b.full_linear(x,w),out)
            b.full.check.assert_called_once_with(b.full,2)
            b.full.run.assert_called_with(b.full,2,w,x,out,b.workspace,1024)
            fake.empty.assert_called_with((4,32),dtype='bf16',device='cuda')
            b.index=3
            with self.assertRaisesRegex(RuntimeError,'not prepared'):b.full_linear(x,w)


if __name__=='__main__':unittest.main()
