import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from lighthead.native.lt_backend.bf16_stock_precision import fp32_reduction_descriptor,validate,strict_flag,requested
from lighthead.integration.runtime_compat import prepare_serving_precision

class BF16StockPrecision(unittest.TestCase):
    def test_policy_does_not_change_worker(self):
        mm=NS(allow_bf16_reduced_precision_reduction=True)
        t=NS(bfloat16='bf16',backends=NS(cuda=NS(matmul=mm)))
        with patch.dict(os.environ,{'LIGHTHEAD_EXPERIMENTAL_BF16_STOCK_PRECISION':'1'},clear=True):
            self.assertTrue(requested(t,'bf16'))
            prepare_serving_precision(t,'bf16',performance=True)
            self.assertTrue(mm.allow_bf16_reduced_precision_reduction)
            self.assertFalse(requested(t,'fp16'))
        with patch.dict(os.environ,{},clear=True):
            prepare_serving_precision(t,'bf16',performance=True)
            self.assertFalse(mm.allow_bf16_reduced_precision_reduction)

    def test_split_only_fp32_compute(self):
        for split,reduction in [(0,0),(1,0),(2,2),(8,2)]:
            self.assertTrue(fp32_reduction_descriptor(dict(split_k=split,reduction=reduction)))
        for split,reduction in [(2,0),(2,1),(2,4),(2,3),(2,-1),(-1,0),(None,0),(1,4)]:
            self.assertFalse(fp32_reduction_descriptor(dict(split_k=split,reduction=reduction)))
        self.assertFalse(fp32_reduction_descriptor({}))

    def test_rejects_reduced_or_unwitnessed(self):
        import copy
        q={'full_algo':{'attrs':{'split_k':4,'reduction':2}},
           'bf16_stock_precision':{'signature_equal':True,'strict_bits_bad':0,'tested_values':64}}
        validate(q)
        for path,key,value in [('full_algo','attrs',{'split_k':4,'reduction':4}),
                               ('bf16_stock_precision','signature_equal',False),
                               ('bf16_stock_precision','strict_bits_bad',1),
                               ('bf16_stock_precision','tested_values',0)]:
            z=copy.deepcopy(q);z[path][key]=value
            with self.assertRaises(RuntimeError):validate(z)
        q['signature_policy']='bitwise_fallback'
        with self.assertRaises(RuntimeError):validate(q)

    def test_probe_restores_permission_even_on_error(self):
        for value in (True,(True,False)):
            mm=NS(allow_bf16_reduced_precision_reduction=value)
            t=NS(backends=NS(cuda=NS(matmul=mm)))
            with self.assertRaises(ValueError):
                with strict_flag(t):
                    self.assertEqual(mm.allow_bf16_reduced_precision_reduction,(False,False) if isinstance(value,tuple) else False)
                    raise ValueError('probe')
            self.assertEqual(mm.allow_bf16_reduced_precision_reduction,value)

if __name__=='__main__':unittest.main()
