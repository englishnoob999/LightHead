"""CPU contracts for opt-in high-precision coarse screening."""
import ast
from pathlib import Path
import unittest

from lighthead.core.metadata.split_variant import head_variant, validate_variant_dtype

class CoarseVariants(unittest.TestCase):
    def test_defaults_and_ablations(self):
        self.assertEqual(head_variant(1), 'progressive_int5')
        self.assertEqual(head_variant(2), 'progressive_int5')
        self.assertEqual(head_variant(1, 6), 'progressive_int6')
        self.assertEqual(head_variant(1, 7), 'progressive_int7')
        self.assertEqual(head_variant(2, 6), 'progressive_int6')
        self.assertEqual(head_variant(2, 7), 'progressive_int7')
        self.assertEqual(head_variant(1, split_bits=8), 'int8_direct')
        self.assertEqual(head_variant(2, split_bits=5, mode='fused'), 'split_int8_high5_fused32')

    def test_invalid_combinations(self):
        for kw in (
            dict(tp=2, progressive_bits=7, refinements=2),
            dict(tp=2, progressive_bits=6, speculative=True),
            dict(tp=1, progressive_bits=7, speculative=True),
            dict(tp=1, progressive_bits=6, split_bits=8),
            dict(tp=1, progressive_bits=8),
            dict(tp=1, split_bits=8, mode='fused'),
            dict(tp=1, mode='persistent'),
        ):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                head_variant(**kw)

    def test_bf16_direct_only(self):
        validate_variant_dtype(1, 'bfloat16', 8)
        validate_variant_dtype(1, 'bfloat16', None)
        validate_variant_dtype(2, 'half', 5)
        for tp, bits, spec in ((1, 5, False), (2, 8, False), (1, 8, True)):
            with self.subTest(tp=tp, bits=bits, spec=spec), self.assertRaises(ValueError):
                validate_variant_dtype(tp, 'bfloat16', bits, speculative=spec)

    def test_cpu_quantization(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch required')
        # Load only the pure Torch function, not the Humming/Triton dependencies.
        path=Path(__file__).resolve().parents[1]/'lighthead/core/metadata/split_int8.py'
        tree=ast.parse(path.read_text(encoding='utf-8'))
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='quantize_split')
        ns={'torch':torch}
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns)
        quantize=ns['quantize_split']
        w=torch.linspace(-1,1,256,dtype=torch.bfloat16).reshape(2,128)
        hi,lo,sc=quantize(w,128,8)
        self.assertEqual(sc.dtype,torch.bfloat16)
        self.assertTrue(torch.isfinite(sc).all())
        self.assertTrue((lo==0).all())
        self.assertTrue(((hi>=-128)&(hi<=127)).all())
        q=(hi.double()*sc.double().repeat_interleave(128,dim=1))
        self.assertLess(float((q-w.double()).abs().max()),0.02)
        with self.assertRaises(ValueError):
            quantize(w,128,7)
        _,_,sc16=quantize(w.half(),128,5)
        self.assertEqual(sc16.dtype,torch.float16)
