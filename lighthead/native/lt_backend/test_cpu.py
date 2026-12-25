import ast,json,tempfile,unittest
from pathlib import Path
from .native_record import validate_native_record
from .cache import publish,read_entry,revoke,identity_config
from .gate import validated_caps,choose,seed_capacity

CAPS=[64,96,128,192,256,384,512,768,1024]
def q(m):
    return dict(backend='lt_transfer',m=m,stock_kernels=['a'],full_algo=dict(descriptor='01234567',kernels=['a'],workspace=0,eager_bits_bad=0,graph_bits_bad=0,tested_values=42),native=CAPS,records=[dict(m=m,compute_m=m,capacity=c,descriptor='01234567',workspace=0,kernel_match=True,kernels=['a'],qualified=True,eager_bits_bad=0,graph_bits_bad=0,conditional_bits_bad=0,tested_values=12) for c in CAPS])

class Test(unittest.TestCase):
    def test_valid(self):self.assertEqual(validate_native_record(q(16),16)['native'],CAPS)
    def test_seed_split(self):
        caps=validated_caps(q(16),16,CAPS,32,'all');self.assertEqual(seed_capacity(caps,16,32),512);self.assertEqual(choose(70,caps),96)
    def test_full_reject(self):
        for key,val in [('graph_bits_bad',1),('kernels',['b']),('descriptor','not hex'),('workspace',-1)]:
            z=q(1);z['full_algo'][key]=val
            with self.assertRaises(RuntimeError):validate_native_record(z,1)
    def test_cap_reject(self):
        for key,val in [('descriptor','ff'),('conditional_bits_bad',1),('workspace',-1),('m',2)]:
            z=q(1);z['records'][0][key]=val
            with self.assertRaises(RuntimeError):validate_native_record(z,1)
    def test_cache(self):
        cfg=dict(lt_native=True,dynamic_capacity=True,capacities=CAPS,capacity_policy='all',seed_count=32,audit_min_batches=2);key=dict(settings=identity_config(cfg));audit=dict(attempted=3,audited=3,routes=[2,0,0,1,0]);e={str(c):int(c==96)*2 for c in CAPS}
        with tempfile.TemporaryDirectory() as d:
            f=Path(publish(d,key,1,cfg,q(1),CAPS,audit,audit_bad=0,paired_c1_ok=True,capacity_audit=e));self.assertEqual(read_entry(d,key,1,cfg)['enabled_caps'],[96]);z=json.loads(f.read_text());z['qualification']['records'][0]['conditional_bits_bad']=1;f.write_text(json.dumps(z))
            with self.assertRaises(RuntimeError):read_entry(d,key,1,cfg)
            revoke(d,key,1);self.assertIsNone(read_entry(d,key,1,cfg))
    def test_restore_uses_serialized_descriptor_not_heuristics(self):
        from unittest.mock import Mock,patch
        from . import native
        lib=Mock();lib.lib.hs_version.return_value=130001
        b=Mock();b.full.import_descriptor.return_value=0
        z=q(1);z['lt_version']=130001;z['full_algo']['attrs']={'algo_id':42}
        b.full.attrs.return_value=z['full_algo']['attrs']
        r=dict(capacity=64,qualified=True,eager_bits_bad=0,graph_bits_bad=0,conditional_bits_bad=0,tested_values=12,workspace=0)
        with patch.object(native,'Native',return_value=b) as ctor,patch.object(native,'probes',return_value=(None,None,None,None)),patch.object(native,'test_full',return_value={'workspace':0}),patch.object(native,'test_cap',return_value=r):
            out,checks=native.restore(lib,None,1,[64],z,32,8,None,4096,32)
            ctor.assert_called_once_with(lib,None,1,4096,0)
            b.full.import_descriptor.assert_called_once_with('01234567',130001)
            self.assertIs(out,b);self.assertEqual(checks[0]['capacity'],64)
        scratch=Mock()
        with patch.object(native,'Native',return_value=b) as ctor,patch.object(native,'probes',return_value=(None,None,None,None)),patch.object(native,'test_full',return_value={'workspace':0}),patch.object(native,'test_cap',return_value=r):
            native.restore(lib,None,1,[64],z,32,8,None,4096,32,scratch=scratch)
            ctor.assert_called_once_with(lib,None,1,4096,0,scratch=scratch)
        with patch.object(native,'Native') as ctor:
            z['lt_version']=130002
            with self.assertRaisesRegex(RuntimeError,'version'):native.restore(lib,None,1,[64],z,32,8,None,4096,32)
            ctor.assert_not_called()
        z['lt_version']=130001
        with patch.object(native,'Native',return_value=b),patch.object(native,'probes',return_value=(None,None,None,None)),patch.object(native,'test_full',return_value=None):
            with self.assertRaisesRegex(RuntimeError,'full Lt recheck'):native.restore(lib,None,1,[64],z,32,8,None,4096,32)
            b.close.assert_called_once()
    def test_import_descriptor_validation(self):
        from unittest.mock import Mock
        from .lt import Plan
        p=object.__new__(Plan);p.lib=Mock();p.p=1
        p.lib.hs_version.return_value=130001;p.lib.hs_blob_size.return_value=4
        p.lib.hs_import_blob.return_value=0;p.descriptor=Mock(return_value='01234567')
        self.assertEqual(p.import_descriptor('01234567',130001),0)
        for blob,version in [('01',130001),('invalid',130001),('01234567',130002)]:
            with self.assertRaises(RuntimeError):p.import_descriptor(blob,version)
        p.lib.hs_import_blob.assert_called_once()
        p.lib.hs_import_blob.return_value=-2
        with self.assertRaisesRegex(RuntimeError,'AlgoCheck'):p.import_descriptor('01234567',130001)
    def test_sparse_initial_store_gate(self):
        import os
        from unittest.mock import patch
        from lighthead.bounds.storage import sparse_initial_write_enabled
        with patch.dict(os.environ,{'LIGHTHEAD_INITIAL_BOUNDS_DENSE':'0'}):
            self.assertTrue(sparse_initial_write_enabled(True,True))
            self.assertFalse(sparse_initial_write_enabled(False,True))
            self.assertFalse(sparse_initial_write_enabled(True,False))
        with patch.dict(os.environ,{'LIGHTHEAD_INITIAL_BOUNDS_DENSE':'1'}):
            self.assertFalse(sparse_initial_write_enabled(True,True))

    def test_native_candidate_bound_contract(self):
        # Newer split, BF16, softcap and active-row paths deliberately differ
        # from the pre-Native implementation. Preserve the directed stages,
        # native seed projection and fail-closed validation in each entry point.
        tree=ast.parse((Path(__file__).parent/'head.py').read_text())
        stage=ast.parse((Path(__file__).parent/'seed_stage.py').read_text())
        project=next(n for n in ast.walk(stage) if isinstance(n,ast.FunctionDef) and n.name=='project_seed_bounds')
        seed_code=ast.unparse(project)
        self.assertIn('head.native_linear(',seed_code)
        self.assertIn('seed_interval[',seed_code)
        self.assertIn('directed_seed_bounds(',seed_code)
        for name in ('candidates','candidates_dynamic'):
            fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name)
            code=ast.unparse(fn)
            self.assertIn('select_seed_ids(',code)
            for kernel in ('initial_emit','refine_emit','refine_three','validate_mask','validate_meta'):
                with self.subTest(function=name,kernel=kernel):
                    self.assertIn(kernel+'[',code)
            self.assertLess(code.index('project_seed_bounds('),code.index('finalize_seed_cutoff('))
            self.assertLess(code.index('finalize_seed_cutoff('),code.index('initial_emit['))
            self.assertLess(code.index('initial_emit['),code.index('validate_mask['))
            self.assertLess(code.index('validate_mask['),code.index('validate_meta['))
            self.assertIn('enable_fp_fusion=False',code)
            self.assertIn('bad',code)
    def test_native_path_rescore_and_stock_fallback(self):
        # The fixed-request graph uses native qualified candidate rescoring,
        # a guarded dense projection and native sampling on failed certificates.
        tree=ast.parse((Path(__file__).parent/'path.py').read_text())
        fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='execute')
        code=ast.unparse(fn)
        self.assertIn('vals = h.native_linear(x, self.gather(',code)
        self.assertIn('return F.linear(x, w)',code)
        self.assertIn('logits = full_linear(x, h.w)',code)
        self.assertIn('fallback_flag[',code)
        self.assertIn('if_body(flag, fallback)',code)
        self.assertIn('samp.execute(',code)
        self.assertIn('samp.native(stock_logits())',code)
    def test_no_host_hot_path(self):
        root=Path(__file__).parent;fn=next(x for x in ast.walk(ast.parse((root/'path.py').read_text())) if isinstance(x,ast.FunctionDef) and x.name=='execute');self.assertFalse(any(isinstance(n,ast.Attribute) and n.attr in ('item','cpu','numpy','tolist','synchronize') for n in ast.walk(fn)))
if __name__=='__main__':unittest.main()
