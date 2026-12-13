import ast,copy,json,tempfile,unittest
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
    def test_head_change_only(self):
        def body(p):return next(x for x in ast.walk(ast.parse(p.read_text())) if isinstance(x,ast.FunctionDef) and x.name=='candidates')
        root=Path(__file__).resolve().parents[2];old=body(root/'core/metadata/head.py');new=body(root/'native/lt_backend/head.py')
        old=ast.unparse(old).replace('F.linear(x, sw)','self.native_linear(x, sw)')
        # Normalize only the scratch allocation helpers; all arithmetic, kernels,
        # and candidate flow must still match the original implementation.
        actual=ast.unparse(new).replace(', approximate_logits=None','').replace('self.layers[0](hp) if approximate_logits is None else approximate_logits','self.layers[0](hp)')
        actual=actual.replace('sw = self.seed_weights(seed_capacity, d, x)','sw = torch.empty((seed_capacity, d), device=dev, dtype=x.dtype)')
        allocs=old[old.index('    zl = torch.empty'):old.index('    ct = torch.zeros')].rstrip()
        actual=actual.replace('    zl, zh, lo, hi, src, dst = self.candidate_buffers(m, n, dev)',allocs)
        self.assertEqual(old,actual)
    def test_path_change_only(self):
        root=Path(__file__).resolve().parents[2];old=(root/'native/lt_backend/_fixtures/pre_native_rescore.py.txt').read_text().replace('vals=F.linear(x,self.gather(','vals=h.native_linear(x,self.gather(')
        # The verification-only fallback dispatch resolves to F.linear by default.
        old=old.replace('s=h.candidates(x,self.seed_cap,self.seed_count);',"full_linear=F.linear\n        s=h.candidates(x,self.seed_cap,self.seed_count);").replace('F.linear(x,h.w)','full_linear(x,h.w)')
        old=old.replace("BatchSampler(m,n,c,dev,head.sample_k,p,temp,fp64)","BatchSampler(m,n,c,dev,head.sample_k,p,temp,fp64,dtype=x.dtype)").replace("tr.cdiv(n,256)","tr.cdiv(n,256 if m<=16 else 64)").replace("capmax,256,num_warps=4","capmax,256 if m<=16 else 64,num_warps=4")
        self.assertEqual(ast.dump(ast.parse(old)),ast.dump(ast.parse((root/'native/lt_backend/path.py').read_text())))
    def test_no_host_hot_path(self):
        root=Path(__file__).parent;fn=next(x for x in ast.walk(ast.parse((root/'path.py').read_text())) if isinstance(x,ast.FunctionDef) and x.name=='execute');self.assertFalse(any(isinstance(n,ast.Attribute) and n.attr in ('item','cpu','numpy','tolist','synchronize') for n in ast.walk(fn)))
if __name__=='__main__':unittest.main()
