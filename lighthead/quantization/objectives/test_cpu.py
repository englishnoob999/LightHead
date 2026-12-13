import unittest
import torch
from lighthead.research.objectives.spec import parse_variant, DEFAULT
from .quant import Objective,fit_base,fit_residual,reconstruct
from lighthead.quantization.base.quant import fit_quant
from lighthead.kernels.native_layers.core import fit_plane,unpack

class TestSpec(unittest.TestCase):
    def test_defaults(self):
        for name in DEFAULT:parse_variant(name)
    def test_options(self):
        self.assertEqual(parse_variant('int4_residual3@2048x1:fused:weighted_l3:cap8192:qg64:signed:onorm_residual:rnorm15'),(4,'residual3',2048,1,'fused',256,'weighted_l3',True,8192,64,'norm_residual','norm15'))
    def test_invalid(self):
        for s in ('int4_residual3:fused:norm2:weighted_l3','int4_residual3:fused:cap513','int4_residual3:fused:qg32','int4_residual3:fused:cap512:cap1024'):
            with self.assertRaises(ValueError):parse_variant(s)

class TestQuant(unittest.TestCase):
    def setUp(self):
        rng=torch.Generator().manual_seed(110)
        self.w=(torch.randn(4,128,generator=rng)*.1).half().double()
        self.w[:,0]*=6;self.w[:,3]*=-8
        self.g=64;self.gamma=torch.exp(torch.linspace(-2,2,128,dtype=torch.double));self.sigma=torch.linspace(.001,.1,128,dtype=torch.double)
    def test_legacy(self):
        a=fit_quant(self.w,4,self.g,'l2',return_codes=True)
        b=fit_base(self.w,4,self.g,Objective(self.gamma,self.g,'l2'))
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(a,b)))
    def test_objectives_never_worse_than_legacy_proxy(self):
        q0,s0,c0=fit_quant(self.w,4,self.g,'l2',return_codes=True)
        for name in ('norm15','norm2','weighted_l3','norm243','bound2','bound15','bound17'):
            for signed in (False,True):
                obj=Objective(self.gamma,self.g,name,self.sigma)
                q,s,c=fit_base(self.w,4,self.g,obj,signed)
                self.assertTrue(torch.equal(q,c.double()*s.double().repeat_interleave(self.g,1)))
                self.assertTrue(torch.isfinite(q).all())
                self.assertTrue(((c>=(-8 if signed else -7))&(c<=7)).all())
                self.assertTrue((obj.loss(self.w.reshape(4,-1,self.g),q.reshape(4,-1,self.g))<=obj.loss(self.w.reshape(4,-1,self.g),q0.reshape(4,-1,self.g))).all(),name)
    def test_signed_bin(self):
        w=torch.tensor([-8.,-7.,-6.,-5.,-4.,-3.,-2.,-1.,0.,1.,2.,3.,4.,5.,6.,7.],dtype=torch.double).repeat(1,4)
        obj=Objective(torch.ones(64),64,'norm2')
        q,s,c=fit_base(w,4,64,obj,True,grid=9,iters=3)
        # The exact scale=1 may not be in grid, but no-worse and full signed use are required.
        self.assertEqual(int(c.min()),-8)
    def test_zero(self):
        w=torch.zeros_like(self.w);obj=Objective(torch.zeros(128),64,'bound15',torch.zeros(128))
        q,s,c=fit_base(w,4,64,obj,True)
        self.assertTrue((s>0).all());self.assertTrue((q==0).all())
    def test_residual(self):
        for b in (1,2):
            obj=Objective(self.gamma,self.g,'norm15')
            packed0,s0,v0=fit_plane(self.w,self.g,b,self.gamma)
            packed,s,v=fit_residual(self.w,self.g,b,self.gamma,obj,9,3)
            self.assertTrue(torch.equal(v,(2*unpack(packed,b)-(1<<b)+1).double()*s.double().repeat_interleave(self.g,1)))
            self.assertTrue((obj.loss(self.w.reshape(4,-1,self.g),v.reshape(4,-1,self.g))<=obj.loss(self.w.reshape(4,-1,self.g),v0.reshape(4,-1,self.g))).all())
    def test_reconstruction_from_packed_codes(self):
        obj=Objective(self.gamma,self.g,'bound17',self.sigma)
        q,s,c=fit_base(self.w,4,self.g,obj,True)
        self.assertTrue(torch.equal(q,reconstruct(c,s,self.g)))
    def test_bad_proxy(self):
        with self.assertRaises(ValueError):Objective(self.gamma,64,'bound15')
    def test_legacy_residual(self):
        a=fit_plane(self.w,self.g,2,self.gamma);b=fit_residual(self.w,self.g,2,self.gamma,None,9,3)
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(a,b)))
class TestHolder(unittest.TestCase):
    def test_screen(self):
        from lighthead.bounds.geometry.core import Geometry
        from .holder_screen import HolderTables,diagnose,summarize
        from types import SimpleNamespace
        d=32;g=Geometry('test',list(torch.arange(d).split(16)),torch.ones(d,dtype=torch.double),'global')
        env=torch.rand(40,d,dtype=torch.double)*.01;h=torch.randn(1,d).half();tables=HolderTables(torch.ones(d),env.square().mean(0).sqrt(),g,40);tables.add(0,env)
        ref=torch.linspace(0,1,40).half();c=ref.float();err=torch.zeros_like(c);an=g.norms(h.double()).float().flatten();r0=g.norms(env).float();rad=an@r0.T
        obj=SimpleNamespace(d=d,wn=torch.ones(40),r0=r0,holder_tables=tables,initial_fused=lambda x:(x,c,err,an,c+rad,c-rad))
        rs=diagnose(obj,h,ref,torch.tensor([39,38]),ref[38].float(),2)
        self.assertEqual(len(rs),6);self.assertTrue(all(not r['missing_topk'] and not r['interval_violations'] for r in rs))
        self.assertTrue(all(r['diagnostic_pass'] for r in summarize([dict(method='fake',**r) for r in rs])))
        obj.holder_tables=HolderTables(torch.ones(d),env.square().mean(0).sqrt(),g,40,(2,3,4))
        obj.holder_tables.add(0,env)
        self.assertEqual([p for p,_,_ in obj.holder_tables.plans],[1.5,4/3])
        rows=diagnose(obj,h,ref,torch.tensor([39,38]),ref[38].float(),2)
        self.assertTrue(all(r['diagnostic_pass'] for r in summarize([dict(method='fake',**r) for r in rows])))
if __name__=='__main__':unittest.main()
