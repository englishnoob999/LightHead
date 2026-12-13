"""Numerical and workflow contracts for independent ablation controls."""
import itertools,unittest
from lighthead.quantization.ablation import QuantizationOptions,split_variant,signed_maxabs,fit_proxy,certificate_diagonal
from lighthead.core.variant.spec import parse_variant

class AblationTests(unittest.TestCase):
    def test_unique_variant_and_roundtrip(self):
        names=set()
        for bits,obj,act,diag,stages in itertools.product(range(3,8),('l2','l3','l4','maxabs'),(False,True),(False,True),(2,3)):
            o=QuantizationOptions(obj,act,diag,bits);v=o.variant(stages);base,decoded=split_variant(v)
            self.assertEqual(decoded,o);self.assertEqual(base,f'progressive_int{bits}' if stages==3 else f'progressive_int{bits}_two_residuals')
            self.assertEqual(parse_variant(v)[:2],(bits,f'residual{stages}'))
            self.assertNotIn(v,names);names.add(v)
        self.assertEqual(len(names),160)
    def test_default_and_invalid(self):
        self.assertEqual(QuantizationOptions().variant(),'progressive_int5')
        for name in ('progressive_int5__l5__rmsnorm__identity','progressive_int5__l2__other__diagonal','other__l2__uniform__identity','progressive_int2__l2__uniform__identity'):
            with self.assertRaises(ValueError):split_variant(name)
    def test_maxabs_fp16_scale(self):
        import torch
        w=torch.tensor([[0.,1.,-2.,3.,-4.,.01,-.125,1.5],[0.,0.,0.,0.,0.,0.,0.,0.]],dtype=torch.float64)
        q,s,c=signed_maxabs(w,5,4);self.assertEqual(s.dtype,torch.float16);self.assertTrue((s>0).all());self.assertTrue((c>=-16).all() and (c<=15).all());self.assertTrue(torch.equal(q,c.double()*s.double().repeat_interleave(4,1)));self.assertTrue(torch.equal(s[0],torch.tensor([3/15,4/15]).half()));self.assertTrue(torch.equal(q[1],torch.zeros_like(q[1])))
    def test_activation_proxy_preserved_or_disabled(self):
        import torch
        from lighthead.kernels.native_layers.core import fit_plane
        gamma=torch.tensor([1.,2.,3.,4.,1.,2.,3.,4.],dtype=torch.float64);x=torch.tensor([[.3,-1.1,.7,-2.6,.3,-1.1,.7,-2.6]],dtype=torch.float64)
        self.assertTrue(torch.equal(fit_proxy(gamma,True),gamma));self.assertTrue(torch.equal(fit_proxy(gamma,False),torch.ones_like(gamma)))
        _,s,_=fit_plane(x,8,1,fit_proxy(gamma,False));self.assertEqual(s.item(),x.abs().mean().half().item())
        _,t,_=fit_plane(x,8,1,fit_proxy(gamma,True));self.assertNotEqual(s.item(),t.item())
    def test_fitting_objectives_and_signed_widths(self):
        import torch
        from lighthead.quantization.joint.quant import Objective,fit_base
        w=torch.tensor([[.22,.7,1.5,-4.,.1,-.32,.5,3.5]],dtype=torch.float64);gamma=torch.tensor([1.,2.,1.,4.,1.,4.,1.,2.],dtype=torch.float64)
        for (name,p),bits in itertools.product([('l2',2.),('l3',3.),('l4',4.)],range(3,8)):
            obj=Objective(gamma,4,QuantizationOptions(name).objective_name);self.assertEqual(obj.p,p)
            q,s,c=fit_base(w,bits,4,obj,signed=True,grid=5,iters=1)
            self.assertTrue((c>=-(1<<(bits-1))).all() and (c<(1<<(bits-1))).all())
            self.assertTrue(torch.equal(q,c.double()*s.double().repeat_interleave(4,1)));self.assertTrue(torch.isfinite(obj.loss(w.reshape(1,2,4),q.reshape(1,2,4))).all())
    def test_diagonal_identity_and_default_equivalence(self):
        import torch
        from lighthead.bounds.geometry.core import normal_diag,safe
        gamma=torch.tensor([.25,1.,2.,4.],dtype=torch.float64);r=torch.tensor([1.,2.,.25,.01],dtype=torch.float64)
        old=normal_diag((safe(gamma.abs())/safe(r)).sqrt(),pow2=True);self.assertTrue(torch.equal(old,certificate_diagonal(gamma,r,True)));self.assertTrue(torch.equal(certificate_diagonal(gamma,r,False),torch.ones_like(gamma)))
        # Cauchy-Schwarz after either choice of diagonal; same dot product.
        h=torch.tensor([.5,-.25,1.,2.],dtype=torch.float64)
        for on in (True,False):
            d=certificate_diagonal(gamma,r,on);self.assertLessEqual(abs(float(h@r)),float((h/d).norm()*(r*d).norm())+1e-12)

if __name__=='__main__':unittest.main()
