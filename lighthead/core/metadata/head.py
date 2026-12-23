"""Progressive quantization and reference seed screening with directed bounds."""
from types import SimpleNamespace
import torch
from lighthead.bounds.storage import candidate_buffers
from lighthead.bounds.screening.sparse_mask import sparse_mask_enabled,sparse_validate_mask
import torch.nn.functional as F
import triton as tr
from lighthead.data.channel_layout.plan import layout
from lighthead.core.variant.spec import parse_variant
from lighthead.data.captures.selection import select_seed
from lighthead.kernels.seed_gather.kernels import seed_gather
from lighthead.bounds.directed.head import norm
from lighthead.bounds.screening.kernels import initial_emit,validate_mask,validate_meta,refine_emit
from .metadata import DirectedResidualMetadata
from .coarse_padding import pad_coarse_input
from .kernels import group_norm,seed_interval,refine_three

class ProgressiveResidualHead(DirectedResidualMetadata):
    def __init__(self,w,asset,variant,group=256,grid=9,iters=3,ctas=512,base_mode='humming',pipeline='optimized',warps=4,seed_tile=1024,initial_capacity=None,seed_backend='hierarchical',*,memory_guard=None):
        from lighthead.quantization.ablation import split_variant
        variant,ablation=split_variant(variant)
        bits,method,cta,tile,policy,bg,objective,signed,cap,qg,order,plane_obj,joint,jp,rescue=parse_variant(variant)
        if (bits not in range(3,8) or method not in ('residual1','residual2','residual3') or objective!='weighted_l3' or not signed or joint!='none' or policy!=('fixed' if method=='residual1' else 'fused') or tile!=1 or cap or rescue or base_mode!='humming'):
            raise ValueError('use progressive_int3 through progressive_int7 (with optional _one_residual/_two_residuals suffix)')
        d=w.shape[1];dev=w.device
        cfg=SimpleNamespace(group=qg,align=128,grid=grid,iters=iters,batch=512,transform_rows=0,bound_size=group,hot=min(128,max(0,((d+group-1)//group-1)*16)),hot_size=16,ctas=512,warps=warps,first_ctas=ctas or cta,first_tile=tile,sample_k=20,quant_objective=objective,full_signed=signed,plane_objective=plane_obj,proxy_sigma=None,trace_depth=False)
        cfg.memory_guard=memory_guard
        cfg.quant_objective=ablation.objective_name
        cfg.maxabs=ablation.objective=="maxabs"
        cfg.activation_weighting=ablation.activation_weighting
        cfg.diagonal_scaling=ablation.diagonal_scaling
        sigma=asset['stats']['original'].get('residual');cfg.proxy_sigma=sigma.to(dev).double().abs() if sigma is not None else None
        l=layout(asset,'original',order,'norm',0,bits,6,qg,128,'l2',dev)
        super().__init__(cfg,w,l,asset['stats']['original']['norm'].to(dev).double(),method,policy)
        cfg.memory_guard=None # Never retain the startup-only guard on the head.
        self.seed_backend=seed_backend;self.pipeline='split' if method=='residual1' else pipeline
        self.base_mode=base_mode;self.direct_q=None
        if len(self.layers)!=1 or self.bias is not None or any(p[4]!=1 or p[5]!=1. for p in self.planes):raise ValueError('unsupported payload')

    def coarse_input(self,x):
        """Permuted and physically padded Humming input (never used for rescoring)."""
        return pad_coarse_input(x.index_select(1,self.perm).contiguous(),getattr(self,'coarse_d',self.d))

    def project_coarse(self,hp):
        # hp remains unpadded for residual kernels. Split-INT8 has no coarse_d
        # and keeps its established aligned path.
        return self.layers[0](pad_coarse_input(hp,getattr(self,'coarse_d',self.d)))

    def candidates(self,x,seed_capacity,seed_count,snapshots=False):
        m,d=x.shape;n=self.n;dev=x.device
        if x.dtype!=self.w.dtype or not x.is_contiguous() or d!=self.d:raise ValueError('contiguous native 16-bit head input only')
        if not 1<=self.sample_k<=seed_count<=min(n,256) or seed_capacity<m*seed_count:raise ValueError('seed geometry')
        domain_bad=None
        if x.dtype==torch.bfloat16:
            from lighthead.bounds.bf16 import sanitize
            x,domain_bad=sanitize(x)
        gb=tr.next_power_of_2(self.ng);db=tr.next_power_of_2(d)
        hp=x.index_select(1,self.perm).contiguous();y=self.project_coarse(hp)
        if y.dtype!=x.dtype or y.ndim!=2 or y.shape[0]!=m or y.shape[1]<n:raise ValueError('Humming output contract')
        y=y[:,:n].contiguous();hn=norm(x);bad=torch.zeros(1,device=dev,dtype=torch.int32)
        an=torch.empty((m,self.ng),device=dev,dtype=torch.float32)
        group_norm[(self.ng,m)](x,self.inv_diag,self.group_ids,an,bad,d,self.ng,self.group_width,tr.next_power_of_2(self.group_width),num_warps=4,enable_fp_fusion=False)
        # Restore the hierarchical seed selector for M1 and FP16 top-k seed FP16 topk for M>1.
        seed=(select_seed(y.flatten().float(),seed_count,'hierarchical')[None,:] if m==1 and self.seed_backend=='hierarchical' else y.topk(seed_count,dim=1).indices).contiguous()
        sw=torch.empty((seed_capacity,d),device=dev,dtype=x.dtype)
        seed_gather[(seed_capacity,)](self.w,seed,sw,n,d,m*seed_count,db,num_warps=4)
        values=F.linear(x,sw)
        sv=torch.empty((m,seed_count),device=dev,dtype=torch.float32);sl=torch.empty_like(sv);su=torch.empty_like(sv)
        t=torch.empty(m,device=dev,dtype=torch.float32);sm=torch.zeros((m,n),device=dev,dtype=torch.bool)
        seed_interval[(m,)](values,seed,hn,self.wn,sv,sl,su,t,sm,bad,n,seed_count,seed_capacity,self.sample_k,self.acc,tr.next_power_of_2(max(2,seed_count)),num_warps=4,enable_fp_fusion=False)
        if domain_bad is not None:bad.bitwise_or_(domain_bad.to(bad.dtype))
        zl,zh,lo,hi,src,dst=candidate_buffers(m,n,dev,self.w.dtype)
        ct=torch.zeros(m,device=dev,dtype=torch.int32);nc=torch.zeros_like(ct)
        mask=torch.empty_like(sm)
        sparse=sparse_mask_enabled(snapshots)
        initial_emit[(tr.cdiv(n,64),m)](y,self.qn,self.wn,self.r0,an,hn,zl,zh,lo,hi,sm,t,src,ct,bad,n,self.ng,gb,self.acc,64,False,Live=mask,SEED_MASK_ONLY=sparse,num_warps=4,enable_fp_fusion=False)
        initial=ct.clone();stages=[]
        if snapshots:stages.append((lo.clone(),hi.clone(),ct.clone()))
        if self.pipeline=='split':
            for p,s,r,_,b,_mul in self.planes:
                nc.zero_()
                refine_emit[(self.ctas,m)](hp,an,hn,src,ct,p,s,r,self.wn,zl,zh,lo,hi,t,dst,nc,bad,n,d,self.g,self.ng,b,self.acc,db,gb,self.ctas,num_warps=self.warps,enable_fp_fusion=False)
                src,dst=dst,src;ct,nc=nc,ct
                if snapshots:stages.append((lo.clone(),hi.clone(),ct.clone()))
        else:
            ps=[p[:3] for p in self.planes];np=len(ps);ps+=ps[-1:]*(3-np)
            if snapshots:
                ml=lo.clone();mu=hi.clone();mi=torch.empty_like(src);mc=torch.zeros_like(ct)
                ml2=lo.clone();mu2=hi.clone();mi2=torch.empty_like(src);mc2=torch.zeros_like(ct)
            else:ml=mu=mi=mc=ml2=mu2=mi2=mc2=bad
            refine_three[(self.ctas,m)](hp,an,hn,src,ct,*[z for p in ps for z in p],self.wn,zl,zh,lo,hi,t,dst,nc,ml,mu,mi,mc,ml2,mu2,mi2,mc2,bad,n,d,self.g,self.ng,self.acc,db,gb,self.ctas,snapshots,np,num_warps=self.warps,enable_fp_fusion=False)
            if snapshots:
                stages.append((ml,mu,mc))
                if np==3:stages.append((ml2,mu2,mc2))
            src,ct=dst,nc
            if snapshots:stages.append((lo.clone(),hi.clone(),ct.clone()))
        if sparse:
            counts=sparse_validate_mask(lo,hi,sm,t,mask,src,ct,bad,seed_count)
        else:
            counts=torch.zeros_like(ct)
            validate_mask[(tr.cdiv(n,512),m)](lo,hi,sm,t,mask,counts,bad,n,512,num_warps=4)
        validate_meta[(m,)](x,sl,su,t,initial,ct,counts,bad,n,d,seed_count,db,tr.next_power_of_2(max(2,seed_count)),num_warps=4)
        return dict(mask=mask,lower=lo,upper=hi,seed=seed,seed_values=sv,seed_mask=sm,seed_lower=sl,seed_upper=su,threshold=t,initial=initial,terminal=ct,terminal_lists=list(src.unbind(0)),ok=bad[0]==0,hn=hn,stages=stages,bad=bad,domain_bad=domain_bad)
