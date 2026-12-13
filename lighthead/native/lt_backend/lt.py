"""Small C ABI; no CUDA kernel implementation or torch extension ABI dependency."""
import ctypes as C
import os, subprocess, shutil
from pathlib import Path


def loaded_libraries():
    return sorted({s.split()[-1] for s in Path('/proc/self/maps').read_text().splitlines()
                   if '/' in s and ('libcublasLt.so' in s or 'libcublas.so' in s) and s.split()[-1].startswith('/')})


def build(out):
    root=Path(os.environ.get('CUDA_HOME') or os.environ.get('CUDA_PATH') or '/usr/local/cuda')
    include=root/'include'
    if not (include/'cublasLt.h').exists():
        hits=list(root.glob('targets/*/include/cublasLt.h'))
        if hits: include=hits[0].parent
        else: raise RuntimeError('cublasLt.h missing; set CUDA_HOME to toolkit root')
    # Use the same library mapped by PyTorch where possible, not a separately guessed version.
    loaded=[p for p in loaded_libraries() if 'libcublasLt.so' in p]
    if len(loaded)!=1: raise RuntimeError(f'Expected exactly one loaded cuBLASLt library after stock warmup: {loaded}')
    lib=Path(loaded[0]); target=out/'liblighthead_native_lt.so'
    cmd=[os.environ.get('CXX','g++'),'-std=c++17','-O2','-shared','-fPIC',f'-I{include}',str(Path(__file__).with_name('lt.cpp')),str(lib),f'-Wl,-rpath,{lib.parent}','-o',str(target)]
    (out/'build_command.txt').write_text(' '.join(cmd)+'\n')
    subprocess.run(cmd,check=True)
    return target


class Library:
    def __init__(self,path):
        self.lib=C.CDLL(str(path.resolve())); L=self.lib; P=C.c_void_p; I=C.c_int; S=C.c_size_t
        for name,ret,args in [('hs_error',C.c_char_p,[]),('hs_version',S,[]),('hs_blob_size',S,[]),('hs_blob',I,[P,I,P,S]),('hs_import_blob',I,[P,P,S,S]),('hs_create',P,[I,I,I,S,I,I]),('hs_destroy',None,[P]),('hs_count',I,[P]),('hs_attr',I,[P,I,I]),('hs_check',I,[P,P,I,C.POINTER(S)]),('hs_run',I,[P,P,I,P,P,P,P,S,P])]:
            f=getattr(L,name);f.restype=ret;f.argtypes=args
    def plan(self,m,n,k,budget,count,dtype=None): return Plan(self,m,n,k,budget,count,dtype)


class Plan:
    def __init__(self,lib,m,n,k,budget,count,dtype=None):
        import torch
        self.dtype=dtype or torch.float16
        if self.dtype not in (torch.float16,torch.bfloat16):raise ValueError('unsupported Lt dtype')
        self.lib=lib.lib;self.m,self.n,self.k=m,n,k;self.p=self.lib.hs_create(m,n,k,budget,count,int(self.dtype==torch.bfloat16))
        if not self.p:raise RuntimeError(self.lib.hs_error().decode())
    def close(self):
        if self.p:self.lib.hs_destroy(self.p);self.p=None
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
    def __len__(self):return self.lib.hs_count(self.p)
    def attrs(self,i):return dict(zip(('algo_id','tile','stages','split_k','reduction','swizzle','custom'),[self.lib.hs_attr(self.p,i,j) for j in range(7)]))
    def descriptor(self,i):
        n=self.lib.hs_blob_size();buf=C.create_string_buffer(n)
        if self.lib.hs_blob(self.p,i,buf,n):raise RuntimeError('cannot read algo descriptor')
        return buf.raw.hex()
    def import_descriptor(self,blob,version):
        if type(version) is not int or version!=int(self.lib.hs_version()):
            raise RuntimeError('cached Lt library version mismatch; refresh audit')
        try: raw=bytes.fromhex(blob)
        except (TypeError,ValueError) as e:raise RuntimeError('invalid cached Lt descriptor') from e
        if len(raw)!=self.lib.hs_blob_size():raise RuntimeError('cached Lt descriptor size mismatch; refresh audit')
        buf=C.create_string_buffer(raw,len(raw))
        i=self.lib.hs_import_blob(self.p,buf,len(raw),version)
        if i<0:raise RuntimeError(f'cached Lt descriptor rejected by AlgoCheck ({i}); refresh audit')
        if self.descriptor(i)!=blob:raise RuntimeError('cached Lt descriptor byte mismatch; refresh audit')
        return i
    def check(self,src,i):
        needed=C.c_size_t(); status=self.lib.hs_check(self.p,src.p,i,C.byref(needed));return status,needed.value
    def run(self,src,i,w,x,y,workspace,needed):
        import torch
        for t,shape in [(w,(self.n,self.k)),(x,(self.m,self.k)),(y,(self.m,self.n))]:
            if tuple(t.shape)!=shape or t.dtype!=self.dtype or not t.is_cuda or not t.is_contiguous() or t.device!=w.device:raise ValueError('invalid tensor layout')
        if needed>workspace.numel() or workspace.device!=w.device or workspace.dtype!=torch.uint8 or not workspace.is_contiguous():raise ValueError('workspace mismatch')
        status=self.lib.hs_run(self.p,src.p,i,w.data_ptr(),x.data_ptr(),y.data_ptr(),workspace.data_ptr() if needed else None,needed,torch.cuda.current_stream(w.device).cuda_stream)
        if status:raise RuntimeError(f'cuBLASLt matmul status={status}')
