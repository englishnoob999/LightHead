import hashlib, inspect, json, os, tempfile

from pathlib import Path

def hash_file(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()



def atomic_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,prefix=path.name+'.',delete=False) as f:
        tmp=Path(f.name)
        try:json.dump(data,f,indent=2,sort_keys=True);f.flush();os.fsync(f.fileno())
        except BaseException:tmp.unlink(missing_ok=True);raise
    try:os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)



def loaded_cuda_libs():
    # Hash the actual mapped cuBLAS and NVIDIA driver binaries, not a guessed
    # toolkit version. Exclude CUPTI/Kineto, whose presence is under test.
    paths=set()
    for line in Path('/proc/self/maps').read_text().splitlines():
        fields=line.split(maxsplit=5)
        if len(fields)!=6 or not fields[5].startswith('/'):continue
        path=Path(fields[5]);name=path.name
        if name.startswith(('libcublas.so','libcublasLt.so','libcuda.so','libcudart.so')):
            paths.add(path.resolve())
    if not any(p.name.startswith('libcublas.so') for p in paths) or not any(p.name.startswith('libcublasLt.so') for p in paths) or not any(p.name.startswith('libcuda.so') for p in paths):
        raise RuntimeError('conditional fallback cannot identify loaded CUDA/cuBLAS binaries; refusing cache')
    return sorted([dict(name=p.name,sha256=hash_file(p)) for p in paths],key=lambda x:(x['name'],x['sha256']))


