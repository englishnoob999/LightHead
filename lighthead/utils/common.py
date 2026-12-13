import csv,hashlib,json,math,os,statistics,subprocess
from pathlib import Path

FUSED='int5_residual2_fused';AUDIT=FUSED+'_audit';COND='int5_residual2_cond';SPLIT='int5_residual2_sparse'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8');os.replace(tmp,path)
def csvwrite(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def quantile(a,q):
    a=sorted(a);t=(len(a)-1)*q;j=int(t);return a[j]+(a[min(j+1,len(a)-1)]-a[j])*(t-j)
def zero_upper(n):return -math.expm1(math.log(.05)/n) if n>0 else None

def gpu_snapshot():
    fields='index,uuid,name,driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,memory.used'
    try:
        r=subprocess.run(['nvidia-smi','--query-gpu='+fields,'--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10,check=True)
        return dict(fields=fields,rows=r.stdout.strip().splitlines())
    except (OSError,subprocess.SubprocessError) as e:return dict(error=str(e))
