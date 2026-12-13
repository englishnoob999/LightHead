import sys, argparse, concurrent.futures, csv, fcntl, json, os, random, signal, socket, statistics, subprocess, time, urllib.request

def read(path):return json.loads(path.read_text())



def wait(proc,url,path,timeout):
    until=time.monotonic()+timeout
    healthy_since=None; next_report=0; offset=0
    logpath=path.parent/'server.log'
    while time.monotonic()<until:
        if proc.poll() is not None:raise RuntimeError(f'server exited; inspect {logpath}')
        if logpath.exists():
            with logpath.open(errors='replace') as f:
                f.seek(offset)
                chunk=f.read();offset=f.tell()
            if 'Failed to load plugin lighthead' in chunk or 'LIGHTHEAD_FATAL' in chunk:
                raise RuntimeError(f'stock instrumentation plugin failed; inspect {logpath}')
        now=time.monotonic();healthy=False
        try:
            with urllib.request.urlopen(url+'/health',timeout=2) as r:
                healthy=r.status==200
        except (OSError,ValueError):pass
        if healthy:
            if path.exists():return read(path)
            if healthy_since is None:healthy_since=now
            if now-healthy_since>=30:
                raise RuntimeError(f'API healthy but missing stock instrumentation audit: {path}; inspect {logpath}')
        else:healthy_since=None
        if now>=next_report:
            print(f'[{path.parent.name}] waiting: health={healthy}, audit={path.exists()}, log={logpath}',flush=True)
            next_report=now+15
        time.sleep(2)
    raise TimeoutError(f'server readiness timeout; inspect {logpath}')



def stop(proc):
    try:os.killpg(proc.pid,signal.SIGTERM)
    except ProcessLookupError:return
    try:proc.wait(timeout=45)
    except subprocess.TimeoutExpired:
        try:os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        proc.wait()



def percentile(x,p):
    v=sorted(x);return v[min(len(v)-1,max(0,int(__import__('math').ceil(len(v)*p))-1))]


