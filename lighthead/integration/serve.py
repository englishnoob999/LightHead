"""Launch the exact vLLM configuration previously exercised by a local benchmark.

The original cache validation inside the live plugin remains mandatory. This
command does not turn an empirical audit into a proof or bypass startup checks.
"""
import argparse,json,os,shutil,sys
from pathlib import Path

def load(p):return json.loads(p.read_text())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--from-run',type=Path,required=True,help='completed LightHead live_cM benchmark directory')
    p.add_argument('--out',type=Path,required=True,help='new local diagnostics directory')
    p.add_argument('--port',type=int,default=None)
    a=p.parse_args();run=a.from_run.resolve();out=a.out.resolve()
    mf=load(run/'manifest.json')
    if mf.get('complete') is not True or 'speed' not in mf.get('modes',[]):p.error('completed speed benchmark required')
    cfg=load(run/'speed/config.json');diag=load(run/'speed/diagnostics.json')
    if cfg.get('mode')!='speed' or cfg.get('multimodel_support') is not True or diag.get('loaded',{}).get('ready') is not True or diag['loaded'].get('profiler_qualification') is not False:p.error('missing completed speed qualification')
    if not Path(cfg['cache_dir']).is_dir():p.error('local audit cache not found')
    cmd=load(run/'speed/server/command.json')['cmd']
    if cmd[:2]!=['vllm','serve'] or not Path(cmd[2]).is_dir():p.error('unsupported recorded server command')
    if a.port is not None:
        if not 1<=a.port<=65535:p.error('invalid port')
        cmd[cmd.index('--port')+1]=str(a.port)
    if shutil.which('vllm') is None:p.error('vllm executable missing')
    out.mkdir(parents=True,exist_ok=False)
    cfg.update(root=str(out),refresh_qualification=False)
    config=out/'config.json';config.write_text(json.dumps(cfg,indent=2)+'\n')
    env={k:v for k,v in os.environ.items() if not k.startswith(('HS','LIGHTHEAD_','CTA_')) and k not in ('VLLM_PLUGINS','VLLM_BATCH_INVARIANT','VLLM_USE_V2_MODEL_RUNNER','VLLM_HUMMING_INPUT_QUANT_CONFIG','MARLIN18_ENABLE')}
    env.update(VLLM_PLUGINS='lighthead',LIGHTHEAD_RUNTIME_CONFIG=str(config),LIGHTHEAD_BASE_MODE='stock',LIGHTHEAD_DIAGNOSTICS_FILE=str(out/'audit.json'),LIGHTHEAD_EXECUTION='graph',LIGHTHEAD_QUALITY_STEPS='0',LIGHTHEAD_FORCE_PYTORCH_SAMPLER='1',VLLM_USE_FLASHINFER_SAMPLER='0',CUBLAS_WORKSPACE_CONFIG=':4096:8',VLLM_MARLIN_USE_ATOMIC_ADD='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',MAX_JOBS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CTA_MARLIN='0',CTA_GRAIN_SIM='0',CTA_PV='0',MARLIN18_ENABLE='0')
    # Only the original speed config is accepted; the live adapter checks model,
    # tuning plan, native kernel shape, and fresh fingerprint against the cache.
    (out/'command.json').write_text(json.dumps({'cmd':cmd},indent=2)+'\n')
    print('LightHead: starting locally qualified vLLM configuration; diagnostics:',out,flush=True)
    os.execvpe(cmd[0],cmd,env)
if __name__=='__main__':main()
