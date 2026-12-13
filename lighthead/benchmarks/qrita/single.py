"""E2E Qrita comparison from a recorded stock workload; no LightHead run required."""
import argparse,json
from pathlib import Path
from .run import read,write,csvrows,savecsv,bench,require


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--metric',choices=['speed','accuracy','all'],default='all');p.add_argument('--port',type=int,default=8000);p.add_argument('--warmup-output-len',type=int,default=64);p.add_argument('--startup-timeout',type=int,default=3600);p.add_argument('--request-timeout',type=int,default=1800)
    a=p.parse_args();a.model=a.model.resolve();a.source=a.source.resolve();a.out=a.out.resolve();src=a.source
    mf=read(src/'manifest.json');require(mf.get('complete') is True,'stock source incomplete')
    row=next(r for r in csvrows(src/'comparison.csv') if r['mode']=='stock');c=int(row['concurrency']);bank=read(src/'workload.json');ids=read(src/'stock/tokens.json');waves=len(ids)//c;outlen=len(ids[0]);cmd=read(src/'stock/server/command.json')['cmd'];settings=mf['settings']
    require(Path(cmd[2]).resolve()==a.model and len(ids)==c*waves and all(len(x)==outlen for x in ids) and len(bank['prompts'])==(waves+1)*c,'source workload mismatch')
    a.out.mkdir(parents=True,exist_ok=False);write(a.out/'manifest.json',dict(complete=False,source=str(src),metric=a.metric))
    case=dict(src=src,c=c,bank=bank['prompts'],seed=bank['seed'],outlen=outlen,waves=waves,cmd=cmd,sampler=settings['sampler'])
    r=bench(case,'qrita',a.out/'qrita',a);result=dict(method='qrita',m=c,concurrency=c,tokens=r['tokens'])
    if a.metric in ('speed','all'):result.update(tok_s=r['tok_s'],stock_tok_s=float(row['output_tok_s']),speedup=r['tok_s']/float(row['output_tok_s']),mean_tpot_ms=r['mean_tpot_ms'],p95_tpot_ms=r['p95_tpot_ms'])
    if a.metric in ('accuracy','all'):
        observed=read(a.out/'qrita/tokens.json');result.update(paired_sequences_match=sum(x==y for x,y in zip(ids,observed)),total_sequences=len(ids),paired_token_positions=sum(sum(x==y for x,y in zip(u,v)) for u,v in zip(ids,observed)),accuracy_note='cross-run generation agreement only; not a same-hidden-state certificate or task accuracy')
    savecsv(a.out/'comparison.csv',[result]);write(a.out/'manifest.json',dict(complete=True,metric=a.metric,result=result,source=str(src)));print(result,flush=True)
if __name__=='__main__':main()
