import argparse, csv, json, os, random, statistics, time, urllib.request

def request(url,prompt,seed,a,out):
    payload=dict(model='lighthead-model',prompt=prompt,max_tokens=out,seed=seed,
                 temperature=a.temperature,top_p=a.top_p,top_k=a.sample_k,
                 min_p=0.,repetition_penalty=1.,frequency_penalty=0.,presence_penalty=0.,
                 ignore_eos=True,stream=True,stream_options={'include_usage':True},
                 add_special_tokens=False,return_token_ids=True,skip_special_tokens=False)
    req=urllib.request.Request(url+'/v1/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    begin=time.perf_counter();first=last=None;ids=[];usage=None;done=False
    with urllib.request.urlopen(req,timeout=a.request_timeout) as response:
        for line in response:
            if not line.startswith(b'data:'):continue
            raw=line[5:].strip()
            if raw==b'[DONE]':done=True;break
            d=json.loads(raw)
            if d.get('error'):raise RuntimeError(str(d['error']))
            if d.get('usage'):usage=d['usage']
            for choice in d.get('choices',[]):
                chunk=choice.get('token_ids') or []
                if chunk:
                    now=time.perf_counter();first=now if first is None else first;last=now;ids.extend(chunk)
    elapsed=time.perf_counter()-begin
    if not done or not usage or usage.get('completion_tokens')!=out or usage.get('prompt_tokens')!=len(prompt) or len(ids)!=out or first is None:
        raise RuntimeError(f'incomplete generation: {usage}, ids={len(ids)}, done={done}')
    return dict(tokens=out,token_ids=ids,elapsed=elapsed,ttft_ms=(first-begin)*1000,tpot_ms=(last-first)*1000/max(out-1,1))


