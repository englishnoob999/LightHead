"""CPU-only comparisons of output IDs and actual worker traces."""
import csv,json,itertools
from pathlib import Path
from collections import Counter

def first_diff(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None if len(a)==len(b) else min(len(a),len(b)))

def read_trace(path,requests,outputs):
    # Requests are (seed, prompt IDs). Position is the actual sampling input position.
    if not path.is_file():return {},dict(available=False,complete=False)
    expected={(r['seed'],len(r['prompt'])-1+i):t for r,ids in zip(requests,outputs) for i,t in enumerate(ids)}
    expected_input={(r['seed'],len(r['prompt'])-1+i):(r['prompt'][-1] if i==0 else ids[i-1]) for r,ids in zip(requests,outputs) for i in range(len(ids))}
    found={};dupes=0;unsupported=0;hist=Counter();attempts=Counter();batch_bad=0;shadow_checked=0;shadow_bad=0;shadow_missing=0
    for line in path.read_text().splitlines():
        z=json.loads(line)
        if 'unsupported' in z or 'runner_error' in z:unsupported+=1;continue
        batch=tuple((r['seed'],r['pos'],r['input']) for r in z['rows'])
        whole=tuple(r['hidden'] for r in z['rows'])
        for row in z['rows']:
            key=(row['seed'],row['pos'])
            if key not in expected or row.get('sampled')!=1:continue
            if key in found:dupes+=1;continue
            found[key]=dict(row,m=z['m'],batch=batch,batch_hidden=whole,shape=z['hidden_shape'],dtype=z['hidden_dtype'],step=z['step'],optimized_attempt=z['optimized_attempt'])
            hist[str(z['m'])]+=1;attempts[str(z['m'])]+=bool(z['optimized_attempt'])
            if z['optimized_attempt']:
                if z.get('shadow_checked') is True and 'native_token' in row:
                    shadow_checked+=1;shadow_bad+=row['native_token']!=row['token']
                else:shadow_missing+=1
    wrong=sum(found[k].get('token')!=expected[k] for k in found)
    wrong_input=sum(found[k].get('input')!=expected_input[k] for k in found)
    complete=len(found)==len(expected) and not dupes and not wrong and not wrong_input and not unsupported and not shadow_missing and not shadow_bad
    return found,dict(available=True,complete=complete,expected=len(expected),observed=len(found),duplicate=dupes,api_token_bad=wrong,trace_input_bad=wrong_input,unsupported_calls=unsupported,m_hist=dict(hist),attempted_token_hist=dict(attempts),shadow_checked=shadow_checked,shadow_bad=shadow_bad,shadow_missing=shadow_missing)

def compare_pair(a,b,requests,ta=None,tb=None):
    if len(a)!=len(b) or len(a)!=len(requests):raise ValueError('request count mismatch')
    ta=ta or {};tb=tb or {};diff=[];stats=Counter();matched=0;total=0
    for i,(x,y,r) in enumerate(zip(a,b,requests)):
        matched+=sum(u==v for u,v in zip(x,y));total+=max(len(x),len(y));d=first_diff(x,y)
        end=min(len(x),len(y)) if d is None else min(d+1,len(x),len(y))
        first_hidden=None;first_batch=None;first_full_hidden=None
        for j in range(end):
            key=(r['seed'],len(r['prompt'])-1+j);p=ta.get(key);q=tb.get(key)
            if p is None or q is None:continue
            stats['prefix_trace_pairs']+=1
            same_batch=(p['batch']==q['batch'] and p['shape']==q['shape'] and p['dtype']==q['dtype'])
            same_hidden=p['hidden']==q['hidden']
            same_full=same_batch and p['batch_hidden']==q['batch_hidden']
            stats['prefix_batch_equal']+=same_batch;stats['prefix_hidden_equal']+=same_hidden;stats['prefix_full_hidden_equal']+=same_full
            if not same_batch and first_batch is None:first_batch=j
            if not same_hidden and first_hidden is None:first_hidden=j
            if not same_full and first_full_hidden is None:first_full_hidden=j
        if d is None:continue
        key=(r['seed'],len(r['prompt'])-1+d);p=ta.get(key);q=tb.get(key)
        if p is None or q is None:kind='untraced_or_length'
        elif any(t.get('optimized_attempt') and t.get('native_token') is not None and t['native_token']!=t['token'] for t in (p,q)):kind='local_native_token_diff'
        elif p['input']!=q['input']:kind='input_token_diff'
        elif p['hidden']!=q['hidden']:kind='hidden_diff'
        elif p['batch']!=q['batch'] or p['shape']!=q['shape'] or p['dtype']!=q['dtype']:kind='batch_context_diff'
        elif p['batch_hidden']!=q['batch_hidden']:kind='other_rows_hidden_diff'
        else:kind='same_head_inputs_token_diff'
        stats[kind]+=1
        diff.append(dict(request=i,seed=r['seed'],first_diff=d,a_token=x[d] if d<len(x) else None,b_token=y[d] if d<len(y) else None,kind=kind,first_hidden_diff=first_hidden,first_batch_diff=first_batch,first_full_hidden_diff=first_full_hidden,a_m=p['m'] if p else None,b_m=q['m'] if q else None,a_attempt=p['optimized_attempt'] if p else None,b_attempt=q['optimized_attempt'] if q else None,a_step=p['step'] if p else None,b_step=q['step'] if q else None,a_native=p.get('native_token') if p else None,b_native=q.get('native_token') if q else None))
    return dict(exact=len(a)-len(diff),requests=len(a),matching_tokens=matched,total_tokens=total,**stats),diff

def fixed_check(trace,requests,outputs,c):
    # Verify every measured decode sample really had C rows and fixed ordered seed/position membership.
    expected=0;bad=0;orders={};changed_order=0
    for i,(r,ids) in enumerate(zip(requests,outputs)):
        wave=i//c;group=requests[wave*c:(wave+1)*c];wanted={g['seed'] for g in group}
        for j in range(1,len(ids)):
            expected+=1;p=trace.get((r['seed'],len(r['prompt'])-1+j))
            if p is None or p['m']!=c or {k[0] for k in p['batch']}!=wanted or any(k[1]!=len(r['prompt'])-1+j for k in p['batch']):bad+=1;continue
            order=tuple(k[0] for k in p['batch']);old=orders.setdefault(wave,order)
            if order!=old:changed_order+=1
    return dict(expected_decode_rows=expected,bad_decode_rows=bad,order_changed_rows=changed_order,fixed_verified=expected>0 and bad==0 and changed_order==0)

def report(root):
    root=Path(root);manifest=json.loads((root/'manifest.json').read_text());requests=manifest['requests'];runs=[];summaries=[];diffs=[]
    for name in manifest['runs']:
        p=root/name/'tokens.json'
        if not p.is_file():
            trace_path=root/name/'trace.jsonl'
            if trace_path.is_file():
                errors=[]
                with trace_path.open() as f:
                    for line in f:
                        z=json.loads(line)
                        if z.get('runner_error') or z.get('shadow_bad') or z.get('accounting_bad') or (z.get('optimized_attempt') and z.get('unsupported')):errors.append(z)
                print('INCOMPLETE RUN',name,'diagnostic_errors=',len(errors))
                if errors:
                    (root/name/'trace_errors.json').write_text(json.dumps(errors,indent=2))
            continue
        ids=json.loads(p.read_text());trace,coverage=read_trace(root/name/'trace.jsonl',requests,ids)
        row=dict(run=name,**coverage)
        if manifest['schedule']=='fixed':
            row.update(fixed_check(trace,requests,ids,manifest['concurrency']))
            row['fixed_verified']=row['fixed_verified'] and coverage['complete']
        summaries.append(row);runs.append((name,ids,trace,coverage.get('complete',False)));print('TRACE',row)
    pairs=[]
    for (n,a,ta,ca),(m,b,tb,cb) in itertools.combinations(runs,2):
        s,d=compare_pair(a,b,requests,ta,tb);s=dict(a=n,b=m,both_trace_complete=ca and cb,**s);pairs.append(s);diffs.extend(dict(a=n,b=m,both_trace_complete=ca and cb,**z) for z in d);print('PAIR',s)
    for filename,rows in [('pairs.csv',pairs),('first_diffs.csv',diffs),('trace_coverage.csv',summaries)]:
        with (root/filename).open('w',newline='') as f:
            if rows:
                fields=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    return pairs

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('roots',nargs='+');a=p.parse_args()
    for root in a.roots:print('\n===',root,'===');report(root)
if __name__=='__main__':main()
