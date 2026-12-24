"""Independent vLLM E2E generation on the normal production path by default.

No reference substitution.
A paired result is observational, not a proof of Head equivalence.
"""
import argparse
import contextlib
import os
from pathlib import Path
import subprocess
import sys
import time
from lighthead.utils.common import read, write, csvwrite
from lighthead.integration.bootstrap import rn_assumptions_accepted
from .same_state import source_workloads, direct_workloads, requests_for
from .serving_eval import compare, parser as evaluation_parser, resolve_benchmark_defaults
from .divergence import load_trace


def load_run(folder, c, mode, reference):
    folder=Path(folder);cfg=read(folder/'config.json');a=cfg['settings'];z=read(folder/'result.json')
    if (cfg.get('batch_invariant')!=reference or cfg.get('mode')!=mode
        or z.get('head_reference')!=('pytorch_native') or z.get('effective_linear_backend')!=(a.get('linear_backend','marlin')) or z.get('batch_invariant')!=reference or z.get('complete') is not True or z.get('diagnostic_only') is not True
        or z.get('profile') or z.get('mode')!=mode or a['concurrency']!=c or a['tp'] not in (1,2)):
        raise ValueError('invalid deterministic E2E result')
    tokens=read(folder/'tokens.json');texts=read(folder/'texts.json');req=requests_for(a,tokens)
    total=sum(map(len,tokens))
    if not total or z['tokens']!=total or len(texts)!=len(tokens) or any(not isinstance(t,str) for t in texts):
        raise ValueError('invalid generated text/token coverage')
    traces=[];stats=[]
    for rank in range(a['tp']) if cfg.get('trace') else ():
        t,s=load_trace(folder/f'trace_rank{rank}.jsonl',req,tokens);traces.append(t);stats.append(s)
    complete=all(s['complete'] and s['expected']==s['observed']==total and not s['accounting_bad'] for s in stats)
    expected_ms=list(range(1,c+1)) if a['staggered'] else [c]
    missing=[] if mode=='stock' else [m for m in expected_ms if z['coverage'].get(str(m),{}).get('compact_fast',0)<=0]
    if mode=='speed' and z['compact_fast_tokens']<=0:complete=False
    return dict(tokens=tokens,texts=texts,requests=req,traces=traces,stats=stats,complete=complete,missing=missing,result=z,settings=a)


def compare_runs(base,actual):
    if base['requests']!=actual['requests'] or base['settings']!=actual['settings'] or len(base['traces'])!=len(actual['traces']):
        raise ValueError('independent runs differ in workload or engine settings')
    r=compare(base['tokens'],actual['tokens']); first=r.pop('first_differences')
    if not base['traces']:
        text_match=sum(a==b for a,b in zip(base['texts'],actual['texts']))
        complete=bool(base['complete'] and actual['complete'] and not actual['missing'] and not base['missing'])
        status='INCOMPLETE' if not complete else 'PASS' if r['exact'] and text_match==r['total_sequences'] else 'MISMATCH'
        return dict(status=status,**r,exact_text_sequences=text_match,hidden_checked=0,hidden_matching=None,hidden_total=None,
                    hidden_all_equal=None,batch_context_diff=None,first_token_diff_same_hidden=None,
                    compact_fast_tokens=actual['result']['compact_fast_tokens'],attempted_tokens=actual['result']['attempted_tokens'],missing_fast_ms=';'.join(map(str,actual['missing']))),dict(token_diffs=first,first_hidden_diffs=[])
    hidden_checked=hidden_match=batch_context_diff=0;first_hidden=[]
    for i,(req,ids) in enumerate(zip(base['requests'],base['tokens'])):
        first_bad=None
        for j in range(len(ids)):
            k=(req['seed'],len(req['prompt'])-1+j)
            pairs=[(a.get(k),b.get(k)) for a,b in zip(base['traces'],actual['traces'])]
            if not all(p is not None and q is not None for p,q in pairs):continue
            hidden_checked+=1
            bad=[rank for rank,(p,q) in enumerate(pairs) if (p['hidden'],p['dtype'])!=(q['hidden'],q['dtype'])]
            if not bad:hidden_match+=1
            elif first_bad is None:first_bad=dict(sequence=i,seed=req['seed'],position=j,ranks=bad)
            batch_context_diff+=int(any((p['batch'],p['m'],p['shape'])!=(q['batch'],q['m'],q['shape']) for p,q in pairs))
        if first_bad:first_hidden.append(first_bad)
    n=r['total_tokens'];text_match=sum(a==b for a,b in zip(base['texts'],actual['texts']))
    complete=bool(base['complete'] and actual['complete'] and hidden_checked==n and not actual['missing'] and not base['missing'])
    # Classify the first token divergence before downstream hidden states can
    # change as a consequence of different generated tokens.
    same_hidden_first=0
    for d in first:
        i,j=d['sequence'],d['first_diff'];req=base['requests'][i];k=(req['seed'],len(req['prompt'])-1+j)
        pairs=[(a.get(k),b.get(k)) for a,b in zip(base['traces'],actual['traces'])]
        same_hidden_first+=int(all(p is not None and q is not None and (p['hidden'],p['dtype'])==(q['hidden'],q['dtype']) for p,q in pairs))
    status=('INCOMPLETE' if not complete else 'MISMATCH' if same_hidden_first else 'HIDDEN_DIFF' if hidden_match!=n else 'MISMATCH' if not r['exact'] or text_match!=r['total_sequences'] else 'PASS')
    row=dict(status=status,**r,exact_text_sequences=text_match,hidden_checked=hidden_checked,hidden_matching=hidden_match,hidden_total=n,
             hidden_all_equal=hidden_checked==hidden_match==n,batch_context_diff=batch_context_diff,first_token_diff_same_hidden=same_hidden_first,
             compact_fast_tokens=actual['result']['compact_fast_tokens'],attempted_tokens=actual['result']['attempted_tokens'],missing_fast_ms=';'.join(map(str,actual['missing'])))
    return row,dict(token_diffs=first,first_hidden_diffs=first_hidden)


def display_text(text):
    """Keep line breaks; escape terminal control characters for safe viewing only."""
    return ''.join(ch if ch in ('\n','\t') or ch.isprintable() else ascii(ch)[1:-1] for ch in text)


def print_generations(base, actual, name, c, tp, tokenizer=None):
    """Show real, independent vLLM output; comparisons use unmodified strings/IDs."""
    if base['requests']!=actual['requests']:
        raise ValueError('cannot display different requests as a pair')
    if not (len(base['requests'])==len(base['texts'])==len(actual['texts'])==len(base['tokens'])==len(actual['tokens'])):
        raise ValueError('incomplete display coverage')
    label='LightHead' if name.startswith('speed') else 'Stock repeat'
    for i,(req,x,y,a,b) in enumerate(zip(base['requests'],base['texts'],actual['texts'],base['tokens'],actual['tokens']),1):
        print(f'\n{"="*72}\nTP={tp} C={c} | Request {i}/{len(base["requests"])} | seed={req["seed"]} | {name}',flush=True)
        if tokenizer is not None:
            print('--- Prompt (decoded actual input IDs) ---',flush=True)
            print(display_text(tokenizer.decode(req['prompt'],skip_special_tokens=False,clean_up_tokenization_spaces=False)),flush=True)
        print('--- Stock (reference) ---',flush=True)
        print(display_text(x),flush=True)
        print(f'--- {label} ({name}) ---',flush=True)
        print(display_text(y),flush=True)
        text_equal=x==y;token_equal=a==b
        matched=sum(u==v for u,v in zip(a,b));total=max(len(a),len(b))
        print(f'--- Text: {"MATCH" if text_equal else "DIFFERENT"} | Token IDs: {"MATCH" if token_equal else "DIFFERENT"} ({matched}/{total}) ---',flush=True)
        if not token_equal:
            j=next((j for j,(u,v) in enumerate(zip(a,b)) if u!=v),min(len(a),len(b)))
            print(f'First differing token (zero-based): {j}; Stock={a[j] if j<len(a) else "END"}; {label}={b[j] if j<len(b) else "END"}',flush=True)
    print('='*72,flush=True)


def print_reference(run, c, tp, tokenizer=None):
    """Display the completed reference immediately, without implying a match."""
    for i, (req, text) in enumerate(zip(run['requests'], run['texts']), 1):
        print(f'\n--- TP={tp} C={c} | Request {i}/{len(run["requests"])} | seed={req["seed"]} ---', flush=True)
        if tokenizer is not None:
            print('--- Prompt ---', flush=True)
            print(display_text(tokenizer.decode(req['prompt'], skip_special_tokens=False, clean_up_tokenization_spaces=False)), flush=True)
        print('--- Stock (reference; LightHead not compared yet) ---', flush=True)
        print(display_text(text), flush=True)


def last_log_line(path):
    with Path(path).open('rb') as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell()-8192))
        lines=f.read().decode('utf-8', errors='replace').splitlines()
    return next((display_text(x.strip()) for x in reversed(lines) if x.strip()), 'worker starting; no log yet')


def run_worker(config, log_path, show_progress=False, stream=False, label=None, heading_printed=False):
    cmd=[sys.executable,'-u','-m','lighthead.research.serving_eval','--worker',str(config)]
    with Path(log_path).open('w') as log:
        if not show_progress and not stream:
            return subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
        from .stream_demo import OrderedConsoleStream, drain_lines
        import json
        if show_progress:print(f'[generation] Worker log: {log_path}',flush=True)
        console=OrderedConsoleStream(label or ('Stock' if read(config)['mode']=='stock' else 'LightHead'),display_text,heading_printed=heading_printed)
        events=Path(log_path).with_name('stream.jsonl')
        events.touch()
        start=last=time.monotonic()
        with subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT) as proc, \
             Path(log_path).open('r',encoding='utf-8',errors='replace') as live, \
             events.open('r',encoding='utf-8') as ev:
            try:
                while True:
                    rc=proc.poll()
                    # Prioritize text events, and never interleave worker logs with prose.
                    n=drain_lines(ev,lambda line:console.event(json.loads(line)),final=rc is not None) if stream else 0
                    if show_progress and not console.started:
                        n+=drain_lines(live,lambda line:print(display_text(line.rstrip('\r\n')),flush=True),final=rc is not None)
                    now=time.monotonic()
                    if n:last=now
                    if rc is not None:
                        console.break_line();return rc
                    if show_progress and not console.started and now-last>=10:
                        print(f'[progress {now-start:.0f}s] Waiting: {last_log_line(log_path)}',flush=True)
                        last=now
                    time.sleep(.10)
            except BaseException:
                if proc.poll() is None:
                    proc.terminate()
                    try:proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait()
                raise


def aggregate_status(cs, stock_repeats):
    stock=[r for r in cs if r['mode']=='stock'];speed=[r for r in cs if r['mode']=='speed']
    if len(stock)!=stock_repeats-1 or not speed or any(r['status']=='INCOMPLETE' for r in cs):return 'INCOMPLETE'
    if any(r['status']!='PASS' for r in stock):return 'STOCK_NONDETERMINISTIC'
    if any(r['status']=='MISMATCH' for r in speed):return 'MISMATCH'
    if any(r['status']=='HIDDEN_DIFF' for r in speed):return 'HIDDEN_DIFF'
    if any(r['status']!='PASS' for r in speed):return 'INCOMPLETE'
    return 'PASS' if stock else 'PASS_SINGLE_PAIR'


def quiet_workloads(workloads, log):
    """Capture parent-side tokenizer/preflight Python logging for the demo."""
    it=iter(workloads)
    while True:
        with log.open('a',encoding='utf-8') as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
            try:item=next(it)
            except StopIteration:return
        yield item


def print_verdict(row, base, run, *, show_details=True):
    """A match is distinct from sufficient fast-path coverage."""
    n=row['total_tokens'];k=row['matching_token_positions'];t=row['total_sequences'];u=row['exact_text_sequences']
    status=row['status']
    label='LightHead' if row['mode']=='speed' else 'Stock repeat'
    result={'PASS':'EXACT MATCH (PASS)', 'MISMATCH':'NOT IDENTICAL (FAIL)',
            'HIDDEN_DIFF':'HIDDEN STATE DIFFERENCE (FAIL)', 'INCOMPLETE':'INCOMPLETE (NOT PASSED)'}.get(status,status)
    print(f'\n{"="*60}\nRESULT: {result}',flush=True)
    if show_details:
        for i,(x,y,a,b) in enumerate(zip(base['texts'],run['texts'],base['tokens'],run['tokens']),1):
            if t>1 or x!=y or a!=b:
                print(f'Request {i}: '+('IDENTICAL' if x==y and a==b else 'DIFFERENT'),flush=True)
            if a!=b:
                j=next((j for j,(v,w) in enumerate(zip(a,b)) if v!=w),min(len(a),len(b)))
                print(f'  First differing token (0-based): {j}; Stock={a[j] if j<len(a) else "END"}; {label}={b[j] if j<len(b) else "END"}',flush=True)
    print(f'Generated text : {u}/{t} responses identical ({100*u/t:.2f}%)' if t else 'Generated text : no responses',flush=True)
    print(f'Token IDs      : {k}/{n} positions identical ({100*k/n:.2f}%)' if n else 'Token IDs      : no tokens',flush=True)
    if row['mode']=='speed':
        print(f'LightHead acceleration: {"ACTIVE" if row["compact_fast_tokens"]>0 else "NOT USED"} ({row["compact_fast_tokens"]} accelerated tokens; separate from match count)',flush=True)
        if row.get('missing_fast_ms'):print('Missing fast-path M: '+row['missing_fast_ms'],flush=True)
    print('='*60,flush=True)


def visible_gpu_error(tp, value=None):
    # The worker still checks the actual CUDA device count. Avoid initializing
    # CUDA in the controller just to catch the common wrong mask.
    if value is None:return None
    entries=[x.strip() for x in value.split(',') if x.strip()]
    count=len(entries) if entries and all(x!='-1' for x in entries) else 0
    if count!=tp:
        return f'--tp {tp} requires exactly {tp} visible CUDA devices; CUDA_VISIBLE_DEVICES={value!r}. Example: CUDA_VISIBLE_DEVICES='+','.join(map(str,range(tp)))
    return None


def shared_settings(cases):
    """One engine capacity for all C, without altering actual request counts."""
    if not cases:raise ValueError('empty verification workload')
    a=dict(cases[0]);keys=('model','tp','trust_remote_code','linear_backend','gpu_memory_utilization','kv_cache_memory_bytes',
        'sample_k','seed_count','seed_mode','top_p','temperature','rescore_backend','workspace','lighthead_mode','tp2_capacity_policy','tp2_capacity','tp2_assets','tp1_rescore_mode','tp2_query_fallback','tp2_query_mode','tp2_seed_mode','tp2_query_shadow','progressive_base_bits','progressive_refinements','split_int8_high_bits','split_int8_mode','split_int8_tile')
    for b in cases:
        if any(a.get(k)!=b.get(k) for k in keys):raise ValueError('incompatible engine settings across C; use separate verification runs')
    largest=max(b['concurrency'] for b in cases)
    a.update(concurrency=largest,max_m=largest,input_len=max(b['input_len'] for b in cases),
             max_model_len=max(b.get('max_model_len') or max(1024,b['input_len']+max(b['output_len'],b['warmup_output_len'])+32) for b in cases))
    return a


def print_demo_timing(base, run):
    a,b=base['result'],run['result']
    if not (a.get('reference_timing_only') and b.get('reference_timing_only')):return
    path='normal vLLM'
    print(f'Generation time (reference only; {path} + streaming; excludes load/warmup):',flush=True)
    print(f"  Stock     : {a['reference_seconds']:.2f} s | {a['reference_tok_s']:.2f} tok/s",flush=True)
    print(f"  LightHead : {b['reference_seconds']:.2f} s | {b['reference_tok_s']:.2f} tok/s",flush=True)
    print(f"  Relative throughput: {b['reference_tok_s']/a['reference_tok_s']:.3f}x",flush=True)


def execute_reused(out,workloads,stock_repeats,speed_repeats,reference,show_text,stream,show_progress,
                   rows,details,jobs,coverage,statuses,save):
    prepared=[];seen=set()
    for settings,bank in workloads:
        c=settings['concurrency'];tp=settings['tp']
        if c in seen:raise ValueError('duplicate C')
        seen.add(c);folder=out/f'c{c}';folder.mkdir();w=folder/'workload.json';write(w,bank)
        a=dict(settings,workload=str(w),tp_profile=False,max_m=min(c,settings['max_m']))
        prepared.append((c,folder,a))
    engine=shared_settings([a for _,_,a in prepared]);tp=engine['tp']
    error=visible_gpu_error(tp,os.environ.get('CUDA_VISIBLE_DEVICES'))
    if error:raise ValueError(error)
    print(f'[verification] Reuse one engine per mode/repeat: TP={tp}, max C={engine["concurrency"]}; {stock_repeats+speed_repeats} engine starts for all C',flush=True)
    bases={};checks={c:[] for c,_,_ in prepared};tokenizer=None
    if show_text and not stream:
        from lighthead.integration.vllm.workload import load_tokenizer
        tokenizer=load_tokenizer(engine['model'],trust_remote_code=engine.get('trust_remote_code',False))
    for mode,count in [('stock',stock_repeats),('speed',speed_repeats)]:
        for repeat in range(1,count+1):
            name=f'{mode}{repeat}';session=out/'engines'/name;session.mkdir(parents=True)
            paths=[]
            for c,folder,a in prepared:
                root=folder/name;root.mkdir();config=root/'config.json'
                write(config,dict(root=str(root),settings=a,mode=mode,trace=False,shadow=False,verification=True,batch_invariant=reference,
                    show_progress=show_progress,stream=stream))
                paths.append(str(config))
            config=session/'config.json'
            write(config,dict(root=str(session),settings=engine,mode=mode,trace=False,shadow=False,verification=True,batch_invariant=reference,
                show_progress=show_progress,stream=stream,cases=paths))
            print(f'[verification] Starting {name} once; C={[c for c,_,_ in prepared]}',flush=True)
            rc=run_worker(config,session/'worker.log',show_progress,stream=stream,label='Stock' if mode=='stock' else 'LightHead')
            for c,folder,a in prepared:
                root=folder/name
                if not (root/'result.json').is_file():
                    statuses.append(dict(c=c,tp=tp,status='WORKER_FAILED',failed_run=name));continue
                jobs.append(dict(c=c,mode=mode,repeat=repeat,path=str(root.relative_to(out)),returncode=rc,engine_log=str((session/'worker.log').relative_to(out))))
                run=load_run(root,c,mode,reference)
                if mode=='stock' and repeat==1:
                    bases[c]=run
                    if show_text and not stream:print_reference(run,c,tp,tokenizer)
                    continue
                if c not in bases:raise RuntimeError('missing Stock reference')
                base=bases[c];row,diff=compare_runs(base,run);row=dict(c=c,tp=tp,mode=mode,repeat=repeat,**row)
                rows.append(row);details.append(dict(c=c,tp=tp,mode=mode,repeat=repeat,**diff));checks[c].append(row)
                print(f'\nTP={tp} C={c} | {name}',flush=True)
                if show_text and not stream:print_generations(base,run,name,c,tp,tokenizer)
                print_verdict(row,base,run);save()
            if rc:
                save();print(f'RESULT: ERROR (NOT PASSED) — {name} failed. Details: {session}/worker.log',flush=True);return 3
            if any(x['status']=='WORKER_FAILED' for x in statuses):save();return 3
            save()
    for c,_,_ in prepared:
        status=aggregate_status(checks[c],stock_repeats)
        statuses.append(dict(c=c,tp=tp,status=status,stock_repeat_checked=stock_repeats>=2))
        print(f'TP={tp} C={c}: {status}',flush=True)
    save(True)
    passed=sum(x['status'] in ('PASS','PASS_SINGLE_PAIR') for x in statuses)
    print(f'OVERALL: {"ALL CONDITIONS PASSED" if passed==len(statuses) else "NOT ALL CONDITIONS PASSED"} ({passed}/{len(statuses)} concurrency settings)',flush=True)
    return 0 if passed==len(statuses) else 2


def execute(out, workloads, stock_repeats, speed_repeats, reference, show_text=False, stream=False, show_progress=True, trace_hidden=False, demo=False):
    if reference is not None:raise ValueError('removed diagnostic reference')
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    rows=[];details=[];jobs=[];coverage=[];statuses=[]
    def save(complete=False):
        write(out/'manifest.json',dict(complete=complete,diagnostic_only=True,verification='independent_native_e2e',head_reference='pytorch_native',stream=stream,stock_repeats=stock_repeats,trace_hidden=trace_hidden,jobs=jobs))
        csvwrite(out/'accuracy.csv',rows);csvwrite(out/'trace_coverage.csv',coverage);csvwrite(out/'status.csv',statuses)
        write(out/'accuracy.json',dict(complete=complete,passed=complete and bool(statuses) and all(r['status'] in ('PASS','PASS_SINGLE_PAIR') for r in statuses),rows=rows,details=details,coverage=coverage,statuses=statuses,
             stock_repeat_checked=stock_repeats>=2,note='Independent vLLM E2E generations on normal native projection and configured linear backend; upstream numerical nondeterminism can cause text divergence.'+' Hidden-state tracing is optional. Observed result only; demo timing is reference-only.'))
    save()
    if demo:
        workloads=quiet_workloads(workloads,out/'setup.log')
        print('LightHead | Independent vLLM exact-match demo',flush=True)
    else:print(f'[verification] Stock={stock_repeats} LightHead={speed_repeats} | hidden trace={trace_hidden} | path=normal vLLM',flush=True)
    if not demo and not trace_hidden:
        return execute_reused(out,workloads,stock_repeats,speed_repeats,reference,show_text,stream,show_progress,rows,details,jobs,coverage,statuses,save)
    if trace_hidden and not demo:print('[verification] Explicit hidden tracing: isolated engines per C',flush=True)
    for settings,bank in workloads:
        c=settings['concurrency'];tp=settings['tp'];folder=out/f'c{c}';folder.mkdir();w=folder/'workload.json';write(w,bank)
        a=dict(settings,workload=str(w),tp_profile=False,max_m=min(c,settings['max_m']));base=None;cs=[]
        from lighthead.integration.vllm.offline import lengths
        if not demo:print(f'[verification] TP={tp} C={c} | {a["waves"]} wave(s), {a["waves"]*sum(lengths(c,a["output_len"],a["staggered"]))} generated tokens per engine (excluding warmup)',flush=True)
        tokenizer=None
        if show_text:
            if demo:
                with (out/'setup.log').open('a',encoding='utf-8') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    from lighthead.integration.vllm.workload import load_tokenizer
                    tokenizer=load_tokenizer(a['model'],trust_remote_code=a.get('trust_remote_code',False))
                print(f'\nTP={tp} | Concurrency={c}',flush=True)
            else:
                from lighthead.integration.vllm.workload import load_tokenizer
                tokenizer=load_tokenizer(a['model'],trust_remote_code=a.get('trust_remote_code',False))
                print(f'\n=== Independent vLLM E2E verification | TP={tp} C={c} | normal vLLM ===',flush=True)
                if stream and c>1:print('Concurrent generation; later requests are displayed in order without interleaving.',flush=True)
            if stream:
                for i,ids in enumerate(bank['prompts'][c:],1):
                    print(f'\n--- Prompt {i} ---',flush=True)
                    print(display_text(tokenizer.decode(ids,skip_special_tokens=demo,clean_up_tokenization_spaces=False)),flush=True)
        for mode,count in [('stock',stock_repeats),('speed',speed_repeats)]:
            for repeat in range(1,count+1):
                name=f'{mode}{repeat}';root=folder/name;root.mkdir();config=root/'config.json'
                write(config,dict(root=str(root),settings=a,mode=mode,trace=trace_hidden,shadow=False,verification=True,batch_invariant=reference,show_progress=show_progress and not demo,stream=stream,reference_timing=demo))
                if not demo and show_progress:print(f'[generation] TP={tp} C={c}: running {name} (independent vLLM engine)',flush=True)
                label=('Stock' if mode=='stock' else 'LightHead')+ (f' (run {repeat})' if count>1 else '')
                # Show the section heading before initialization, but no startup logs in the demo.
                heading_printed=demo and stream and c==1 and a['waves']==1
                if heading_printed:print(f'\n--- {label} ---',flush=True)
                rc=run_worker(config,root/'worker.log',show_progress and not demo,stream=stream,label=label,heading_printed=heading_printed)
                jobs.append(dict(c=c,mode=mode,repeat=repeat,path=str(root.relative_to(out)),returncode=rc));save()
                if rc:
                    statuses.append(dict(c=c,tp=tp,status='WORKER_FAILED',failed_run=name));save()
                    print(f'\nRESULT: ERROR (NOT PASSED) — {label} failed. Details: {root}/worker.log',flush=True)
                    return 3
                run=load_run(root,c,mode,reference)
                coverage.extend(dict(c=c,tp=tp,run=name,rank=rank,**s) for rank,s in enumerate(run['stats']))
                if base is None:
                    base=run;save()
                    if show_text and not stream:print_reference(base,c,tp,tokenizer)
                    continue
                row,diff=compare_runs(base,run);row=dict(c=c,tp=tp,mode=mode,repeat=repeat,**row)
                rows.append(row);details.append(dict(c=c,tp=tp,mode=mode,repeat=repeat,**diff));cs.append(row);save()
                if show_text and not stream and (mode=='speed' or row['status']!='PASS'):
                    print_generations(base,run,name,c,tp,tokenizer)
                print_verdict(row,base,run)
                if demo and mode=='speed':print_demo_timing(base,run)
        status=aggregate_status(cs,stock_repeats)
        statuses.append(dict(c=c,tp=tp,status=status,stock_repeat_checked=stock_repeats>=2));save()
        if not demo or stock_repeats>1 or speed_repeats>1:
            final_labels={'PASS':'ALL COMPARISONS PASSED','PASS_SINGLE_PAIR':'EXACT MATCH (one Stock run; repeatability not tested)','MISMATCH':'OUTPUTS DIFFER (FAIL)','HIDDEN_DIFF':'HIDDEN STATE DIFFERENCE (FAIL)','STOCK_NONDETERMINISTIC':'STOCK REPEATS DIFFER (FAIL)','INCOMPLETE':'INCOMPLETE (NOT PASSED)'}
            print(f'TP={tp} C={c} final: {final_labels.get(status,status)}',flush=True)

    save(True)
    if len(statuses)>1:
        passed=sum(r['status'] in ('PASS','PASS_SINGLE_PAIR') for r in statuses)
        print(f'\nOVERALL: {"ALL CONDITIONS PASSED" if passed==len(statuses) else "NOT ALL CONDITIONS PASSED"} ({passed}/{len(statuses)} concurrency settings)',flush=True)
    return 0 if statuses and all(r['status'] in ('PASS','PASS_SINGLE_PAIR') for r in statuses) else 2


def shorten_workloads(workloads, waves=None, output_len=None, warmup_output_len=None):
    for original, bank in workloads:
        a=dict(original);c=a['concurrency']
        if waves is not None:
            if waves>a['waves']:raise ValueError('cannot increase source wave count')
            a['waves']=waves
        if output_len is not None:a['output_len']=output_len
        if warmup_output_len is not None:a['warmup_output_len']=warmup_output_len
        if a.get('max_model_len') and a['input_len']+max(a['output_len'],a['warmup_output_len'])>a['max_model_len']:
            raise ValueError('replay token budget exceeds source context limit')
        yield a,dict(bank,prompts=bank['prompts'][:(a['waves']+1)*c])


def main(argv=None, demo=False):
    argv=sys.argv[1:] if argv is None else argv
    replay=any(x=='--from-run' or x.startswith('--from-run=') for x in argv)
    if replay:
        p=argparse.ArgumentParser(description=__doc__);p.add_argument('--from-run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--batch-sizes',type=int,nargs='+');p.add_argument('--assume-rn',action='store_true');p.add_argument('--stock-repeats',type=int,default=1);p.add_argument('--speed-repeats',type=int,default=1)
    else:
        p=evaluation_parser(True);p.description=__doc__;p.set_defaults(stock_repeats=1,waves=1,output_len=128,warmup_output_len=16,max_model_len=1024)
        next(x for x in p._actions if x.dest=='max_model_len').help='default: 1024 for independent E2E verification'
    if replay:
        p.add_argument('--waves',type=int,help='Use only the first N source waves')
        p.add_argument('--output-len',type=int,help='Override source output token budget')
        p.add_argument('--warmup-output-len',type=int,help='Override source warmup budget')
    p.add_argument('--trace-hidden',action='store_true',help='Optional expensive hidden-state SHA-256 diagnosis')
    p.add_argument('--show-text',action='store_true',help='Print actual Stock and LightHead text pairs in full, after independent generation')
    p.add_argument('--stream',action='store_true',help='Stream real incremental vLLM text during decode')
    p.add_argument('--quiet',action='store_true',help='Suppress live worker logs (not streaming output)')
    a=p.parse_args(argv)
    if not replay:
        error=visible_gpu_error(a.tp,os.environ.get('CUDA_VISIBLE_DEVICES'))
        if error:p.error(error)
    if min(a.stock_repeats,a.speed_repeats)<1:p.error('positive Stock and LightHead repeat counts required')
    if not(a.assume_rn or rn_assumptions_accepted()):p.error('explicit conditional RN assumptions required')
    if replay:
        if any(x is not None and x<1 for x in (a.waves,a.output_len,a.warmup_output_len)):p.error('positive replay overrides required')
        workloads=shorten_workloads(source_workloads(a.from_run,a.batch_sizes),a.waves,a.output_len,a.warmup_output_len)

    else:
        if a.model is None or a.out is None:p.error('--model and --out required')
        resolve_benchmark_defaults(a)
        if not all(1<=c<=a.max_m<=64 for c in a.batch_sizes) or min(a.waves,a.input_len,a.output_len,a.warmup_output_len)<1:p.error('invalid workload')
        if a.tp_profile:p.error('profiling is not permitted for E2E accuracy')
        if not (1<=a.sample_k<=a.seed_count<=256 and a.seed_count*a.max_m<=2048 and 0<a.top_p<=1 and 0<a.temperature<float('inf') and (a.max_model_len is None or a.max_model_len>=a.input_len+max(a.output_len,a.warmup_output_len))):p.error('invalid sampling/length settings')
        if a.tp!=2 and (a.tp2_assets or a.tp2_capacity or a.tp2_capacity_policy!='reference'):p.error('TP2 options require --tp 2')
        if a.tp2_assets and not (a.tp2_assets/'manifest.json').is_file():p.error('missing rank assets manifest')
        if a.tp2_capacity and a.tp2_capacity<max(a.sample_k,max(a.batch_sizes)*a.seed_count):p.error('TP2 capacity too small for seed union')
        from lighthead.native.lt_backend.workspace import resolve_workspace
        try:a.workspace=resolve_workspace(a.workspace,a.tp)
        except ValueError as exc:p.error(str(exc))
        workloads=direct_workloads(a)
    return execute(a.out,workloads,a.stock_repeats,a.speed_repeats,None,show_text=a.show_text or a.stream,stream=a.stream,show_progress=not a.quiet and not demo,trace_hidden=a.trace_hidden,demo=demo)
