"""Development-only paired trace on the public TP1/TP2 path. No profiler.
Timing is deliberately invalid; trace and shadow runs are separate from benchmarks.
"""
import argparse
import functools
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from lighthead.utils.common import write, csvwrite
from lighthead.integration.runtime_compat import StockReferenceWorkerExtension

EXTENSION_CLASS = 'lighthead.research.divergence.TraceWorkerExtension'


class TraceWorkerExtension(StockReferenceWorkerExtension):
    def lighthead_tp1_flush_diagnostics(self, reset=False):
        from lighthead.integration.vllm.live import flush_worker
        return flush_worker(bool(reset))

    def lighthead_tp2_flush_diagnostics(self, reset=False):
        from lighthead.integration.tensor_parallel.live import flush_worker
        return flush_worker(self, bool(reset))

    def lighthead_install_trace(self, root, shadow):
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
        rank = get_tensor_model_parallel_rank()
        install(Path(root) / f'trace_rank{rank}.jsonl', bool(shadow), get_tensor_model_parallel_world_size())
        return dict(rank=rank, shadow=bool(shadow))


def install(path, shadow, tp):
    import torch
    import torch.distributed as dist
    from vllm.distributed import get_tp_group
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    old = GPUModelRunner.sample
    native_sample = Sampler.sample
    if getattr(old, '_lh_trace', False):
        raise RuntimeError('trace already installed')
    step = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    # Each worker writes its own file; never append stale traces.
    path.touch(exist_ok=False)
    def append(rec):
        with path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec, separators=(',', ':'))+'\n')

    def context(sampler, ib, inds):
        # Seeded, neutral, one-logit-per-request workload. The Native sampler
        # is called with the same live sampling state; verify the relevant
        # row mapping, inputs, seed, sampling parameters and position did not
        # change while the public path ran. No RNG reseeding or second forward.
        st = sampler.sampling_states
        idx = ib.idx_mapping_np
        tensors = (ib.logits_indices, ib.expanded_idx_mapping, ib.idx_mapping,
                   ib.positions[inds], ib.input_ids[inds], ib.expanded_local_pos,
                   ib.seq_lens, ib.cu_num_logits,
                   st.seeds.gpu[ib.expanded_idx_mapping.long()],
                   sampler.req_states.prefill_len.gpu[ib.idx_mapping.long()])
        blobs = tuple((str(t.dtype), tuple(t.shape), t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()) for t in tensors)
        host = (idx.tobytes(), ib.seq_lens_cpu_upper_bound.numpy().tobytes(),
                tuple((int(st.top_k.np[i]), float(st.top_p.np[i]), float(st.temperature.np[i]),
                       float(st.min_p.np[i]), bool(st.seeds_set[i])) for i in idx),
                bool(sampler.use_fp64_gumbel))
        return blobs, host

    @functools.wraps(old)
    @torch.inference_mode()
    def sample(self, hidden_states, input_batch, grammar_output):
        nonlocal step
        if torch.cuda.is_current_stream_capturing():
            return old(self, hidden_states, input_batch, grammar_output)
        ib = input_batch; step += 1
        rec = dict(step=step, shadow_requested=shadow)
        x = None; inds = None; before = None
        try:
            inds = ib.logits_indices; mapping = ib.expanded_idx_mapping; m = inds.numel()
            if (m != ib.num_reqs or mapping.numel() != m or ib.num_draft_tokens != 0 or hidden_states.ndim != 2
                    or grammar_output is not None or type(self.sampler) is not Sampler):
                raise ValueError('unsupported sample geometry')
            x = hidden_states[inds].contiguous().clone()
            raw = x.view(torch.uint8).cpu().numpy()
            seed = self.sampler.sampling_states.seeds.gpu[mapping.long()].cpu().tolist()
            pos = ib.positions[inds].cpu().tolist(); inp = ib.input_ids[inds].cpu().tolist()
            if shadow: before = context(self.sampler, ib, inds)
            rec.update(m=m, shape=list(hidden_states.shape), dtype=str(x.dtype), rows=[
                dict(seed=int(seed[i]), pos=int(pos[i]), input=int(inp[i]), hidden=hashlib.sha256(raw[i].tobytes()).hexdigest()) for i in range(m)])
        except (AttributeError, IndexError, TypeError, ValueError) as e:
            rec['unsupported'] = str(e); x = None
        try:
            result = old(self, hidden_states, ib, grammar_output)
            out, ns, nr = result
            if x is not None:
                ids = out.sampled_token_ids.reshape(-1).cpu().tolist()
                nss = ns.reshape(-1).cpu().tolist(); nrs = nr.reshape(-1).cpu().tolist()
                if not len(ids) == len(nss) == len(nrs) == len(rec['rows']):
                    rec['unsupported'] = 'sample output shape differs'; x = None
                else:
                    for row, token, n, r in zip(rec['rows'], ids, nss, nrs):
                        row.update(token=int(token), sampled=int(n), rejected=int(r))
            if shadow:
                # Every TP rank votes before entering the full-head collective.
                # Only supported seeded one-logit-per-request benchmark states
                # are used; no extra reference on the trace-only path.
                ok = x is not None
                if ok:
                    # Compare bytes, not floating-point equality (NaNs and signed
                    # zero are also covered). The reference consumes the snapshot.
                    try:
                        same_hidden = torch.equal(x.view(torch.uint8), hidden_states[ib.logits_indices].contiguous().view(torch.uint8))
                        same_context = before == context(self.sampler, ib, ib.logits_indices)
                        rec['shadow_input_equal'] = bool(same_hidden and same_context)
                    except (AttributeError, IndexError, TypeError, ValueError, RuntimeError) as e:
                        # Do not leave a TP peer waiting in the reference collective.
                        rec['shadow_input_equal'] = False
                        rec['context_error'] = repr(e)
                    ok = rec['shadow_input_equal']
                if tp == 2:
                    flag = torch.tensor([int(ok)], device=hidden_states.device, dtype=torch.int32)
                    dist.all_reduce(flag, group=get_tp_group().device_group)
                    ok = int(flag.item()) == 2
                if ok:
                    ref = self.model_state.compute_sample_logits(x)
                    rt, rf = native_sample(self.sampler, ref.clone(), ib.expanded_idx_mapping, ib.idx_mapping,
                        ib.idx_mapping_np, ib.positions[inds], ib.input_ids[inds], ib.expanded_local_pos,
                        ib.seq_lens_cpu_upper_bound.numpy(), return_logprobs=False)
                    ref_ids = rt.reshape(-1).cpu().tolist()
                    if len(ref_ids) != len(ids):
                        raise RuntimeError('shadow output shape differs')
                    rns, rnr = get_num_sampled_and_rejected(ib.seq_lens.new_ones(ib.num_reqs), ib.seq_lens,
                        ib.cu_num_logits, ib.idx_mapping, self.sampler.req_states.prefill_len.gpu)
                    rec['shadow_checked'] = True
                    rec['accounting_bad'] = int(not torch.equal(ns, rns)) + int(not torch.equal(nr, rnr))
                    for row, t in zip(rec['rows'], ref_ids): row['native_token'] = int(t)
                    rec['shadow_bad'] = sum(a != b for a, b in zip(ids, ref_ids))
                    # Preserve first counterexample per rank; continue to obtain
                    # coverage rather than disrupting the paired run.
                    if rec['shadow_bad'] or rec['accounting_bad']:
                        dump = path.with_suffix('.mismatch.pt')
                        if not dump.exists():
                            torch.save(dict(hidden=x.cpu(), logits=ref.cpu(), filtered=rf.cpu(), rows=rec['rows'],
                                token=out.sampled_token_ids.cpu(), native_token=rt.cpu(), step=step), dump)
                else: rec['shadow_checked'] = False
        except BaseException as e:
            rec['error'] = repr(e); append(rec); raise
        append(rec)
        return result
    sample._lh_trace = True
    GPUModelRunner.sample = sample


def load_trace(path, requests, tokens):
    expected = {(r['seed'], len(r['prompt'])-1+j): (int(t), int(r['prompt'][-1] if j == 0 else ids[j-1]))
                for r, ids in zip(requests, tokens) for j, t in enumerate(ids)}
    seen = {}; counts = Counter()
    with path.open() as f:
        for line in f:
            rec = json.loads(line)
            counts['calls'] += 1
            if rec.get('error') or rec.get('unsupported'):
                counts['unsupported_calls'] += 1; continue
            rows = rec['rows']; batch = [(r['seed'], r['pos'], r['input']) for r in rows]
            hashes = [r['hidden'] for r in rows]
            counts['accounting_bad'] += rec.get('accounting_bad', 0)
            for row in rows:
                key = (row['seed'], row['pos'])
                if key not in expected or row['sampled'] != 1: continue
                if key in seen:
                    counts['duplicate'] += 1; continue
                seen[key] = dict(row, batch=batch, hashes=hashes, shape=rec['shape'], dtype=rec['dtype'], m=rec['m'], step=rec['step'], same_input_verified=rec.get('shadow_input_equal') is True and rec.get('shadow_checked') is True)
                counts['api_bad'] += row['token'] != expected[key][0]
                counts['input_bad'] += row['input'] != expected[key][1]
                if 'native_token' in row:
                    counts['shadow_checked'] += 1
                    if rec.get('shadow_input_equal') is True: counts['same_input_checked'] += 1
                    else: counts['same_input_bad'] += 1
                    counts['shadow_bad'] += row['token'] != row['native_token']
                elif rec['shadow_requested']:
                    counts['shadow_missing'] += 1
                    if rec.get('shadow_input_equal') is False: counts['same_input_bad'] += 1
    counts['expected'] = len(expected); counts['observed'] = len(seen)
    for k in ('unsupported_calls','duplicate','api_bad','input_bad','shadow_checked','shadow_bad','shadow_missing','accounting_bad','same_input_checked','same_input_bad'): counts[k] += 0
    complete = len(seen) == len(expected) and not any(counts[k] for k in ('unsupported_calls','duplicate','api_bad','input_bad','shadow_missing'))
    return seen, dict(counts, complete=complete)


def first_differences(a, b, requests, ta, tb):
    if not len(a) == len(b) == len(requests): raise ValueError('request count mismatch')
    diffs = []
    for i, (u, v, r) in enumerate(zip(a, b, requests)):
        j = next((j for j, (x, y) in enumerate(zip(u, v)) if x != y), None)
        if j is None and len(u) != len(v): j = min(len(u), len(v))
        if j is None: continue
        k = (r['seed'], len(r['prompt'])-1+j); p = ta.get(k); q = tb.get(k)
        if p is None or q is None: kind = 'untraced'
        elif any(z.get('native_token', z['token']) != z['token'] for z in (p, q)): kind = 'same_state_native_mismatch'
        elif p['input'] != q['input']: kind = 'input_token_diff'
        elif p['hidden'] != q['hidden']: kind = 'hidden_diff'
        elif (p['batch'],p['shape'],p['dtype']) != (q['batch'],q['shape'],q['dtype']): kind = 'batch_context_diff'
        elif p['hashes'] != q['hashes']: kind = 'other_rows_hidden_diff'
        else: kind = 'same_head_inputs_token_diff'
        diffs.append(dict(sequence=i, seed=r['seed'], first_diff=j, kind=kind, a_token=u[j] if j<len(u) else None,
                          b_token=v[j] if j<len(v) else None, a_m=p['m'] if p else None, b_m=q['m'] if q else None,
                          a_native=p.get('native_token') if p else None, b_native=q.get('native_token') if q else None))
    return diffs


def report(root):
    root = Path(root); manifest = json.loads((root/'manifest.json').read_text()); coverage=[]; differences=[]
    source_comparisons=[]
    source=Path(manifest['source_run']) if manifest.get('source_run') else None
    source_jobs=json.loads((source/'manifest.json').read_text())['jobs'] if source else []
    import itertools
    from .serving_eval import compare,compare_reference_precision
    for c in sorted({j['c'] for j in manifest['jobs']}):
        jobs = [j for j in manifest['jobs'] if j['c']==c and j['returncode']==0]
        if not jobs: continue
        runs={};results={}
        for j in jobs:
            folder=root/j['path']; cfg=json.loads((folder/'config.json').read_text())['settings']
            bank=json.loads(Path(cfg['workload']).read_text())['prompts']; req=[dict(seed=cfg['seed']+i,prompt=p) for i,p in enumerate(bank) if i>=c]
            tokens=json.loads((folder/'tokens.json').read_text()); assert len(tokens)==len(req)
            traces={}
            for rank in range(cfg['tp']):
                trace, stats=load_trace(folder/f'trace_rank{rank}.jsonl',req,tokens)
                row=dict(c=c,run=j['name'],rank=rank,**stats); coverage.append(row); print('TRACE',row,flush=True); traces[rank]=trace
            runs[j['name']]=(tokens,req,traces)
            results[j['name']]=json.loads((folder/'result.json').read_text())
            if source:
                timed=next((x for x in source_jobs if x['c']==c and x['mode']==j['mode'] and x['repeat']==j['repeat']),None)
                if timed is None:
                    timed=next(x for x in source_jobs if x['c']==c and x['mode']==j['mode'] and x['repeat']==1)
                timed_folder=source/timed['path']
                timed_result=json.loads((timed_folder/'result.json').read_text())
                # Older timed runs lack the effective precision contract.
                contract_recorded=timed_result.get('reference_precision') is not None
                if contract_recorded:
                    compare_reference_precision(timed_result,results[j['name']])
                    if timed_result.get('reference_only')!=results[j['name']].get('reference_only'):
                        raise ValueError('timed and traced reference initialization differ')
                timed_tokens=json.loads((timed_folder/'tokens.json').read_text())
                pair=compare(timed_tokens,tokens)
                source_comparisons.append(dict(c=c,run=j['name'],timed_run=timed['path'],
                    precision_recorded=contract_recorded,**pair))
                print('SOURCE',c,j['name'],pair['matching_token_positions'], '/',pair['total_tokens'],flush=True)
        for a,b in itertools.combinations(runs,2):
            compare_reference_precision(results[a],results[b])
            u,req,ta=runs[a];v,other,tb=runs[b];assert req==other
            for rank in ta:
                ds=first_differences(u,v,req,ta[rank],tb[rank]); print('PAIR',c,a,b,rank,dict(Counter(d['kind'] for d in ds)),flush=True)
                differences.extend(dict(c=c,a=a,b=b,rank=rank,**d) for d in ds)
    write(root/'divergence.json',dict(coverage=coverage,first_differences=differences,source_comparisons=source_comparisons,complete=manifest['complete'],note='Trace alters execution timing. Shadow mismatches require investigation; no mismatch is not an all-input proof.'))
    if coverage:csvwrite(root/'trace_coverage.csv',coverage)
    if differences:csvwrite(root/'first_diffs.csv',differences)
    else:(root/'first_diffs.csv').write_text('c,a,b,rank,sequence,seed,first_diff,kind,a_token,b_token,a_m,b_m,a_native,b_native\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--from-run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--batch-sizes',type=int,nargs='+',required=True);p.add_argument('--stock-repeats',type=int,default=2);p.add_argument('--speed-repeats',type=int,default=2)
    p.add_argument('--shadow',action='store_true',help='also compare same-state Native sampling on speed runs (extra GPU work)')
    a=p.parse_args();base=a.from_run.resolve();out=a.out.resolve();man=json.loads((base/'manifest.json').read_text())
    if man.get('complete') is not True or min(a.stock_repeats,a.speed_repeats)<1:p.error('complete source run and positive repeat counts required')
    out.mkdir(parents=True,exist_ok=False);jobs=[]
    def save(complete=False):write(out/'manifest.json',dict(complete=complete,jobs=jobs,diagnostic_only=True,source_run=str(base)))
    save()
    for c in sorted(set(a.batch_sizes)):
        src=next((j for j in man['jobs'] if j['c']==c and j['mode']=='stock' and j['repeat']==1),None)
        if src is None:p.error(f'C={c} not in source run')
        settings=json.loads((base/src['path']/'config.json').read_text())['settings'];settings['tp_profile']=False
        for mode,count in [('stock',a.stock_repeats),('speed',a.speed_repeats)]:
            for repeat in range(1,count+1):
                name=f'{mode}{repeat}';folder=out/f'c{c}'/name;folder.mkdir(parents=True);cfg=folder/'config.json'
                write(cfg,dict(root=str(folder),settings=settings,mode=mode,trace=True,shadow=a.shadow and mode=='speed'))
                with (folder/'worker.log').open('w') as log:
                    r=subprocess.run([sys.executable,'-u','-m','lighthead.research.serving_eval','--worker',str(cfg)],stdout=log,stderr=subprocess.STDOUT)
                jobs.append(dict(c=c,name=name,mode=mode,repeat=repeat,path=str(folder.relative_to(out)),returncode=r.returncode));save()
                if r.returncode:raise RuntimeError(f'diagnostic run failed: {folder}/worker.log')
                print('[trace completed]',c,name,flush=True)
    save(True);report(out)

if __name__=='__main__':main()
