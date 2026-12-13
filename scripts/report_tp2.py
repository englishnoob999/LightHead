#!/usr/bin/env python3
"""Read TP2 run roots; distinguish audit evidence, paired sequence agreement and speed.

New runs flush worker counters outside timed waves and reset after warmup.
Legacy runs may contain periodic snapshots and include warmup.
No GPU dependencies; no changes to benchmark outputs.
"""
import argparse
import csv
import json
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text())


def report_public(root, manifest):
    print(f'\n{root} public-plugin complete={manifest.get("complete")}')
    for job in manifest['jobs']:
        path=root/job['path']
        result=read_json(path/'result.json')
        config=read_json(path/'config.json')['settings']
        if config['tp']!=2:continue
        engine=read_json(path/'engine_args.json')
        mode=job['mode'];c=job['c'];n=result['attempted_tokens']
        fast=result['compact_fast_tokens'];total=result['tokens']
        print(f'C={c} {mode} repeat={job["repeat"]} tok/s={result["tok_s"]:.2f} '
              f'fast={fast}/{n} attempted={n}/{total} max_model_len={engine["max_model_len"]} '
              f'profile={result.get("profile",False)} native_hits={result.get("native_cache_hit_ms",[])} '
              f'native_fresh={result.get("native_fresh_ms",[])}')
        for rank in (0,1):
            d=read_json(path/f'rank{rank}.json');meta=d['meta']
            print(f'  rank{rank} policy={meta.get("tp2_capacity_policy","-")} '
                  f'asset={meta.get("asset_source","-")} caps={meta.get("caps",{})} '
                  f'qualified={meta.get("collective_graph_shapes",[])} '
                  f'memory_MiB={meta.get("additional_bytes",0)/2**20:.1f}')
            for label, metrics in sorted(meta.get('profile',{}).items()):
                print('    PROFILE',label,' '.join(f'{name}={v["mean_us"]:.1f}/{v["p95_us"]:.1f}us(mean/p95,n={v["count"]})' for name,v in sorted(metrics.items())))
            for m,shape in sorted(d['shapes'].items(),key=lambda item:int(item[0])):
                print(f'    M={m:>2} fast={shape.get("global_fast",0)} fallback={shape.get("global_fallback",0)} '
                      f'cap={shape.get("cap","-")} seed={shape.get("seed_cap","-")} wire={shape.get("packet_cap","-")} '
                      f'full_algo={shape.get("qualification",{}).get("full_algo",{}).get("attrs",{})}')


def report(root):
    if (root/'manifest.json').is_file():
        meta=read_json(root/'manifest.json')
        if 'jobs' in meta:
            report_public(root,meta);return
    manifests = [root / 'manifest.json'] if (root / 'manifest.json').exists() else sorted(root.glob('evaluations/*/manifest.json'))
    for manifest in manifests:
        meta = read_json(manifest)
        if 'results' not in meta:
            continue
        print(f'\n{manifest.parent} complete={meta.get("complete")} strategy={meta.get("tp_strategy")} staggered={meta.get("staggered")}')
        for failure in meta.get('failures', []):
            print('FAILED', failure)
        for job in meta['results']:
            path = Path(job['path'])
            if job.get('tp') != 2 or not (path / 'comparison.csv').exists():
                continue
            with (path / 'comparison.csv').open() as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                mode = row['mode']; attempts = int(row.get('rank0_attempted') or 0)
                fast = int(row.get('global_fast') or 0)
                fraction = f'{100*fast/attempts:.2f}%' if attempts else '-'
                print(f'C={job["m"]} {mode:5} tok/s={float(row["tok_s"]):.2f} '
                      f'ratio={float(row["speedup"]):.4f} audit_bad={row["audit_bad"]} '
                      f'sequences={row["exact_sequences"]}/{row["total_sequences"]} '
                      f'tokens={row["matching_token_positions"]}/{row["total_tokens"]} '
                      f'fast={fraction} fallback={row.get("global_fallback")} scope={row.get("diagnostic_scope","legacy_snapshot")}')
                if mode == 'stock' and not meta.get('tp_profile'):
                    continue
                for rank in (0,1):
                    data = read_json(path / mode / f'rank{rank}.json')
                    extra = data['meta'].get('additional_bytes')
                    memory = f'{extra/2**20:.1f} MiB' if extra is not None else '-'
                    print(f'  rank{rank} extra_mem={memory} sampler_graphs={data["meta"].get("sampler_graphs", "-")}')
                    for label, metrics in data['meta'].get('profile',{}).items():
                        print('    PROFILE',label,' '.join(f'{name}={v["mean_us"]:.1f}/{v["p95_us"]:.1f}us(mean/p95,n={v["count"]})' for name,v in sorted(metrics.items())))
                    for m, shape in sorted(data['shapes'].items(), key=lambda item: int(item[0])):
                        print(f'    M={m:>2} audited={shape.get("audited",0)} '
                              f'fast={shape.get("global_fast",0)} fallback={shape.get("global_fallback",0)} '
                              f'certified={shape.get("compact_certified",0)} cap={shape.get("cap","-")} wire={shape.get("packet_cap","-")}')
                        if mode=='audit':
                            names=('local_wire_rejected_after_rescore_rows','local_cutoff_tie_rows','local_support_over_wire_rows','local_support_max')
                            print('      '+ ' '.join(f'{name}={shape.get(name,"-")}' for name in names))
                            print('      '+ ' '.join(f'{key}={v}' for key,v in sorted(shape.items()) if key.startswith(('sampler_route','sampler_reason'))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots', nargs='+', type=Path)
    for root in parser.parse_args().roots:
        report(root)
