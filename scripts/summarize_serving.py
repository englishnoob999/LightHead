#!/usr/bin/env python3
"""Read finished HTTP benchmark manifests, with no model-name mapping."""
import argparse
import csv
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    runs=[];concurrency=set()
    for path in sorted(a.root.rglob("manifest.json")):
        manifest=json.loads(path.read_text())
        if not manifest.get("complete") or not (path.parent/"summary.csv").is_file():
            continue
        with (path.parent/"summary.csv").open() as f:
            rows=[r for r in csv.DictReader(f) if "stock_sampler" in r]
        if rows:
            runs.append(rows)
            concurrency.update(int(r["c"]) for r in rows)
    if not runs:
        print("No completed serving benchmark runs.")
        return
    cs=sorted(concurrency)
    print("| Platform | Model | TP | Decoding | Stock sampler | "+" | ".join(f"C{c}" for c in cs)+" |")
    print("|---|---|---:|---|---|"+"---:|"*len(cs))
    for rows in runs:
        r=rows[0];by_c={int(z["c"]):z for z in rows}
        labels={z["stock_sampler"] for z in rows}
        sampler=next(iter(labels)) if len(labels)==1 else "mixed: "+", ".join(sorted(labels))
        cells=[]
        for c in cs:
            z=by_c.get(c)
            if not z:cells.append("—");continue
            stock=float(z["stock_tok_s"]);lh=float(z["lighthead_tok_s"]);gain=float(z["gain_pct"])
            mark=r"\*" if z["stock_sampler"]=="stock_unverified" else ""
            status=z.get("acceleration_status","")
            if status=="unsupported_tp2_stochastic":mark+="‡"
            elif z.get("decoding")=="eagle3":
                expected="target_replay_only" if int(z["tp"])==2 else "target_and_draft_replay"
                if status!=expected:mark+="†"
            elif not z["lighthead_qualified_shapes"]:mark+="†"
            cells.append(f"{stock:.2f} → **{lh:.2f}** ({gain:+.2f}%){mark}")
        decoding=("EAGLE3 ("+r["num_speculative_tokens"]+") / "+r["draft_model"] if r.get("decoding")=="eagle3" else "Plain")
        if r.get("decoding")=="eagle3" and int(r["tp"])==2:decoding+=" (native draft)"
        print(f"| {r['platform']} | {r['model']} | {r['tp']} | {decoding} | {sampler} | "+" | ".join(cells)+" |")
    print("\n\\* Stock native Triton dispatch not established for this concurrency.")
    print("† Ordinary startup qualification or expected speculative replay paths not observed; inspect the server log.")
    if any(z.get("acceleration_status")=="unsupported_tp2_stochastic" for rows in runs for z in rows):
        print("‡ Legacy run: TP2 stochastic speculative acceleration was unsupported; native/bypass data.")


if __name__=="__main__":main()
