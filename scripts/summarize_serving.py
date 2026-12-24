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
    cs=sorted(concurrency)
    print("| Platform | Model | TP | Stock sampler | "+" | ".join(f"C{c}" for c in cs)+" |")
    print("|---|---|---:|---|"+"---:|"*len(cs))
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
            if not z["lighthead_qualified_shapes"]:mark+="†"
            cells.append(f"{stock:.2f} → **{lh:.2f}** ({gain:+.2f}%){mark}")
        print(f"| {r['platform']} | {r['model']} | {r['tp']} | {sampler} | "+" | ".join(cells)+" |")
    print("\n\\* Stock native Triton dispatch not established for this concurrency.")
    print("† LightHead startup qualification not observed; inspect the server log.")


if __name__=="__main__":main()
