#!/usr/bin/env python3
"""Aggregate complete LightHead benchmark runs (CSV + Markdown; stdlib only)."""
import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean

# This script runs directly from a checkout, without installing GPU libraries.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lighthead.data.model_cache import snapshot_identity

# Optional presentation aliases for the RFC's models, never used to resolve hashes.
MODELS = {
    "InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128": ("Qwen3.5-9B INT4", "Dense"),
    "RedHatAI/Qwen3.8-27B-INT4": ("Qwen3.8-27B INT4", "Dense"),
    "google/gemma-4-E4B-it-qat-w4a16-ct": ("Gemma4 E4B INT4", "Dense"),
    "QuantTrio/Qwen3.6-35B-A3B-AWQ": ("Qwen3.6-35B-A3B INT4", "MoE"),
    "InfiniCloud/gemma-4-26B-A4B-it-GPTQ-INT4-G64": ("Gemma4-26B-A4B INT4", "MoE"),
    "RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic": ("Gemma4-26B-A4B FP8", "MoE"),
}

def model_id(manifest, settings):
    """Prefer recorded identity; decode legacy HF paths without a hash table."""
    resolved = str(settings.get("model", ""))
    repo, revision = snapshot_identity(resolved)
    repo = manifest.get("model_id") or settings.get("model_id") or repo
    revision = (manifest.get("model_revision") or settings.get("model_revision")
                or revision or "")
    requested = manifest.get("model_requested") or settings.get("model_requested")
    # Older local checkpoints may not contain their original Hub identity.
    # Preserve the supplied path instead of guessing from the opaque hash.
    return repo or requested or resolved, revision

def load(p):
    return json.loads(p.read_text())

def read(p):
    if not p.is_file():
        return []
    with p.open(newline="") as f:
        return list(csv.DictReader(f))

def total(rs, field):
    return sum(float(r.get(field) or 0) for r in rs)

def pct(rs, num, den):
    d = total(rs, den)
    return f"{100 * total(rs, num) / d:.2f}%" if d else "-"

def collect(root, pattern):
    rows = []
    for p in sorted(root.glob(pattern)):
        if not (p / "summary.csv").is_file():
            continue
        man = load(p / "manifest.json")
        if not man.get("complete") or man.get("profile") or man.get("diagnostic_only"):
            continue
        cfg = load(p / man["jobs"][0]["path"] / "config.json")["settings"]
        repo, revision = model_id(man, cfg)
        model, architecture = MODELS.get(repo, (repo, "Unknown"))
        speed = read(p / "speed.csv")
        accuracy = read(p / "accuracy.csv")
        same = read(p.with_name(p.name + "_same_state") / "accuracy.csv")
        state = {int(r["c"]): r["status"] for r in read(p / "status.csv")}
        for c in sorted({int(r["c"]) for r in speed}):
            def subset(rs, mode=None):
                return [r for r in rs if int(r["c"]) == c and (mode is None or r["mode"] == mode)]
            s, h = subset(speed, "stock"), subset(speed, "speed")
            a, b = subset(accuracy, "stock"), subset(accuracy, "speed")
            v = subset(same)
            if not s or not h:
                continue
            stock = mean(float(r["tok_s"]) for r in s)
            lh = mean(float(r["tok_s"]) for r in h)
            ss = pct(v, "matching_tokens", "checked_tokens")
            ss_status = "/".join(sorted({r["status"] for r in v})) or "NOT_RUN"
            status = state.get(c, "-")
            if all(r.get("attempted_tokens", "") != "" for r in h) and not total(h, "attempted_tokens"):
                status = "NO_ATTEMPTS"
            rows.append({
                "Model": model, "Type": architecture, "TP": cfg["tp"], "C": c,
                "Stock tok/s": f"{stock:.2f}", "LH tok/s": f"{lh:.2f}",
                "Gain": f"{(lh / stock - 1) * 100:+.2f}%",
                "Stock repeat": pct(a, "matching_token_positions", "total_tokens"),
                "LH E2E": pct(b, "matching_token_positions", "total_tokens"),
                "Same-state": ss, "Same-state status": ss_status,
                "Same-state checked": f"{int(total(v, 'checked_tokens'))}/{int(total(v, 'expected_tokens'))}" if v else "-",
                "Fast coverage": pct(h, "compact_fast_tokens", "total_tokens"),
                "Status": status, "Run": p.name,
                "Checkpoint": repo, "Revision": revision,
                "Stock runs": len(s), "LH runs": len(h),
            })
    return sorted(rows, key=lambda r: (r["Type"], r["Model"].lower(), r["TP"], r["Run"], r["C"]))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--pattern", default="rfc*")
    p.add_argument("--out", type=Path, help="Output filename stem (default: RUNS/rfc_results)")
    args = p.parse_args()
    rows = collect(args.runs, args.pattern)
    if not rows:
        p.error("No completed benchmark runs found")
    out = args.out or args.runs / "rfc_results"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cols = ["Model", "Type", "TP", "C", "Stock tok/s", "LH tok/s", "Gain",
            "Stock repeat", "LH E2E", "Same-state", "Same-state status",
            "Fast coverage", "Status", "Run"]
    def line(values):
        return "| " + " | ".join(str(v).replace("|", "\\|") for v in values) + " |"
    report = "\n".join([line(cols), line(["---"] * len(cols))] +
                       [line(r[k] for k in cols) for r in rows]) + "\n"
    out.with_suffix(".md").write_text(report)
    print(report, end="")

if __name__ == "__main__":
    main()

