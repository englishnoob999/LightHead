"""Run resumable server benchmark pairs sequentially on selected GPUs.

Each pair delegates the actual HTTP experiment to benchmark_serving.py.
No offline timing or shadow verification is enabled; the qualified Native compact draft is the default.
Each invocation is resumable and keeps failed attempts for inspection.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import math
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone

from lighthead.utils.common import csvwrite, read, sha, write
from .platform import detect_gpu_names, platform_label, is_auto

QWEN35_4B = "lazybrick/Qwen3.5-4B-Kiln-GPTQ-W4A16-g128"
DRAFT_4B = "yuyijiong/Qwen3.5-4B-Eagle3"
QWEN35 = "InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128"
DRAFT = "BLR2/Eagle3-Qwen3.5-9B"
QWEN36 = "QuantTrio/Qwen3.6-35B-A3B-AWQ"
GEMMA = "axteam/gemma-4-26B-A4B-it-AWQ-4bit"
GEMMA_E4B = "google/gemma-4-E4B-it-qat-w4a16-ct"
QWEN38 = "RedHatAI/Qwen3.8-27B-INT4"
QWEN4 = "Brian6145/Qwen4-35B-A3B-AWQ-INT4"
REPO = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Case:
    key: str
    model: str
    tp: int
    dtype: str
    bits: int
    kv_gib: int
    utilization: float
    draft: str | None = None
    mtp: bool = False
    mtp_index_share: bool = False

    @property
    def mtp_stock_only(self):return self.mtp and self.dtype not in ("half","bfloat16")

    @property
    def decoding(self):return "mtp" if self.mtp else "eagle3" if self.draft else "plain"

    def manifest(self):
        # Do not invalidate preexisting eight/12-pair resume manifests.
        out=asdict(self)
        if not self.mtp:
            out.pop("mtp");out.pop("mtp_index_share")
        return out


def cases(a=None):
    # Preserve the previously used L40S per-model/per-TP memory settings.
    result = [
        Case("qwen35_9b_plain_tp1", QWEN35, 1, "half", 5, 8, .9),
        Case("qwen35_9b_spec_tp1", QWEN35, 1, "half", 5, 8, .9, DRAFT),
        Case("qwen35_9b_plain_tp2", QWEN35, 2, "half", 5, 8, .9),
        Case("qwen35_9b_spec_tp2", QWEN35, 2, "half", 5, 8, .9, DRAFT),
        Case("qwen36_35b_plain_tp1", QWEN36, 1, "half", 5, 8, .9),
        Case("qwen36_35b_plain_tp2", QWEN36, 2, "half", 5, 4, .6),
        Case("gemma4_26b_plain_tp1", GEMMA, 1, "bfloat16", 7, 8, .9),
        Case("gemma4_26b_plain_tp2", GEMMA, 2, "bfloat16", 7, 8, .9),
    ]
    if a is not None:
        if getattr(a,"final_qwen",False):
            if a.modern_qwen or a.include_gemma_e4b:
                raise ValueError("--final-qwen is a separate five-model matrix")
            draft36=str((a.qwen36_draft or REPO/"drafts/qwen36_eagle3_vllm").resolve())
            result=[]
            for name,model,kvs,utils,dtype,bits,draft,mtp in (
                ("qwen35_4b",QWEN35_4B,(4,4),(.9,.9),"half",5,a.qwen35_4b_draft,False),
                ("qwen35_9b",QWEN35,(8,8),(.9,.9),"half",5,DRAFT,False),
                ("qwen36_35b",QWEN36,(8,4),(.9,.6),"half",5,draft36,False),
                ("qwen38_27b",QWEN38,(8,4),(.9,.6),"half",5,None,True),
                ("qwen4_35b",a.qwen4_model,(4,4),(.9,.9),"bfloat16",7,None,True)):
                for tp in (1,2):
                    opts=(model,tp,dtype,bits,kvs[tp-1],utils[tp-1])
                    result.append(Case(f"{name}_plain_tp{tp}",*opts))
                    result.append(Case(f"{name}_{'mtp' if mtp else 'spec'}_tp{tp}",*opts,
                        draft=draft,mtp=mtp,mtp_index_share=name=="qwen4_35b"))
        elif getattr(a,"modern_qwen",False):
            result=[]
            for name,model,kvs,utils in (
                ("qwen38_27b",QWEN38,(8,4),(.9,.6)),
                ("qwen4_35b",a.qwen4_model,(4,4),(.9,.9))):
                for tp in (1,2):
                    dtype,bits=("bfloat16",7) if name=="qwen4_35b" else ("half",5)
                    opts=(model,tp,dtype,bits,kvs[tp-1],utils[tp-1])
                    result.append(Case(f"{name}_plain_tp{tp}",*opts))
                    result.append(Case(f"{name}_mtp_tp{tp}",*opts,mtp=True,mtp_index_share=name=="qwen4_35b"))
            if getattr(a,"qwen36_draft",None) or getattr(a,"include_gemma_e4b",False):
                raise ValueError("--modern-qwen is a separate eight-pair matrix")
        if getattr(a,"qwen36_draft",None) and not a.final_qwen:
            draft=str(a.qwen36_draft.resolve())
            result.extend([
                Case("qwen36_35b_spec_tp1", QWEN36, 1, "half", 5, 8, .9, draft),
                Case("qwen36_35b_spec_tp2", QWEN36, 2, "half", 5, 4, .6, draft),
            ])
        if getattr(a,"include_gemma_e4b",False):
            result.extend([
                Case("gemma4_e4b_plain_tp1", GEMMA_E4B, 1, "bfloat16", 7, 4, .9),
                Case("gemma4_e4b_plain_tp2", GEMMA_E4B, 2, "bfloat16", 7, 4, .9),
            ])
        if getattr(a,"tp1_only",False):
            result=[c for c in result if c.tp==1]
        selected=getattr(a,"matrix_case",None)
        if selected:
            keys={c.key for c in result}
            if len(set(selected))!=len(selected) or not set(selected)<=keys:
                raise ValueError("--matrix-case must contain distinct enabled case keys; check --tp1-only and optional models/drafts")
            result=[c for c in result if c.key in selected]
        kv=getattr(a,"kv_cache_gib",None);util=getattr(a,"gpu_memory_utilization",None)
        if kv is not None or util is not None:
            result=[replace(c,kv_gib=c.kv_gib if kv is None else kv,
                            utilization=c.utilization if util is None else util) for c in result]
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/server_night"))
    p.add_argument("--final-qwen",action="store_true",help="Five-model Qwen matrix TP1/2 Plain and Spec; resumable separate Stock arms")
    p.add_argument("--qwen35-4b-draft",default=DRAFT_4B,help="4B EAGLE3 draft checkpoint (Native compact measured on L40S; startup requalifies)")
    p.add_argument("--modern-qwen",action="store_true",help="Only Qwen3.8-27B and Qwen4-35B; plain and native MTP, TP1/TP2; require same-state MTP audit")
    p.add_argument("--qwen4-model",default=QWEN4,help="Override Qwen4 checkpoint in the modern matrix (must include native MTP)")
    p.add_argument("--skip-mtp-shadow",action="store_true",help="Throughput-only MTP comparison: skip the separate same-state audit, retain startup qualification and target replay checks")
    p.add_argument("--mtp-tokens",type=int,choices=(1,2,3),default=2)
    p.add_argument("--include-gemma-e4b",action="store_true",help="Add Gemma 4 E4B QAT INT4 BF16 ordinary TP1/TP2")
    p.add_argument("--qwen36-draft",type=Path,help="Add Qwen3.6-35B TP1/TP2 EAGLE3 using this converted local vLLM checkpoint")
    p.add_argument("--matrix-case",nargs="+",help="Run only these enabled case keys")
    p.add_argument("--tp1-only", action="store_true", help="Select only TP1 cases, including optional speculative cases")
    p.add_argument("--devices", default="0,1", help="Visible GPU IDs, at least the largest selected TP; TP1 uses the first")
    p.add_argument("--platform", default="auto", help="Hardware label (default: detect selected GPU names); explicit value overrides detection")
    p.add_argument("--kv-cache-gib", type=float, help="Override KV-cache GiB/GPU for every selected case; default preserves the measured presets")
    p.add_argument("--gpu-memory-utilization", type=float, help="Override per-case GPU memory fraction; default preserves the measured presets")
    p.add_argument("--concurrency", nargs="+", type=int, default=[1,8,16,32])
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--num-prompts", type=int, default=128)
    p.add_argument("--num-prompts-c1", type=int, default=16, help="Timed request count at C=1 (default 16)")
    p.add_argument("--output-len", type=int, default=256)
    p.add_argument("--warmups", type=int, default=8)
    p.add_argument("--input-dataset", type=Path, default=Path("spec_bench.jsonl"))
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--startup-timeout", type=float, default=3600)
    p.add_argument("--client-timeout", type=float, default=1800)
    p.add_argument("--retries", type=int, default=0, help="Extra attempts per failed pair during this invocation")
    p.add_argument("--spec-sparse-union", action=argparse.BooleanOptionalAction, default=True, help="Speculative sparse union (default on)")
    p.add_argument("--skip-witness", action="store_true", help="Skip untimed native sampler witness; Stock remains unverified")
    p.add_argument("--dry-run", action="store_true", help="Print all commands without starting servers")
    return p


def resolve_matrix_platform(a, selected=None):
    if is_auto(getattr(a,"platform","auto")):
        selected=cases(a) if selected is None else selected
        a._platform_names=detect_gpu_names(a.devices.split(",")[:max(c.tp for c in selected)])
        a.platform=platform_label(a._platform_names)
        a._detected_platform_label=a.platform
        print(f"[matrix] detected platform: {a.platform}",flush=True)
        if "Unknown" in a._platform_names:
            print("[matrix] WARNING: a GPU name could not be detected; specify --platform if known",flush=True)
    return a.platform


def case_platform(a,case):
    label=getattr(a,"platform","auto")
    if is_auto(label):
        return platform_label(detect_gpu_names(a.devices.split(",")[:case.tp]))
    if label==getattr(a,"_detected_platform_label",None):
        return platform_label(a._platform_names[:case.tp])
    return label


def validate(a):
    selected=cases(a)  # Validate selection before any server starts.
    max_tp=max(c.tp for c in selected)
    dev = a.devices.split(",")
    if len(set(dev))!=len(dev) or any(not x or x!=x.strip() for x in dev):
        raise ValueError("--devices must identify distinct nonempty GPU IDs")
    if len(dev)<max_tp:
        raise ValueError(f"selected cases require TP={max_tp}, but --devices supplies {len(dev)} GPU(s); use --tp1-only or select enough GPUs")
    if not is_auto(a.platform) and (not a.platform.strip() or not a.platform.isprintable() or "|" in a.platform):
        raise ValueError("--platform must be a nonempty printable hardware label")
    if (a.kv_cache_gib is not None and (not math.isfinite(a.kv_cache_gib) or a.kv_cache_gib<=0)
            or a.gpu_memory_utilization is not None and not 0<a.gpu_memory_utilization<=1):
        raise ValueError("invalid memory budget override")
    if not a.concurrency or len(set(a.concurrency))!=len(a.concurrency) or not all(1<=c<=32 for c in a.concurrency):
        raise ValueError("concurrency must be distinct values in 1..32 (EAGLE3 target M<=128)")
    if (min(a.repeats,a.num_prompts,a.output_len)<1 or a.num_prompts<max(a.concurrency)
            or (a.num_prompts_c1 is not None and a.num_prompts_c1<1)):
        raise ValueError("positive repeats and lengths, with at least C prompts")
    if a.warmups<0 or a.retries<0 or not 1<=a.port<=65535:
        raise ValueError("invalid warmups, retry count, or port")
    if not all(math.isfinite(x) and x>0 for x in (a.startup_timeout,a.client_timeout)):
        raise ValueError("positive finite timeouts required")
    resolve_matrix_platform(a,selected)


def final_flags(case):
    from lighthead.integration.defaults import measured_route_flags
    return measured_route_flags(case.tp,case.dtype,speculative=case.decoding!="plain")


def separate_stock(a,case):
    return case.mtp or a.final_qwen


def command(a, case, out, *, stock_only=False):
    dev = a.devices.split(",")
    cmd = [sys.executable, str(REPO/"scripts/benchmark_serving.py"),
           "--model", case.model, "--devices", ",".join(dev[:case.tp]),
           "--tp", str(case.tp), "--dtype", case.dtype, "--base-bits", str(case.bits),
           "--kv-cache-gib", str(case.kv_gib), "--gpu-memory-utilization", str(case.utilization),
           "--platform", case_platform(a,case), "--concurrency", *map(str,a.concurrency),
           "--repeats", str(a.repeats), "--num-prompts", str(a.num_prompts),
           "--output-len", str(a.output_len), "--warmups", str(a.warmups),
           "--input-dataset", str(a.input_dataset.resolve()), "--port", str(a.port),
           "--startup-timeout", str(a.startup_timeout), "--client-timeout", str(a.client_timeout),
           "--temperature", ".6", "--top-k", "20", "--top-p", ".95", "--seed", "1270000",
           "--max-model-len", "8192", "--max-num-batched-tokens", "32768",
           "--allow-witness-failure", "--out", str(out)]
    if getattr(a,"num_prompts_c1",None) is not None:cmd += ["--num-prompts-c1",str(a.num_prompts_c1)]
    if case.mtp:
        cmd += ["--mtp","--num-speculative-tokens",str(a.mtp_tokens),
                "--spec-sparse-union" if a.spec_sparse_union else "--no-spec-sparse-union"]
        if case.mtp_index_share:cmd+=["--mtp-index-share"]
    if case.draft:
        cmd += ["--draft-model", case.draft, "--num-speculative-tokens", "3",
                "--spec-sparse-union" if a.spec_sparse_union else "--no-spec-sparse-union"]
        if case.tp==2:
            cmd += ["--tp2-spec-draft", "--tp2-spec-draft-mode", "native"]
    if a.skip_witness:
        cmd += ["--skip-witness"]
    if getattr(a,"final_qwen",False) and not stock_only:cmd += final_flags(case)
    if stock_only:cmd += ["--stock-only"]
    return cmd


def mtp_shadow_command(a,case,path):
    import copy
    trial=copy.copy(a)
    trial.repeats=1
    trial.num_prompts=min(a.num_prompts,max(64,max(a.concurrency)))
    # Keep the separate correctness audit's prior sample budget.
    trial.num_prompts_c1=trial.num_prompts
    return command(trial,case,path.with_name(path.name+"-shadow"))+["--spec-shadow"]


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def same_c1_count(saved,a):
    if 1 not in a.concurrency:return True
    prior=saved.get("num_prompts_c1")
    if prior is None:prior=saved.get("num_prompts",a.num_prompts)
    requested=getattr(a,"num_prompts_c1",None)
    return prior==(a.num_prompts if requested is None else requested)


def read_completed(out, case, a):
    """Only accept a completed pair with all C and both requested repeat counts."""
    try:
        manifest=read(out/"manifest.json")
        if manifest.get("complete") is not True or not isinstance(manifest.get("settings"),dict):
            return None
        settings=manifest["settings"]
        if (settings.get("model")!=case.model or settings.get("tp")!=case.tp
            or settings.get("dtype")!=case.dtype or settings.get("draft_model")!=case.draft
            or settings.get("platform","L40S")!=case_platform(a,case)
            or settings.get("mtp",False)!=case.mtp
            or settings.get("concurrency")!=a.concurrency or settings.get("repeats")!=a.repeats
            or not same_c1_count(settings,a)):
            return None
        if a.final_qwen:
            if not manifest.get("lighthead_qualified_shapes"):return None
            if case.draft and not (manifest.get("speculative_evidence") or {}).get("target_replay"):return None
            if case.tp==2:
                evidence=manifest.get("spec_device_evidence" if case.decoding!="plain" else "device_fallback_evidence") or {}
                if not evidence.get("replay"):return None
        if case.mtp:
            if not (manifest.get("speculative_evidence") or {}).get("target_replay"):
                return None
            if not a.skip_mtp_shadow:
                shadow=read(out.with_name(out.name+"-shadow")/"shadow_accuracy.json")
                if shadow.get("passed") is not True:return None
        with (out/"summary.csv").open(newline="",encoding="utf-8") as f:
            rows=list(csv.DictReader(f))
        if len(rows)!=len(a.concurrency) or {int(r["c"]) for r in rows}!=set(a.concurrency):
            return None
        for r in rows:
            if (r["model"]!=case.model or int(r["tp"])!=case.tp
                or r.get("platform", "L40S")!=case_platform(a,case) or r.get("decoding")!=case.decoding
                or int(r["stock_repeats"])!=a.repeats or int(r["lighthead_repeats"])!=a.repeats
                or not all(math.isfinite(float(r[k])) and float(r[k])>0 for k in ("stock_tok_s","lighthead_tok_s"))):
                return None
        return manifest, rows
    except (OSError,ValueError,TypeError,KeyError):
        return None


def read_stock_only(out,case,a):
    """Partial result, never counted as a qualified comparison."""
    try:
        child=read(out/"manifest.json");st=child["settings"]
        if not child.get("complete") or not st.get("stock_only"):return None
        if any(st.get(k)!=v for k,v in dict(model=case.model,tp=case.tp,dtype=case.dtype,
                   mtp=case.mtp,concurrency=a.concurrency,repeats=a.repeats).items()):return None
        if not same_c1_count(st,a):return None
        if st.get("platform","L40S")!=case_platform(a,case):return None
        with (out/"summary.csv").open(newline="",encoding="utf-8") as f:
            rows=list(csv.DictReader(f))
        if len(rows)!=len(a.concurrency) or {int(r["c"]) for r in rows}!=set(a.concurrency):return None
        if any(r["model"]!=case.model or int(r["tp"])!=case.tp or r.get("platform","L40S")!=case_platform(a,case) or r["decoding"]!=case.decoding or
               int(r["stock_repeats"])!=a.repeats or int(r["lighthead_repeats"])!=0 or
               not math.isfinite(float(r["stock_tok_s"])) or float(r["stock_tok_s"])<=0 for r in rows):return None
        return child,rows
    except (OSError,ValueError,TypeError,KeyError):return None


def mtp_audit_status(root,entry,path):
    """Distinguish a passing audit from skipped timing and prior failures."""
    try:
        out=root/path
        audit=read(out.with_name(out.name+"-shadow")/"shadow_accuracy.json")
        if audit.get("passed") is True:return "passed"
        if audit.get("passed") is False:return "failed"
    except (OSError,ValueError,TypeError):pass
    for attempt in entry["attempts"]:
        shadow_path=attempt.get("shadow_path")
        if shadow_path:
            try:
                if read(root/shadow_path/"shadow_accuracy.json").get("passed") is False:
                    return "skipped_prior_failure"
            except (OSError,ValueError,TypeError):pass
    return "skipped"


def report(root, manifest, a):
    rows=[];route_warnings=[]
    head="| Model | TP | Decoding | Status | Stock sampler | "+" | ".join(f"C{c}" for c in a.concurrency)+" |"
    lines=[f"Platform: {a.platform}","",head,"|---|---:|---|---|---|"+"---:|"*len(a.concurrency)]
    for case in cases(a):
        entry=manifest["results"][case.key]
        path=entry.get("completed_path")
        result=read_completed(root/path,case,a) if path else None
        if result:
            child, rr=result
            from .route_coverage import warnings_for_run
            warnings=child.get("route_warnings")
            if warnings is None:
                warnings=warnings_for_run(child.get("route_coverage",[]),child.get("speculative_evidence"),
                    draft_requested=bool(case.draft),device_requested=case.tp==2 and bool(child.get("device_fallback_evidence") or child.get("spec_device_evidence")))
            route_warnings.extend(f"- {case.key}: {warning}" for warning in warnings)
            by_c={int(r["c"]):r for r in rr}
            labels={r["stock_sampler"] for r in rr}
            sampler=next(iter(labels)) if len(labels)==1 else "mixed"
            status=rr[0].get("acceleration_status","unknown")
            audit_status=mtp_audit_status(root,entry,path) if case.mtp else "not_run"
            cells=[]
            for c in a.concurrency:
                r=by_c[c]
                s,l=float(r["stock_tok_s"]),float(r["lighthead_tok_s"])
                mark="\\*" if r["stock_sampler"]=="stock_unverified" else ""
                if status not in (("target_replay_only",) if case.mtp else ("target_and_draft_replay",) if case.draft else ("qualified",)):
                    mark+="†"
                cells.append(f"{s:.2f} → **{l:.2f}** ({100*(l/s-1):+.2f}%){mark}")
                rows.append(dict(case=case.key,run_path=path,git_revision=child.get("git_revision"),same_state_audit=audit_status,**r))
            if case.mtp and audit_status!="passed":status+=f" (audit {audit_status}; throughput only)"
            cell=" | ".join(cells)
        else:
            status=entry.get("status","pending");sampler="—";cell=" | ".join("—" for _ in a.concurrency)
            stock_path=entry.get("stock_path")
            partial=read_stock_only(root/stock_path,case,a) if stock_path else None
            if partial:
                child,rr=partial
                by_c={int(r["c"]):r for r in rr}
                labels={r["stock_sampler"] for r in rr}
                sampler=next(iter(labels)) if len(labels)==1 else "mixed"
                status="stock_only (BF16 MTP target unsupported)" if case.mtp_stock_only else "stock_only (LightHead pending or failed)"
                cell=" | ".join(f"{float(by_c[c]['stock_tok_s']):.2f} → —" for c in a.concurrency)
                rows.extend(dict(case=case.key,run_path=stock_path,git_revision=child.get("git_revision"),same_state_audit="not_run",**r) for r in rr)
        decoding=f"MTP ({a.mtp_tokens} tokens, Native draft)" if case.mtp else "EAGLE3 (3 tokens)" if case.draft else "Plain"
        lines.append(f"| {case.model} | {case.tp} | {decoding} | {status} | {sampler} | {cell} |")
    lines += ["","\\* Stock native Triton dispatch was not established for this concurrency.",
              "† LightHead qualification or expected replay evidence was not established. Inspect server logs.",
              "TP2 EAGLE3 requests Native compact greedy draft and stochastic target acceleration. The status reports observed replay."]
    if a.final_qwen:lines.append("Final preset: FP16 plain TP1 radix; plain TP2 Triton dense Top-k; Qwen4 TP2 BF16 Stock precision and explicit Lt (plain). Spec uses established device replay; no unmeasured speculative Top-k or tile-max changes. 4B EAGLE3 mapped Native compact draft was verified on L40S; startup requalifies the actual hardware. Completed cases may have different git revisions after resume; see CSV.")
    if any(c.mtp for c in cases(a)):lines.append("MTP measures Stock first. A separate same-state audit is required by default; explicitly skipped audits provide throughput-only evidence, not exactness. Stock-only rows are not qualified comparisons.")
    if 1 in a.concurrency and getattr(a,"num_prompts_c1",None) is not None:lines += ["",f"Timed requests: C1={a.num_prompts_c1}; other C={a.num_prompts} (both arms)."]
    if route_warnings:lines += ["","## Route warnings",*route_warnings]
    if rows:csvwrite(root/"matrix_summary.csv",rows)
    (root/"matrix_summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return lines


def settings(a):
    resolve_matrix_platform(a)
    result=dict(platform=a.platform,devices=a.devices,concurrency=a.concurrency,repeats=a.repeats,
                num_prompts=a.num_prompts,output_len=a.output_len,warmups=a.warmups,
                dataset_sha256=sha(a.input_dataset),skip_witness=a.skip_witness,
                spec_sparse_union=a.spec_sparse_union,tp2_spec_draft_mode="native",fast_defaults_version=2,
                cases=[c.manifest() for c in cases(a)])
    if 1 in a.concurrency and getattr(a,"num_prompts_c1",None) not in (None,a.num_prompts):
        result["num_prompts_c1"]=a.num_prompts_c1
    by_case={c.key:case_platform(a,c) for c in cases(a)}
    if len(set(by_case.values()))>1:result["platform_by_case"]=by_case
    if any(c.mtp for c in cases(a)):result.update(mtp_tokens=a.mtp_tokens,mtp_shadow_required=True)
    if a.final_qwen:result.update(final_qwen=True,final_flags={c.key:final_flags(c) for c in cases(a)})
    return result


def execute(a, *, runner=subprocess.run):
    validate(a)
    root=a.out.resolve()
    if a.dry_run:
        for case in cases(a):
            path=root/case.key/"attempt-001"
            if separate_stock(a,case):
                stock_path=path.with_name(path.name+"-stock")
                print(shlex.join(command(a,case,stock_path,stock_only=True)))
                if not case.mtp_stock_only:
                    if case.mtp and not a.skip_mtp_shadow:print(shlex.join(mtp_shadow_command(a,case,path)))
                    print(shlex.join(command(a,case,path)+["--reuse-stock",str(stock_path)]))
            else:print(shlex.join(command(a,case,path)))
        return 0
    for case in cases(a):
        if not a.final_qwen and case.model==QWEN36 and case.draft and not (Path(case.draft)/"config.json").is_file():
            raise ValueError(f"converted Qwen3.6 EAGLE3 checkpoint missing config.json: {case.draft}")
    if not a.input_dataset.is_file():
        raise ValueError(f"dataset missing: {a.input_dataset}; run scripts/prepare_bench.py")
    if not shutil.which("vllm"):
        raise RuntimeError("vllm executable not found; run inside the benchmark container")
    root.mkdir(parents=True,exist_ok=True)
    # Prevent two controllers from writing the same matrix. The paired
    # benchmark itself checks the port and owns/cleans up its server process.
    with (root/".matrix.lock").open("a") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:raise RuntimeError("a benchmark matrix is already running in this output directory") from exc
        return run_locked(a,root,runner)


def resume_settings(old, spec, results):
    """Backfill the old missing platform from recorded attempt commands.

    Never relabel completed runs or mix platforms. A TP1-only matrix may
    shorten an unused device suffix (0,1 -> 0) without changing its workload.
    """
    previous=dict(old)
    # Old matrices stored no override (or None) for the original 128
    # requests. Explicitly requesting the same base count is equivalent.
    if 1 not in spec["concurrency"] or previous.get("num_prompts_c1") in (None,previous.get("num_prompts")):
        previous.pop("num_prompts_c1",None)
    if "platform" not in previous:
        labels=set()
        for entry in results.values():
            for attempt in entry.get("attempts",[]):
                for name in ("command","shadow_command"):
                    cmd=attempt.get(name,[])
                    if isinstance(cmd,list) and "--platform" in cmd:
                        i=cmd.index("--platform")
                        if i+1<len(cmd):labels.add(cmd[i+1])
        if len(labels)>1:
            raise ValueError("legacy matrix has conflicting platform labels; choose a different --out directory")
        previous["platform"]=next(iter(labels),"L40S")
    max_tp=max(c["tp"] for c in spec["cases"])
    if previous.get("devices","").split(",")[:max_tp]==spec["devices"].split(",")[:max_tp]:
        previous["devices"]=spec["devices"]
    return previous


def run_locked(a,root,runner):
    spec=settings(a)
    mp=root/"matrix_manifest.json"
    if mp.exists():
        manifest=read(mp)
        if resume_settings(manifest.get("settings") or {},spec,manifest.get("results",{}))!=spec:
            raise ValueError("matrix workload/platform/settings changed; choose a different --out directory")
        manifest["settings"]=spec
    else:
        manifest=dict(settings=spec,complete=False,started_at=utcnow(),
                      results={c.key:dict(status="pending",attempts=[]) for c in cases(a)})
        write(mp,manifest)
    # Audit policy is a controller gate, not part of the timed workload.
    # Retain existing settings/resume manifests, but record the selected gate.
    manifest["mtp_audit_policy"]="throughput_only" if a.skip_mtp_shadow else "required"
    # Recover a completed child even if a previous controller was interrupted
    # before updating the matrix. A failed or incomplete attempt is never reused.
    for case in cases(a):
        entry=manifest["results"][case.key]
        entry.pop("completed_path",None)
        entry.pop("stock_path",None)
        for attempt in reversed(entry["attempts"]):
            path=attempt.get("stock_path")
            if path and read_stock_only(root/path,case,a):
                entry["stock_path"]=path
                break
        for attempt in reversed(entry["attempts"]):
            path=attempt["path"]
            if read_completed(root/path,case,a):
                entry.update(status="complete",completed_path=path)
                break
        else:
            entry["status"]="stock_only_unsupported" if case.mtp_stock_only and entry.get("stock_path") else "pending"
    manifest["complete"]=all(v["status"]=="complete" for v in manifest["results"].values())
    write(mp,manifest);report(root,manifest,a)
    if any(v["status"] not in ("complete","stock_only_unsupported") for v in manifest["results"].values()):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            try:sock.bind(("127.0.0.1",a.port))
            except OSError as exc:raise RuntimeError(f"port {a.port} is occupied; stop the previous benchmark server first") from exc
    selected=cases(a)
    total=len(selected)
    for i,case in enumerate(selected,1):
        entry=manifest["results"][case.key]
        if entry["status"] in ("complete","stock_only_unsupported"):
            print(f"[matrix {i}/{total}] SKIP completed {case.key}",flush=True)
            continue
        folder=root/case.key;folder.mkdir(exist_ok=True)
        for _ in range(a.retries+1):
            number=len(entry["attempts"])+1
            while (folder/f"attempt-{number:03d}").exists() or (folder/f"attempt-{number:03d}.log").exists():
                number+=1
            path=folder/f"attempt-{number:03d}"
            log=folder/f"attempt-{number:03d}.log"
            cmd=command(a,case,path)
            attempt=dict(path=str(path.relative_to(root)),log=str(log.relative_to(root)),command=cmd,started_at=utcnow())
            entry["attempts"].append(attempt)
            entry["status"]="running";write(mp,manifest)
            print(f"[matrix {i}/{total}] START {case.key} → {log}",flush=True)
            try:
                with log.open("w",encoding="utf-8") as f:
                    can_measure=True
                    if separate_stock(a,case):
                        if not entry.get("stock_path"):
                            stock_path=path.with_name(path.name+"-stock")
                            stock_cmd=command(a,case,stock_path,stock_only=True)
                            attempt["stock_path"]=str(stock_path.relative_to(root))
                            write(mp,manifest)  # recover Stock after interrupted controller
                            f.write(shlex.join(stock_cmd)+"\n");f.flush()
                            stock_result=runner(stock_cmd,stdout=f,stderr=subprocess.STDOUT,cwd=REPO,
                                                env={**os.environ,"PYTHONUNBUFFERED":"1"})
                            attempt["stock_returncode"]=stock_result.returncode
                            if read_stock_only(stock_path,case,a):
                                entry["stock_path"]=attempt["stock_path"]
                                write(mp,manifest);report(root,manifest,a)
                        can_measure=bool(entry.get("stock_path")) and not case.mtp_stock_only
                        if can_measure and case.mtp and a.skip_mtp_shadow:
                            attempt["shadow_skipped"]=True
                            f.write("MTP shadow explicitly skipped; throughput only.\n")
                        elif can_measure and case.mtp:
                            shadow_cmd=mtp_shadow_command(a,case,path)
                            attempt["shadow_command"]=shadow_cmd
                            attempt["shadow_path"]=str(path.with_name(path.name+"-shadow").relative_to(root))
                            f.write(shlex.join(shadow_cmd)+"\n");f.flush()
                            result=runner(shadow_cmd,stdout=f,stderr=subprocess.STDOUT,cwd=REPO,
                                          env={**os.environ,"PYTHONUNBUFFERED":"1"})
                            try:
                                audit=read(path.with_name(path.name+"-shadow")/"shadow_accuracy.json")
                                can_measure=result.returncode==0 and audit.get("passed") is True
                            except (OSError,ValueError,TypeError):can_measure=False
                            attempt["shadow_passed"]=can_measure
                        if not can_measure:
                            f.write("BF16 MTP target unsupported; Stock only.\n" if case.mtp_stock_only else "MTP Stock or shadow failed; skipping LightHead timing.\n")
                            attempt["returncode"]=1
                    if can_measure:
                        if separate_stock(a,case) and entry.get("stock_path"):
                            cmd += ["--reuse-stock",str(root/entry["stock_path"])]
                        f.write(shlex.join(cmd)+"\n");f.flush()
                        result=runner(cmd,stdout=f,stderr=subprocess.STDOUT,cwd=REPO,
                                      env={**os.environ,"PYTHONUNBUFFERED":"1"})
                        attempt["returncode"]=result.returncode
            except KeyboardInterrupt:
                entry["status"]="interrupted";attempt["finished_at"]=utcnow()
                write(mp,manifest);report(root,manifest,a)
                raise
            except OSError as exc:
                attempt["error"]=str(exc);attempt["returncode"]=1
            attempt["finished_at"]=utcnow()
            if read_completed(path,case,a):
                entry.update(status="complete",completed_path=attempt["path"])
                print(f"[matrix {i}/{total}] DONE {case.key}",flush=True)
            elif case.mtp_stock_only and entry.get("stock_path"):
                entry["status"]="stock_only_unsupported"
                print(f"[matrix {i}/{total}] STOCK ONLY {case.key}: BF16 MTP target unsupported",flush=True)
            else:
                entry["status"]="failed"
                print(f"[matrix {i}/{total}] FAILED {case.key}; continuing (see {log})",flush=True)
            write(mp,manifest);report(root,manifest,a)
            if entry["status"] in ("complete","stock_only_unsupported"):break
    manifest["complete"]=all(v["status"]=="complete" for v in manifest["results"].values())
    manifest["finished_at"]=utcnow();write(mp,manifest)
    lines=report(root,manifest,a)
    print("\n".join(lines),flush=True)
    print(f"[matrix] complete {sum(v['status']=='complete' for v in manifest['results'].values())}/{total}; {root/'matrix_summary.md'}",flush=True)
    return 0 if manifest["complete"] else 1


def main(argv=None):
    a=parser().parse_args(argv)
    try:return execute(a)
    except KeyboardInterrupt:
        print("[matrix] interrupted; rerun the same command to resume",flush=True)
        return 130
    except (OSError,RuntimeError,ValueError) as exc:
        print(f"[matrix] {exc}",file=sys.stderr,flush=True)
        return 1
