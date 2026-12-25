"""Run resumable L40S server benchmark pairs sequentially.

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
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from lighthead.utils.common import csvwrite, read, sha, write

QWEN35 = "InfiniCloud/Qwen3.5-9B-GPTQ-INT4-G128"
DRAFT = "BLR2/Eagle3-Qwen3.5-9B"
QWEN36 = "QuantTrio/Qwen3.6-35B-A3B-AWQ"
GEMMA = "axteam/gemma-4-26B-A4B-it-AWQ-4bit"
GEMMA_E4B = "google/gemma-4-E4B-it-qat-w4a16-ct"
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
        if getattr(a,"qwen36_draft",None):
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
        selected=getattr(a,"matrix_case",None)
        if selected:
            keys={c.key for c in result}
            if len(set(selected))!=len(selected) or not set(selected)<=keys:
                raise ValueError("--matrix-case must contain distinct enabled case keys; enable optional models/drafts first")
            result=[c for c in result if c.key in selected]
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/server_night"))
    p.add_argument("--include-gemma-e4b",action="store_true",help="Add Gemma 4 E4B QAT INT4 BF16 ordinary TP1/TP2")
    p.add_argument("--qwen36-draft",type=Path,help="Add Qwen3.6-35B TP1/TP2 EAGLE3 using this converted local vLLM checkpoint")
    p.add_argument("--matrix-case",nargs="+",help="Run only these enabled case keys")
    p.add_argument("--devices", default="0,1", help="Two visible GPUs; TP1 uses the first")
    p.add_argument("--concurrency", nargs="+", type=int, default=[1,8,16,32])
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--num-prompts", type=int, default=128)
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


def validate(a):
    cases(a)  # Validate selection before any server starts.
    dev = a.devices.split(",")
    if len(dev)!=2 or len(set(dev))!=2 or any(not x or x!=x.strip() for x in dev):
        raise ValueError("--devices must identify two different GPUs")
    if not a.concurrency or len(set(a.concurrency))!=len(a.concurrency) or not all(1<=c<=32 for c in a.concurrency):
        raise ValueError("concurrency must be distinct values in 1..32 (EAGLE3 target M<=128)")
    if min(a.repeats,a.num_prompts,a.output_len)<1 or a.num_prompts<max(a.concurrency):
        raise ValueError("positive repeats and lengths, with at least C prompts")
    if a.warmups<0 or a.retries<0 or not 1<=a.port<=65535:
        raise ValueError("invalid warmups, retry count, or port")
    if not all(math.isfinite(x) and x>0 for x in (a.startup_timeout,a.client_timeout)):
        raise ValueError("positive finite timeouts required")


def command(a, case, out):
    dev = a.devices.split(",")
    cmd = [sys.executable, str(REPO/"scripts/benchmark_serving.py"),
           "--model", case.model, "--devices", ",".join(dev[:case.tp]),
           "--tp", str(case.tp), "--dtype", case.dtype, "--base-bits", str(case.bits),
           "--kv-cache-gib", str(case.kv_gib), "--gpu-memory-utilization", str(case.utilization),
           "--platform", "L40S", "--concurrency", *map(str,a.concurrency),
           "--repeats", str(a.repeats), "--num-prompts", str(a.num_prompts),
           "--output-len", str(a.output_len), "--warmups", str(a.warmups),
           "--input-dataset", str(a.input_dataset.resolve()), "--port", str(a.port),
           "--startup-timeout", str(a.startup_timeout), "--client-timeout", str(a.client_timeout),
           "--temperature", ".6", "--top-k", "20", "--top-p", ".95", "--seed", "1270000",
           "--max-model-len", "8192", "--max-num-batched-tokens", "32768",
           "--allow-witness-failure", "--out", str(out)]
    if case.draft:
        cmd += ["--draft-model", case.draft, "--num-speculative-tokens", "3",
                "--spec-sparse-union" if a.spec_sparse_union else "--no-spec-sparse-union"]
        if case.tp==2:
            cmd += ["--tp2-spec-draft", "--tp2-spec-draft-mode", "native"]
    if a.skip_witness:
        cmd += ["--skip-witness"]
    return cmd


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def read_completed(out, case, a):
    """Only accept a completed pair with all C and both requested repeat counts."""
    try:
        manifest=read(out/"manifest.json")
        if manifest.get("complete") is not True or not isinstance(manifest.get("settings"),dict):
            return None
        settings=manifest["settings"]
        if (settings.get("model")!=case.model or settings.get("tp")!=case.tp
            or settings.get("dtype")!=case.dtype or settings.get("draft_model")!=case.draft
            or settings.get("concurrency")!=a.concurrency or settings.get("repeats")!=a.repeats):
            return None
        with (out/"summary.csv").open(newline="",encoding="utf-8") as f:
            rows=list(csv.DictReader(f))
        if len(rows)!=len(a.concurrency) or {int(r["c"]) for r in rows}!=set(a.concurrency):
            return None
        for r in rows:
            if (r["model"]!=case.model or int(r["tp"])!=case.tp
                or r.get("decoding")!=("eagle3" if case.draft else "plain")
                or int(r["stock_repeats"])!=a.repeats or int(r["lighthead_repeats"])!=a.repeats
                or not all(math.isfinite(float(r[k])) and float(r[k])>0 for k in ("stock_tok_s","lighthead_tok_s"))):
                return None
        return manifest, rows
    except (OSError,ValueError,TypeError,KeyError):
        return None


def report(root, manifest, a):
    rows=[]
    head="| Model | TP | Decoding | Status | Stock sampler | "+" | ".join(f"C{c}" for c in a.concurrency)+" |"
    lines=[head,"|---|---:|---|---|---|"+"---:|"*len(a.concurrency)]
    for case in cases(a):
        entry=manifest["results"][case.key]
        path=entry.get("completed_path")
        result=read_completed(root/path,case,a) if path else None
        if result:
            child, rr=result
            by_c={int(r["c"]):r for r in rr}
            labels={r["stock_sampler"] for r in rr}
            sampler=next(iter(labels)) if len(labels)==1 else "mixed"
            status=rr[0].get("acceleration_status","unknown")
            cells=[]
            for c in a.concurrency:
                r=by_c[c]
                s,l=float(r["stock_tok_s"]),float(r["lighthead_tok_s"])
                mark="\\*" if r["stock_sampler"]=="stock_unverified" else ""
                if status not in (("target_replay_only","target_and_draft_replay") if case.tp==2 and case.draft else
                                  ("target_and_draft_replay",) if case.draft else ("qualified",)):
                    mark+="†"
                cells.append(f"{s:.2f} → **{l:.2f}** ({100*(l/s-1):+.2f}%){mark}")
                rows.append(dict(case=case.key,run_path=path,git_revision=child.get("git_revision"),**r))
            cell=" | ".join(cells)
        else:
            status=entry.get("status","pending");sampler="—";cell=" | ".join("—" for _ in a.concurrency)
        lines.append(f"| {case.model} | {case.tp} | {'EAGLE3 (3 tokens)' if case.draft else 'Plain'} | {status} | {sampler} | {cell} |")
    lines += ["","\\* Stock native Triton dispatch was not established for this concurrency.",
              "† LightHead qualification or expected replay evidence was not established. Inspect server logs.",
              "TP2 EAGLE3 requests Native compact greedy draft and stochastic target acceleration. The status reports observed replay."]
    if rows:csvwrite(root/"matrix_summary.csv",rows)
    (root/"matrix_summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return lines


def settings(a):
    return dict(devices=a.devices,concurrency=a.concurrency,repeats=a.repeats,
                num_prompts=a.num_prompts,output_len=a.output_len,warmups=a.warmups,
                dataset_sha256=sha(a.input_dataset),skip_witness=a.skip_witness,
                spec_sparse_union=a.spec_sparse_union,tp2_spec_draft_mode="native",fast_defaults_version=2,
                cases=[asdict(c) for c in cases(a)])


def execute(a, *, runner=subprocess.run):
    validate(a)
    root=a.out.resolve()
    if a.dry_run:
        for case in cases(a):
            print(shlex.join(command(a,case,root/case.key/"attempt-001")))
        return 0
    for case in cases(a):
        if case.model==QWEN36 and case.draft and not (Path(case.draft)/"config.json").is_file():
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


def run_locked(a,root,runner):
    spec=settings(a)
    mp=root/"matrix_manifest.json"
    if mp.exists():
        manifest=read(mp)
        if manifest.get("settings")!=spec:
            raise ValueError("matrix workload/settings changed; choose a different --out directory")
    else:
        manifest=dict(settings=spec,complete=False,started_at=utcnow(),
                      results={c.key:dict(status="pending",attempts=[]) for c in cases(a)})
        write(mp,manifest)
    # Recover a completed child even if a previous controller was interrupted
    # before updating the matrix. A failed or incomplete attempt is never reused.
    for case in cases(a):
        entry=manifest["results"][case.key]
        entry.pop("completed_path",None)
        for attempt in reversed(entry["attempts"]):
            path=attempt["path"]
            if read_completed(root/path,case,a):
                entry.update(status="complete",completed_path=path)
                break
        else:
            entry["status"]="pending"
    manifest["complete"]=all(v["status"]=="complete" for v in manifest["results"].values())
    write(mp,manifest);report(root,manifest,a)
    if not manifest["complete"]:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            try:sock.bind(("127.0.0.1",a.port))
            except OSError as exc:raise RuntimeError(f"port {a.port} is occupied; stop the previous benchmark server first") from exc
    selected=cases(a)
    total=len(selected)
    for i,case in enumerate(selected,1):
        entry=manifest["results"][case.key]
        if entry["status"]=="complete":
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
            else:
                entry["status"]="failed"
                print(f"[matrix {i}/{total}] FAILED {case.key}; continuing (see {log})",flush=True)
            write(mp,manifest);report(root,manifest,a)
            if entry["status"]=="complete":break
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
