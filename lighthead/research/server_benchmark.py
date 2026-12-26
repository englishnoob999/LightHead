"""Controlled vLLM HTTP throughput comparison, independent of offline audits."""
import argparse
import contextlib
import csv
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import statistics
import subprocess
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from lighthead.utils.common import csvwrite, read, sha, write
from .route_coverage import report as route_coverage_report, warnings_for_run

MODES = ("stock", "lighthead")
CANDIDATE_GRAPHS = (1,2,3,4,5,6,7,8,16,24,32,40,48,56,64)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--chat-template", help="Local Jinja template override; Qwen4 defaults to its compatibility template")
    p.add_argument("--revision", help="Optional pinned checkpoint revision (metadata remains separate from model name)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--devices", default="0", help="CUDA_VISIBLE_DEVICES for this pair")
    p.add_argument("--tp", type=int, choices=(1,2), default=1)
    p.add_argument("--dtype", choices=("half","bfloat16","auto"), default="half")
    p.add_argument("--base-bits", type=int, choices=(5,6,7), default=5)
    p.add_argument("--tp1-radix-cutoff",action="store_true",help="Experimental exact radix kth lower endpoint for ordinary TP1 large-K CUDA IF")
    p.add_argument("--tp2-dense-topk-triton",action="store_true",help="Experimental exact Triton dense rescue Top-k, avoiding ATen Top-k inside CUDA IF")
    p.add_argument("--tp2-explicit-dense-lt",action="store_true",help="Experimental BF16 TP2: qualified explicit-workspace full projection for local/device dense rescue")
    p.add_argument("--tp2-late-head-init",action="store_true",help="Experimental ordinary TP2: initialize LightHead after real model CUDA Graph capture")
    p.add_argument("--bf16-stock-precision",action="store_true",help="Experimental: preserve Stock BF16 reduction permission; require strict Native qualification, exact M only")
    p.add_argument("--kv-cache-gib", type=float, default=8)
    p.add_argument("--gpu-memory-utilization", type=float, default=.9)
    p.add_argument("--concurrency", type=int, nargs="+", default=[1,8,16,32])
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--async-scheduling", action=argparse.BooleanOptionalAction, default=None,
                   help="Enable/disable asynchronous scheduling for BOTH timed arms; default on for plain decoding")
    p.add_argument("--tp2-decision-readback", choices=("blocking","pinned_event"), default="blocking",
                   help="Ordinary TP2 decision transfer ablation; pinned_event still waits for the verified predicate")
    p.add_argument("--tp2-device-fallback", action=argparse.BooleanOptionalAction, default=None,
                   help="Default on for compatible ordinary TP2: GPU-only Native fallback (extra VRAM); --no-* ablates")
    p.add_argument("--tp2-spec-device-fallback", action=argparse.BooleanOptionalAction, default=None,
                   help="Default on for compatible TP2 FP16 EAGLE3 target recovery; --no-* ablates")
    p.add_argument("--tp2-spec-global-cutoff", action=argparse.BooleanOptionalAction, default=True,
                   help="Share certified rank-local lower bounds for high-M TP2 spec target (default on); --no-* ablates")
    p.add_argument("--tp2-spec-draft", action=argparse.BooleanOptionalAction, default=None,
                   help="TP2 FP16 EAGLE3 greedy draft compact winner merge (default on for compatible settings; --no-* ablates)")
    p.add_argument("--tp2-spec-draft-mode", choices=("certified","native"), default="native",
                   help="Native local argmax + compact winner communication (default); certified is experimental")
    p.add_argument("--tp2-spec-device-profile", action="store_true",
                   help="Untimed same-state GPU-only TP2 target stage timings; requires --spec-shadow and device fallback")
    p.add_argument("--mtp",action="store_true",help="Use checkpoint-native MTP, Native greedy draft and experimental LightHead stochastic target")
    p.add_argument("--mtp-index-share",action="store_true",help="Qwen4 MTP index sharing (requires --mtp)")
    p.add_argument("--draft-model", help="Enable EAGLE3 using this compatible draft checkpoint")
    p.add_argument("--num-speculative-tokens", type=int, default=3)
    p.add_argument("--spec-shadow", action="store_true",
                   help="Untimed LightHead-only same-state speculative target audit, not a throughput benchmark")
    p.add_argument("--spec-timing", action="store_true", help="Untimed TP1 paired spec timing (standalone); TP2 timing requires --spec-shadow")
    p.add_argument("--spec-candidate-overlap", action="store_true",
                   help="With standalone TP1 --spec-timing, measure per-request candidate-list overlap")
    p.add_argument("--spec-timing-every", type=int, default=32,
                   help="Sample one of every N target/draft replays in TP1 --spec-timing")
    p.add_argument("--fused-restore", action="store_true",
                   help="Fuse exact FP32 upper-bound restoration with residual refinement (experimental)")
    p.add_argument("--spec-tiled-seed", action="store_true",
                   help="Experimental exact two-level FP16 coarse seed selection at TP1 speculative M>=64")
    p.add_argument("--spec-tile-max-seed", action="store_true",
                   help="Experimental one FP16 maximum per vocabulary tile (TP1 speculative M>=64)")
    p.add_argument("--spec-tile-max-per-tile",type=int,choices=(1,2,4),default=1,
                   help="Retain 1, 2 or 4 tile maxima via repeated reductions")
    p.add_argument("--spec-prune-native-union",action="store_true",
                   help="Experimental exact-direct kth lower bound prunes Native union candidates")
    p.add_argument("--spec-uncertain-candidates",action="store_true",
                   help="Untimed TP1 exact-direct interval rescue opportunity diagnostic")
    p.add_argument("--spec-seed-quality",action="store_true",
                   help="Same-state raw seed-score cutoff comparison for 1/2/4; untimed TP1 spec diagnostic")
    p.add_argument("--spec-multi-dense-rescue", action="store_true",
                   help="Experimental qualified multiple TP1 speculative dense rescue buckets at M>=64")
    p.add_argument("--spec-sparse-union", action=argparse.BooleanOptionalAction, default=True,
                   help="Compact Native rescue from sparse lists (default on)")
    p.add_argument("--tp2-query-mode", choices=("direct_fused","direct_fused_global"), default="direct_fused_global",
                   help="TP2 ordinary cutoff: shared global lower bound (default) or local-only ablation")
    p.add_argument("--tp2-sampler-rescue", action=argparse.BooleanOptionalAction, default=True,
                   help="Native candidate-only sampling rescue on complete TP2 packets (default on)")
    p.add_argument("--tp2-token-repair", action=argparse.BooleanOptionalAction, default=True,
                   help="Repair only incomplete sampler decisions with an invariant token proof (ordinary FP16 TP2)")
    p.add_argument("--coverage-audit",action="store_true",
                   help="Untimed natural ordinary serving route coverage; no Stock comparison or forced shadow")
    p.add_argument("--tp2-serving-profile", action="store_true",
                   help="Untimed ordinary TP2 dynamic serving stage timing and fallback counters")
    p.add_argument("--tp2-serving-shadow", action="store_true",
                   help="Untimed ordinary TP2 dynamic serving same-state Native token comparison")
    p.add_argument("--tp2-spec-legacy", action="store_true", help="Ablate TP2 row-local head and compact verifier (use Native union/packet sampler)")
    p.add_argument("--num-prompts", type=int, default=128)
    p.add_argument("--num-prompts-c1", type=int, default=16, help="Timed request count at C=1 (default 16, both arms)")
    p.add_argument("--output-len", type=int, default=256)
    p.add_argument("--input-dataset", type=Path, default=Path("spec_bench.jsonl"))
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--max-num-batched-tokens", type=int, default=32768)
    p.add_argument("--temperature", type=float, default=.6)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--top-p", type=float, default=.95)
    p.add_argument("--seed", type=int, default=1270000)
    p.add_argument("--warmups", type=int, default=8)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--startup-timeout", type=float, default=3600)
    p.add_argument("--client-timeout", type=float, default=None,
                   help="Optional per-client deadline (seconds), including witness clients")
    p.add_argument("--allow-witness-failure", action="store_true",
                   help="Continue timed runs with unverified Stock if the untimed witness fails")
    p.add_argument("--platform", default="auto", help="Hardware label (default: detect selected GPU names)")
    p.add_argument("--vocab-size", type=int, help="Override config vocabulary size for dispatch witness")
    p.add_argument("--skip-witness", action="store_true",
                   help="Measure stock without claiming Qrita dispatch (unverified stock label)")
    p.add_argument("--reuse-stock", type=Path, help="Reuse matching completed Stock rows and witness; remeasure changed C1 requests if overridden")
    p.add_argument("--stock-only", action="store_true", help="Measure Stock only, without LightHead or shadow verification")
    p.add_argument("--stock-last", action="store_true", help="Reverse the order of the timed arms")
    return p


def spec_enabled(a):
    return bool(a.draft_model or getattr(a,"mtp",False))


def spec_method(a):
    return "mtp" if getattr(a,"mtp",False) else "eagle3" if a.draft_model else "plain"


def tp2_draft_requested(a):
    compatible=a.tp==2 and bool(a.draft_model) and a.dtype=="half"
    return compatible if a.tp2_spec_draft is None else a.tp2_spec_draft


def bf16_mtp_requested(a):
    return bool(getattr(a,"mtp",False) and a.dtype=="bfloat16")


def device_requested(a,*,speculative=False):
    if speculative:
        compatible=(a.tp==2 and spec_enabled(a) and (a.dtype=="half" or bf16_mtp_requested(a)) and not a.spec_timing and not a.tp2_spec_legacy)
        flag=a.tp2_spec_device_fallback
    else:
        compatible=(a.tp==2 and not spec_enabled(a) and a.dtype in ("half","bfloat16") and not a.tp2_serving_profile and a.tp2_decision_readback=="blocking")
        flag=a.tp2_device_fallback
    return compatible if flag is None else flag


def late_init_ranks(log):
    return {int(r) for r in re.findall(r'TP2 late init rank=(\d+) ready M=\[[0-9][^\]]*\];',log)}


def dense_topk_ranks(log,*,spec=False):
    pattern=(r"TP2 spec Triton dense Top-k rank=(\d+) ready M=\[[0-9][^\]]*\]" if spec else
             r"TP2 Triton dense Top-k rank=(\d+) qualified")
    return {int(r) for r in re.findall(pattern,log)}


def validate(a):
    if getattr(a,"tp1_radix_cutoff",False) and (a.tp!=1 or spec_enabled(a) or a.stock_only or a.dtype not in ("half","bfloat16")):
        raise ValueError("--tp1-radix-cutoff requires ordinary 16-bit TP1")
    if getattr(a,"tp2_dense_topk_triton",False) and (a.tp!=2 or a.stock_only or a.dtype not in ("half","bfloat16")
            or (spec_enabled(a) and (a.tp2_spec_legacy or max(64,2*a.top_k)+1>256 or not device_requested(a,speculative=True)))
            or (not spec_enabled(a) and not device_requested(a))):
        raise ValueError("--tp2-dense-topk-triton needs ordinary or stochastic spec TP2 device fallback (spec W+1<=256)")
    if getattr(a,"tp2_explicit_dense_lt",False) and (a.tp!=2 or spec_enabled(a) or a.stock_only or a.dtype!="bfloat16" or not a.bf16_stock_precision or not device_requested(a)):
        raise ValueError("--tp2-explicit-dense-lt requires ordinary BF16 TP2 Stock precision and device fallback")
    if getattr(a,"tp2_late_head_init",False) and (a.tp!=2 or spec_enabled(a) or a.stock_only or not device_requested(a) or (a.dtype=="bfloat16" and not a.bf16_stock_precision)):
        raise ValueError("--tp2-late-head-init requires ordinary TP2 device fallback and BF16 Stock precision if BF16")
    if getattr(a,"stock_only",False) and (a.reuse_stock or a.stock_last or a.spec_shadow or a.spec_timing or a.coverage_audit or a.tp2_serving_shadow or a.tp2_serving_profile):
        raise ValueError("--stock-only excludes Stock reuse, reversed order and diagnostics")
    if getattr(a,"mtp",False) and a.draft_model:raise ValueError("--mtp and --draft-model are mutually exclusive")
    if getattr(a,"mtp_index_share",False) and not getattr(a,"mtp",False):raise ValueError("--mtp-index-share requires --mtp")
    if getattr(a,"mtp",False) and ((a.dtype not in ("half","bfloat16") and not a.stock_only) or a.tp2_spec_draft):raise ValueError("LightHead MTP requires FP16/BF16 target and Native draft")
    if bf16_mtp_requested(a) and not a.stock_only and not 2.**-20<=a.temperature<=2.**20:
        raise ValueError("BF16 MTP temperature outside certified domain")
    if len(a.devices.split(",")) != a.tp:
        raise ValueError("--devices must list exactly TP visible GPUs")
    if not a.concurrency or len(set(a.concurrency)) != len(a.concurrency) or not all(1<=c<=64 for c in a.concurrency):
        raise ValueError("concurrency must contain distinct values from 1 to 64")
    if min(a.repeats,a.num_prompts,a.output_len,a.max_model_len,a.max_num_batched_tokens,a.top_k,a.startup_timeout) <= 0:
        raise ValueError("positive run settings required")
    if a.client_timeout is not None and (not math.isfinite(a.client_timeout) or a.client_timeout<=0):
        raise ValueError("positive client timeout required")
    if (getattr(a,"num_prompts_c1",None) is not None and a.num_prompts_c1<1) or any(prompt_count(a,c)<c for c in a.concurrency) or a.warmups < 0 or not 0<a.top_p<1 or not 0<a.temperature<float("inf"):
        raise ValueError("need at least C prompts, nonnegative warmups, finite positive temperature and active top-p")
    if not 0<a.gpu_memory_utilization<=1 or not math.isfinite(a.kv_cache_gib) or a.kv_cache_gib<=0:
        raise ValueError("invalid memory budget")
    if not a.input_dataset.is_file():
        raise ValueError(f"dataset missing: {a.input_dataset} (run scripts/prepare_bench.py or recreate compose)")
    if a.spec_shadow and (not spec_enabled(a) or a.reuse_stock):
        raise ValueError("--spec-shadow needs --draft-model or --mtp and does not reuse Stock")
    if a.spec_timing and (not spec_enabled(a) or a.reuse_stock or
                         (a.tp==2 and not a.spec_shadow) or (a.tp==1 and a.spec_shadow)):
        raise ValueError("--spec-timing: TP1 standalone, TP2 with --spec-shadow; no Stock reuse")
    if a.spec_tiled_seed and (a.tp!=1 or not spec_enabled(a) or a.dtype!="half"):
        raise ValueError("--spec-tiled-seed requires FP16 TP1 EAGLE3")
    if a.spec_tile_max_seed and (a.tp!=1 or not spec_enabled(a) or a.dtype!="half" or a.spec_tiled_seed):
        raise ValueError("--spec-tile-max-seed requires FP16 TP1 EAGLE3 and excludes --spec-tiled-seed")
    if a.spec_tile_max_per_tile!=1 and not a.spec_tile_max_seed:
        raise ValueError("--spec-tile-max-per-tile requires --spec-tile-max-seed")
    if a.spec_prune_native_union and (a.tp!=1 or not spec_enabled(a) or a.dtype!="half"):
        raise ValueError("--spec-prune-native-union requires FP16 TP1 EAGLE3")
    if a.spec_uncertain_candidates and (not a.spec_timing or a.tp!=1 or a.dtype!="half"):
        raise ValueError("--spec-uncertain-candidates requires FP16 TP1 standalone --spec-timing")
    if a.spec_seed_quality and (not a.spec_timing or a.tp!=1 or a.dtype!="half"):
        raise ValueError("--spec-seed-quality requires FP16 TP1 standalone --spec-timing")
    if a.spec_multi_dense_rescue and (a.tp!=1 or not spec_enabled(a) or a.dtype!="half"):
        raise ValueError("--spec-multi-dense-rescue requires FP16 TP1 EAGLE3")
    if a.spec_candidate_overlap and (not a.spec_timing or a.tp!=1 or a.fused_restore):
        raise ValueError("--spec-candidate-overlap needs TP1 --spec-timing without fused restore")
    if a.spec_timing_every<1:
        raise ValueError("spec timing interval must be positive")
    if a.spec_timing_every!=32 and (not a.spec_timing or a.tp!=1):
        raise ValueError("--spec-timing-every only controls standalone TP1 spec timing")
    if (a.tp2_serving_profile or a.tp2_serving_shadow) and (
            a.tp!=2 or spec_enabled(a) or a.reuse_stock or (a.tp2_serving_profile and a.tp2_serving_shadow)):
        raise ValueError("TP2 serving profiling/shadow requires ordinary TP2, no Stock reuse; run separately")
    if device_requested(a) and (a.tp!=2 or spec_enabled(a) or a.dtype not in ("half","bfloat16") or a.tp2_serving_profile or a.tp2_decision_readback!="blocking"):
        raise ValueError("--tp2-device-fallback requires ordinary FP16/BF16 TP2 without host-only profile/readback ablation")
    if a.coverage_audit and (spec_enabled(a) or a.reuse_stock or a.tp2_serving_profile or a.tp2_serving_shadow):
        raise ValueError("--coverage-audit requires ordinary serving without Stock reuse or shadow/profile")
    if a.tp2_spec_draft and (a.tp!=2 or not spec_enabled(a) or a.dtype!="half"):
        raise ValueError("--tp2-spec-draft requires FP16 TP2 EAGLE3")
    if a.tp2_spec_device_profile and (not device_requested(a,speculative=True) or not a.spec_shadow or a.spec_timing):
        raise ValueError("--tp2-spec-device-profile needs --tp2-spec-device-fallback and --spec-shadow")
    if device_requested(a,speculative=True) and (a.tp!=2 or not spec_enabled(a) or (a.dtype!="half" and not bf16_mtp_requested(a)) or a.spec_timing or a.tp2_spec_legacy):
        raise ValueError("--tp2-spec-device-fallback requires standard compact stochastic FP16 TP2 speculative or BF16 TP2 MTP without timing ablation")
    if a.tp2_decision_readback!="blocking" and (a.tp!=2 or spec_enabled(a)):
        raise ValueError("--tp2-decision-readback pinned_event requires ordinary TP2")
    if a.tp2_spec_legacy and (not spec_enabled(a) or a.tp!=2):
        raise ValueError("--tp2-spec-legacy requires TP2 speculative decoding")
    if spec_enabled(a):
        if a.num_speculative_tokens<1:
            raise ValueError("positive speculative token count required")
        if a.base_bits!=5 and not a.stock_only and not bf16_mtp_requested(a):
            raise ValueError("speculative LightHead currently supports progressive INT5; use --base-bits 5")
        # Default serving support is bounded by 128 verification rows.
        if (1+a.num_speculative_tokens)*max(a.concurrency)>128:
            raise ValueError("speculative target M exceeds 128; reduce concurrency or speculative tokens")
    if a.vocab_size is not None and a.vocab_size<1:
        raise ValueError("positive vocabulary size required")


def server_command(a):
    m=max(a.concurrency)
    sizes=sorted(set([x for x in CANDIDATE_GRAPHS if x<=m]+a.concurrency))
    # Request sizes are shared by both arms. vLLM may pad intermediate
    # request counts to the next capture size.
    # EAGLE3 needs PIECEWISE so the draft sampler can call LightHead outside
    # vLLM's full draft graph. Both measured arms use exactly the same mode.
    graph_config=(dict(cudagraph_mode="PIECEWISE") if spec_enabled(a) else
                  dict(cudagraph_mode="FULL_AND_PIECEWISE",decode_cudagraph_capture_request_sizes=sizes))
    compile_config=json.dumps(graph_config,separators=(",",":"))
    args=["vllm","serve",a.model,"--host","127.0.0.1","--port",str(a.port),
          "--dtype",a.dtype,"--tensor-parallel-size",str(a.tp),
          "--linear-backend","auto","--language-model-only",
          "--max-model-len",str(a.max_model_len),"--max-num-seqs",str(m),
          "--max-num-batched-tokens",str(a.max_num_batched_tokens),
          "--gpu-memory-utilization",str(a.gpu_memory_utilization),
          "--kv-cache-memory-bytes",str(int(a.kv_cache_gib*1024**3)),
          "--generation-config","vllm","--no-enable-prefix-caching",
          ]
    # Preserve the existing default and explicitly change both configurations
    # only for a requested scheduler ablation. Spec retains its historical
    # implicit scheduling default unless explicitly requested.
    if a.async_scheduling is not None:
        args+=["--async-scheduling" if a.async_scheduling else "--no-async-scheduling"]
    elif not spec_enabled(a):args+=["--async-scheduling"]
    args+=["--compilation-config",compile_config]
    if spec_enabled(a):
        if getattr(a,"mtp",False):
            spec=dict(method="mtp",num_speculative_tokens=a.num_speculative_tokens,
                      draft_sample_method="greedy",rejection_sample_method="standard",
                      enable_adaptive_verification=False)
            if getattr(a,"mtp_index_share",False):spec["index_share_for_mtp_iteration"]=True
        else:
            spec=dict(method="eagle3",model=a.draft_model,num_speculative_tokens=a.num_speculative_tokens,
                      draft_sample_method="greedy",rejection_sample_method="standard")
        args+=["--speculative-config",json.dumps(spec,separators=(",",":"))]
    if a.revision:args+=["--revision",a.revision]
    if getattr(a,"chat_template",None):args+=["--chat-template",a.chat_template]
    return args


def server_env(a, mode, witness_dir=None, base=None):
    # Clean only LightHead runtime overrides and known diagnostic/precision
    # flags, not cache paths, HF credentials, CUDA installation or network.
    env=dict(os.environ if base is None else base)
    keep={"LIGHTHEAD_CACHE_DIR"}
    for k in tuple(env):
        if (k.startswith("LIGHTHEAD_") and k not in keep) or k.startswith("HS") or k in (
            "USE_LIGHTHEAD","VLLM_PLUGINS","VLLM_BATCH_INVARIANT",
            "VLLM_HUMMING_INPUT_QUANT_CONFIG","CUBLAS_WORKSPACE_CONFIG",
            "VLLM_MARLIN_USE_ATOMIC_ADD"):
            env.pop(k,None)
    env.update(CUDA_VISIBLE_DEVICES=a.devices,VLLM_ENABLE_V1_MULTIPROCESSING="0",
               VLLM_USE_FLASHINFER_SAMPLER="0",
               USE_LIGHTHEAD="1" if mode=="lighthead" else "0",
               VLLM_PLUGINS="lighthead" if mode=="lighthead" or witness_dir else "")
    if mode=="lighthead":
        # Independent GPU preset verifier: no optimization override in the
        # default arm, but retain the same vLLM server configuration.
        if getattr(a,"verify_preset",False):
            env["LIGHTHEAD_VERIFY_PRESET_REPLAY"]="1"
        if getattr(a,"runtime_defaults",False):
            return env
        env.update(LIGHTHEAD_MAX_M=str(max(a.concurrency)*(1+a.num_speculative_tokens if spec_enabled(a) else 1)),LIGHTHEAD_PROGRESSIVE_BASE_BITS=str(a.base_bits),
                   LIGHTHEAD_TOP_K=str(a.top_k),LIGHTHEAD_TOP_P=str(a.top_p),
                   LIGHTHEAD_TEMPERATURE=str(a.temperature))
        from lighthead.integration.defaults import MEASURED_ROUTE_ENV,MTP_TARGET_ENV
        for flag,key in MEASURED_ROUTE_ENV.items():
            env[key]="1" if getattr(a,flag[2:].replace("-","_"),False) else "0"
        if getattr(a,"tp2_late_head_init",False):env["LIGHTHEAD_EXPERIMENTAL_TP2_LATE_INIT"]="1"
        env[MTP_TARGET_ENV]="1" if getattr(a,"mtp",False) else "0"
        if a.fused_restore:env["LIGHTHEAD_FUSED_RESTORE"]="1"
        if a.coverage_audit:
            if a.tp==1:env["LIGHTHEAD_SERVING_DIAGNOSTICS_FILE"]=str(a.out.resolve()/"lighthead"/"route_diagnostics.json")
            else:env.update(LIGHTHEAD_TP2_SERVING_DIAGNOSTICS="1",LIGHTHEAD_TP2_DEVICE_COVERAGE="1")
        if spec_enabled(a):
            if a.spec_tiled_seed:env["LIGHTHEAD_SPEC_TILED_SEED"]="1"
            if a.spec_prune_native_union:env["LIGHTHEAD_SPEC_PRUNE_NATIVE_UNION"]="1"
            if a.spec_tile_max_seed:env.update(LIGHTHEAD_SPEC_TILE_MAX_SEED="1",LIGHTHEAD_SPEC_TILE_MAX_PER_TILE=str(a.spec_tile_max_per_tile))
            if a.spec_multi_dense_rescue:env["LIGHTHEAD_SPEC_MULTI_DENSE_RESCUE"]="1"
            env["LIGHTHEAD_SPEC_SPARSE_UNION"]="1" if a.spec_sparse_union else "0"
            env.update(LIGHTHEAD_SPEC_DRAFT="1" if a.draft_model and (a.tp==1 or tp2_draft_requested(a)) else "0",
                       LIGHTHEAD_SPEC_TARGET_SAMPLING="stochastic",LIGHTHEAD_SPEC_TARGET_TOP_K=str(a.top_k))
            if a.spec_shadow:env["LIGHTHEAD_SPEC_TARGET_SHADOW"]="1"
            env["LIGHTHEAD_TP2_SPEC_DEVICE_FALLBACK"]="1" if device_requested(a,speculative=True) else "0"
            if a.tp2_spec_device_profile:env["LIGHTHEAD_TP2_SPEC_DEVICE_PROFILE"]="1"
            if a.spec_timing:env["LIGHTHEAD_TP2_SPEC_TIMING" if a.tp==2 else "LIGHTHEAD_SPEC_TIMING"]="1"
            if a.spec_timing and a.tp==1:
                env["LIGHTHEAD_SPEC_TIMING_EVERY"]=str(a.spec_timing_every)
                if a.spec_candidate_overlap:env["LIGHTHEAD_SPEC_CANDIDATE_OVERLAP"]="1"
                if a.spec_seed_quality:env["LIGHTHEAD_SPEC_SEED_QUALITY"]="1"
                if a.spec_uncertain_candidates:env["LIGHTHEAD_SPEC_UNCERTAIN_CANDIDATES"]="1"
            if a.tp==2:
                if tp2_draft_requested(a):env["LIGHTHEAD_TP2_SPEC_DRAFT_MODE"]=a.tp2_spec_draft_mode
                env["LIGHTHEAD_TP2_SPEC_GLOBAL_CUTOFF"]="1" if a.tp2_spec_global_cutoff and not a.tp2_spec_legacy else "0"
            if a.tp2_spec_legacy:env["LIGHTHEAD_TP2_SPEC_FAST"]="0"
        elif a.tp==2:
            env.update(LIGHTHEAD_TP2_QUERY_FALLBACK="1",LIGHTHEAD_TP2_QUERY_MODE=a.tp2_query_mode,
                       LIGHTHEAD_TP2_SAMPLER_RESCUE="1" if a.tp2_sampler_rescue else "0",
                       LIGHTHEAD_TP2_TOKEN_REPAIR="1" if a.tp2_token_repair else "0")
            env["LIGHTHEAD_TP2_DEVICE_FALLBACK"]="1" if device_requested(a) else "0"
            if a.tp2_decision_readback!="blocking":
                env["LIGHTHEAD_TP2_DECISION_READBACK"]=a.tp2_decision_readback
            if a.tp2_serving_profile:env["LIGHTHEAD_TP2_SERVING_PROFILE"]="1"
            if a.tp2_serving_shadow:env["LIGHTHEAD_TP2_SERVING_SHADOW"]="1"
    if witness_dir:
        env["LIGHTHEAD_QRITA_WITNESS_DIR"]=str(witness_dir)
    return env


def prompt_count(a,c):
    override=getattr(a,"num_prompts_c1",None)
    return override if c==1 and override is not None else a.num_prompts


def client_command(a,c,*,witness=False):
    # Use the same proven CLI flags and dataset for both timing arms.
    return ["vllm","bench","serve","--backend","openai-chat",
            "--host","127.0.0.1","--port",str(a.port),
            "--endpoint","/v1/chat/completions","--dataset-name","spec_bench",
            "--dataset-path",str(a.input_dataset.resolve()),
            "--spec-bench-output-len",str(min(a.output_len,16) if witness else a.output_len),
            "--num-prompts",str(c if witness else prompt_count(a,c)),
            "--max-concurrency",str(c),"--request-rate","inf",
            "--temperature",str(a.temperature),"--top-k",str(a.top_k),
            "--top-p",str(a.top_p),"--seed",str(a.seed),
            "--num-warmups",str(1 if witness else a.warmups),
            "--extra-body",'{"chat_template_kwargs":{"enable_thinking":false}}']


def parse_log(text,expected):
    def value(label, integer=False, required=True):
        matches=re.findall(r"^"+re.escape(label)+r":\s*([0-9]+(?:\.[0-9]+)?)\s*$",text,re.M)
        if not matches:
            if required:raise ValueError(f"missing {label} in benchmark output")
            return None
        return int(matches[-1]) if integer else float(matches[-1])
    ok=value("Successful requests",True); failed=value("Failed requests",True)
    if ok!=expected or failed:
        raise ValueError(f"benchmark requests failed/incomplete: {ok}/{expected}, failures={failed}")
    tok=value("Output token throughput (tok/s)")
    if not math.isfinite(tok) or tok<=0:raise ValueError("invalid measured throughput")
    return dict(successful_requests=ok,failed_requests=failed,output_tok_s=tok,
                output_tokens=value("Total generated tokens",True,False),
                input_tokens=value("Total input tokens",True,False),
                duration_s=value("Benchmark duration (s)",False,False),
                mean_ttft_ms=value("Mean TTFT (ms)",False,False),
                p99_ttft_ms=value("P99 TTFT (ms)",False,False),
                mean_tpot_ms=value("Mean TPOT (ms)",False,False),
                p99_tpot_ms=value("P99 TPOT (ms)",False,False))


def run_client(a,c,log,*,witness=False):
    cmd=client_command(a,c,witness=witness)
    with Path(log).open("w") as f:
        try:
            result=subprocess.run(cmd,env=server_env(a,"stock"),stdout=f,stderr=subprocess.STDOUT,
                                  timeout=a.client_timeout)
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"benchmark client timed out after {a.client_timeout:g}s; see {log}") from exc
    if result.returncode:
        raise RuntimeError(f"client failed ({result.returncode}); see {log}")
    return parse_log(Path(log).read_text(errors="replace"),c if witness else prompt_count(a,c))


def wait_ready(proc,a,log):
    deadline=time.monotonic()+a.startup_timeout
    while time.monotonic()<deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited ({proc.returncode}); see {log}")
        try:
            with urlopen(f"http://127.0.0.1:{a.port}/health",timeout=2) as r:
                if r.status==200:return
        except (OSError,TimeoutError):
            pass
        time.sleep(2)
    raise TimeoutError(f"server startup timed out; see {log}")


def stop_server(proc):
    # The subprocess is the leader of its own session; never kill an
    # unrelated vLLM instance or the invoking shell.
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid,signal.SIGTERM)
    try:proc.wait(timeout=45)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):os.killpg(proc.pid,signal.SIGKILL)
        proc.wait()
    # Workers can outlive the launcher; allow a short grace period.
    deadline=time.monotonic()+5
    while time.monotonic()<deadline:
        try:os.killpg(proc.pid,0)
        except ProcessLookupError:return
        time.sleep(.2)
    with contextlib.suppress(ProcessLookupError):os.killpg(proc.pid,signal.SIGKILL)


class ChatPreflightError(RuntimeError):
    pass


def chat_preflight(a,log):
    """One untimed chat request, with the HTTP error body retained."""
    body=dict(model=a.model,messages=[{"role":"user","content":"Say hello."}],
              max_tokens=1,stream=False,temperature=a.temperature,top_k=a.top_k,
              top_p=a.top_p,seed=a.seed,chat_template_kwargs={"enable_thinking":False})
    req=Request(f"http://127.0.0.1:{a.port}/v1/chat/completions",
                data=json.dumps(body).encode(),headers={"Content-Type":"application/json"},method="POST")
    try:
        with urlopen(req,timeout=60) as response:
            result=response.read().decode("utf-8",errors="replace")
            Path(log).write_text(f"HTTP {response.status}\n{result}\n")
    except HTTPError as exc:
        result=exc.read().decode("utf-8",errors="replace")
        Path(log).write_text(f"HTTP {exc.code}\n{result}\n")
        raise ChatPreflightError(f"chat preflight HTTP {exc.code}: {result[:4096]} (see {log})") from exc


@contextlib.contextmanager
def server(a,mode,log,*,witness_dir=None,stage_profile_dir=None,stage_profile_every=8,stage_profile_model_graph=False,stage_profile_initialized_stock=False,stage_profile_nccl_group=False,stage_profile_nccl_graph=False,stage_profile_released_stock=False,stage_profile_startup_cut=None):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        try:s.bind(("127.0.0.1",a.port))
        except OSError as exc:raise RuntimeError(f"port {a.port} is occupied; stop your previous server or choose --port") from exc
    with Path(log).open("w") as f:
        env=server_env(a,mode,witness_dir)
        if stage_profile_dir is not None:
            env.update(VLLM_PLUGINS="lighthead",LIGHTHEAD_DECODE_PROFILE_DIR=str(stage_profile_dir),
                       LIGHTHEAD_DECODE_PROFILE_EVERY=str(stage_profile_every))
            if stage_profile_model_graph:env["LIGHTHEAD_DECODE_MODEL_GRAPH"]="1"
            if stage_profile_nccl_group or stage_profile_nccl_graph:
                if mode!="stock" or a.tp!=2 or spec_enabled(a):raise ValueError("NCCL group control requires ordinary TP2 Stock")
                env["LIGHTHEAD_DECODE_NCCL_GRAPH_ONLY" if stage_profile_nccl_graph else "LIGHTHEAD_DECODE_NCCL_GROUP_ONLY"]="1"
            if stage_profile_initialized_stock:
                if mode!="lighthead" or a.tp!=2 or spec_enabled(a):raise ValueError("initialized Stock requires ordinary TP2 LightHead")
                env["LIGHTHEAD_TP2_INITIALIZED_STOCK"]="1"
            if stage_profile_startup_cut is not None:
                if not stage_profile_initialized_stock or not getattr(a,"tp2_late_head_init",False) or stage_profile_startup_cut not in ("metadata","native","warmup","captured","single_replay","single_replay_local","single_replay_no_if","single_replay_empty_if","single_replay_keep_tiled","single_replay_keep_dense","single_replay_keep_sampler","single_replay_keep_dense_gemm","single_replay_keep_dense_post","single_replay_keep_dense_no_topk","single_replay_side","bypass_replayed","forced_replayed","replayed","collective"):raise ValueError("invalid startup cut diagnostic")
                env["LIGHTHEAD_TP2_STARTUP_CUT"]=stage_profile_startup_cut
            if stage_profile_released_stock:
                if not stage_profile_initialized_stock or not getattr(a,"tp2_late_head_init",False):raise ValueError("release control requires initialized Stock and late init")
                env["LIGHTHEAD_TP2_RELEASE_INITIALIZED"]="1"
        proc=subprocess.Popen(server_command(a),env=env,
                              stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            wait_ready(proc,a,log)
            if getattr(a,"chat_template",None):
                if witness_dir:(witness_dir/"phase.txt").write_text("preflight")
                chat_preflight(a,Path(log).with_name("chat_preflight.log"))
                if witness_dir:(witness_dir/"phase.txt").write_text("startup")
            yield
        finally:stop_server(proc)


def checkpoint_metadata(a):
    """Pin the checkpoint revision and any Qwen4 compatibility template."""
    from lighthead.integration.vllm.contract import text_config,QWEN4_TYPES
    path=Path(a.model)/"config.json"
    local=path.is_file()
    if not local:
        from huggingface_hub import hf_hub_download
        path=Path(hf_hub_download(a.model,"config.json",revision=a.revision))
        if path.parent.parent.name=="snapshots":
            a.revision=path.parent.name
    cfg=read(path)
    text=text_config(cfg,performance=True)
    metadata=dict(vocab_size=a.vocab_size or int(text["vocab_size"]),config_sha256=sha(path))
    template=getattr(a,"chat_template",None)
    if not template and (cfg.get("model_type") in QWEN4_TYPES or text.get("model_type") in QWEN4_TYPES):
        # The official Qwen4 and Brian6145 AWQ release document this Jinja
        # compatibility file for clients relying on chat templates.
        name="tokenizer-compat/chat_template.jinja"
        candidate=path.parent/name
        if candidate.is_file():
            template=str(candidate)
        elif not local:
            from huggingface_hub.errors import EntryNotFoundError
            try:
                template=hf_hub_download(a.model,name,revision=a.revision)
            except EntryNotFoundError:
                # Some quantized repos omit the upstream tokenizer-compat files.
                template=hf_hub_download("Qwen/Qwen4-35B-A3B",name,revision="419177e")
        else:
            from huggingface_hub import hf_hub_download
            template=hf_hub_download("Qwen/Qwen4-35B-A3B",name,revision="419177e")
    if template:
        template=Path(template).absolute()
        if not template.is_file():raise ValueError(f"chat template missing: {template}")
        # Preserve the snapshot path (do not resolve the cache symlink to a blob).
        a.chat_template=str(template)
        metadata["chat_template_sha256"]=sha(template)
    return metadata


def witness_evidence(root,vocab,cs):
    workers=[]
    for p in sorted(Path(root).glob("worker_*.json")):
        z=read(p)
        z["dispatches"]=[d for d in z["dispatches"]
                         if len(d.get("shape",[]))==2 and d["shape"][1]==vocab]
        if z["dispatches"]:workers.append(z)
    seen={str(c):any(d["phase"]==f"probe_c{c}" or (d["captured"] and d["shape"][0]==c)
                     for w in workers for d in w["dispatches"]) for c in cs}
    # An attribution-free vendor kernel is not identified as Qrita merely
    # because it is a Triton implementation.
    if not workers:label="stock_unverified"
    elif all(w.get("qrita_source_marker") for w in workers):label="qrita"
    else:label="native_triton_top_k_top_p"
    return dict(sampler=label,full_vocab_dispatch_confirmed=bool(workers),
                vocab_size=vocab,per_c_witness=seen,workers=workers,
                witness_not_in_timed_arms=True)


def speculative_evidence(log,tp):
    def role_shapes(role):
        if tp==1:
            matches=re.findall(r"\[LightHead\] TP1 speculative "+role+r" ready M=\[([^\]]*)\]",log)
            return sorted(int(x) for x in matches[-1].split(",") if x.strip()) if matches else []
        matches=re.findall(r"\[LightHead\] TP2 speculative "+role+r" rank=(\d+) ready M=\[([^\]]*)\]",log)
        by_rank={int(rank):set(int(x) for x in shapes.split(",") if x.strip()) for rank,shapes in matches}
        return sorted(set.intersection(*by_rank.values())) if len(by_rank)==tp else []
    target_role="target_sampling"
    target_shapes=role_shapes(target_role)
    draft_shapes=role_shapes("draft")
    target_replay=bool(re.search(r"\[LightHead\] TP"+str(tp)+r" speculative "+target_role+r" (?:replay|accelerated) M=",log))
    draft_replay=bool(re.search(r"\[LightHead\] TP"+str(tp)+r" speculative draft replay M=",log))
    status=("target_and_draft_replay" if target_replay and draft_replay else
            "target_replay_only" if target_replay else
            "draft_replay_only" if draft_replay else "no_spec_replay_observed")
    result=dict(target_shapes=target_shapes,draft_shapes=draft_shapes,target_replay=target_replay,
                draft_replay=draft_replay,status=status)
    if tp==1:
        selected=re.findall(r"TP1 speculative draft selected route=(\w+)",log)
        if selected:result["draft_selected_route"]=selected[-1]
        native_ready=re.findall(r"TP1 speculative draft ready M=\[[^\]]*\][^\n]*?native compact M=\[([^\]]*)\]",log)
        if native_ready:
            result["draft_native_compact_ready_shapes"]=sorted(map(int,filter(str.strip,native_ready[-1].split(","))))
            result["draft_native_compact_replay_shapes"]=sorted(set(map(int,re.findall(
                r"TP1 speculative draft replay M=(\d+) Q=\d+ mode=native_compact",log))))
    if tp==2:
        mode_rows=re.findall(r"TP2 (?:FP16|BF16) MTP verifier rank=(\d+) M=(\d+) route=(\w+) qualified",log)
        if mode_rows:
            result["mtp_verifier_modes_by_rank"]={str(r):{str(m):mode for rank,m,mode in mode_rows if int(rank)==r} for r in range(tp)}
        draft_replays=re.findall(r"TP2 speculative draft replay M=(\d+) Q=(\d+) mode=(certified|native_compact) rank=(\d+)",log)
        if draft_replays:
            def replay_shapes(mode):
                by_rank={r:{int(m) for m,q,kind,rank in draft_replays if kind==mode and int(rank)==r} for r in range(tp)}
                return sorted(set.intersection(*by_rank.values()))
            cert=replay_shapes("certified");native=replay_shapes("native_compact")
            result.update(draft_certified_replay_shapes=cert,draft_native_compact_replay_shapes=native,
                          draft_replay=bool(cert or native))
            result["status"]=("target_and_draft_replay" if target_replay and result["draft_replay"] else
                              "target_replay_only" if target_replay else
                              "draft_replay_only" if result["draft_replay"] else "no_spec_replay_observed")
        shared=re.findall(r"TP2 speculative global cutoff rank=(\d+) ready Q=\[([^\]]*)\] actual M=\[([^\]]*)\]",log)
        if shared:
            def common(i):
                by_rank={int(v[0]):set(int(x) for x in v[i].split(",") if x.strip()) for v in shared}
                return sorted(set.intersection(*by_rank.values())) if len(by_rank)==tp else []
            result.update(global_cutoff_shapes=common(1),global_cutoff_actual_m=common(2))
            replays=re.findall(r"TP2 speculative global cutoff replay M=(\d+) Q=(\d+) steps=(\d+)/(\d+) rows=(\d+)/(\d+)",log)
            result.update(global_cutoff_replay=bool(replays),
                global_cutoff_sampled_steps=max((int(x[2]) for x in replays),default=0),
                global_cutoff_sampled_rows=max((int(x[4]) for x in replays),default=0))
    return result


def device_fallback_evidence(log):
    match=re.findall(r"TP2 device fallback rank=(\d+) ready M=\[([^\]]*)\] extra_allocated_bytes=(\d+)",log)
    by_rank={int(rank):set(int(x) for x in shapes.split(",") if x.strip()) for rank,shapes,_ in match}
    ready=sorted(set.intersection(*by_rank.values())) if len(by_rank)==2 else []
    replay=re.findall(r"TP2 device fallback replay M=(\d+) Q=(\d+); no CPU decision readback steps=(\d+)/(\d+) rows=(\d+)/(\d+)",log)
    audits=re.findall(r"TP2 device shadow steps=(\d+) rows=(\d+) fallback_steps=(\d+) fallback_rows=(\d+)(?: forced_steps=(\d+))?",log)
    return dict(ready_shapes=ready,replay=bool(replay),replayed_steps=max((int(x[2]) for x in replay),default=0),
        total_steps=max((int(x[3]) for x in replay),default=0),
        replayed_rows=max((int(x[4]) for x in replay),default=0),total_rows=max((int(x[5]) for x in replay),default=0),
        shadow_fallback_steps=max((int(x[2]) for x in audits),default=0),
        shadow_fallback_rows=max((int(x[3]) for x in audits),default=0),
        shadow_forced_steps=max((int(x[4] or 0) for x in audits),default=0),
        extra_allocated_bytes={str(rank):int(size) for rank,_,size in match})


def spec_device_evidence(log):
    match=re.findall(r"TP2 spec device fallback rank=(\d+) ready M=\[([^\]]*)\] extra_allocated_bytes=(\d+)",log)
    by_rank={int(rank):set(int(x) for x in shapes.split(",") if x.strip()) for rank,shapes,_ in match}
    ready=sorted(set.intersection(*by_rank.values())) if len(by_rank)==2 else []
    replay=re.findall(r"TP2 spec device fallback replay M=(\d+) Q=(\d+); no CPU decision readback steps=(\d+)/(\d+) rows=(\d+)/(\d+)",log)
    stats=re.findall(r"TP2 spec device stats steps=(\d+) rows=(\d+) compact=(\d+) sampler_rescue=(\d+) native_packet=(\d+) full_head=(\d+)",log)
    audits=re.findall(r"TP2 spec device shadow steps=(\d+) rows=(\d+) forced_full=(\d+) forced_packet=(\d+)",log)
    sampled=max((tuple(map(int,v)) for v in stats),default=(0,0,0,0,0,0))
    return dict(ready_shapes=ready,replay=bool(replay),replayed_steps=max((int(x[2]) for x in replay),default=0),
        total_steps=max((int(x[3]) for x in replay),default=0),
        replayed_rows=max((int(x[4]) for x in replay),default=0),total_rows=max((int(x[5]) for x in replay),default=0),
        shadow_steps=max((int(x[0]) for x in audits),default=0),shadow_rows=max((int(x[1]) for x in audits),default=0),
        shadow_forced_full=max((int(x[2]) for x in audits),default=0),shadow_forced_packet=max((int(x[3]) for x in audits),default=0),
        sampled_gpu_counters=dict(zip(("steps","rows","compact","sampler_rescue","native_packet","full_head"),sampled)),
        extra_allocated_bytes={str(rank):int(size) for rank,_,size in match})


def ready_shapes(log,tp):
    if tp==1:
        matches=re.findall(r"\[LightHead\] TP1 ready M=\[([^\]]*)\]",log)
        return sorted(int(x) for x in matches[-1].split(",") if x.strip()) if matches else []
    matches=re.findall(r"\[LightHead\] TP2 rank=(\d+) ready M=\[([^\]]*)\]",log)
    by_rank={int(rank):set(int(x) for x in shapes.split(",") if x.strip())
             for rank,shapes in matches}
    return sorted(set.intersection(*by_rank.values())) if len(by_rank)==tp else []


def summary(rows,a,evidence,shapes,spec_evidence=None):
    result=[]
    for c in a.concurrency:
        d={mode:[r["output_tok_s"] for r in rows if r["mode"]==mode and r["c"]==c] for mode in MODES}
        stock_only=getattr(a,"stock_only",False)
        if not d["stock"] or (not stock_only and not d["lighthead"]):continue
        s=statistics.median(d["stock"])
        l=None if stock_only else statistics.median(d["lighthead"])
        result.append(dict(model=a.model,platform=a.platform,tp=a.tp,c=c,stock_sampler=evidence["sampler"] if evidence["per_c_witness"].get(str(c),False) else "stock_unverified",
                           stock_dispatch_witnessed=evidence["per_c_witness"].get(str(c),False),
                           lighthead_qualified_shapes=";".join(map(str,shapes)),
                           decoding=spec_method(a),
                           draft_model=a.draft_model or "",num_speculative_tokens=a.num_speculative_tokens if spec_enabled(a) else 0,
                           acceleration_status="stock_only" if stock_only else spec_evidence["status"] if spec_evidence else ("qualified" if shapes else "not_qualified"),
                           draft_qualified_shapes=";".join(map(str,spec_evidence["draft_shapes"])) if spec_evidence else "",
                           num_prompts=prompt_count(a,c),stock_tok_s=s,lighthead_tok_s=l,gain_pct=None if l is None else 100*(l/s-1),
                           stock_repeats=len(d["stock"]),lighthead_repeats=len(d["lighthead"]),
                           stock_min=min(d["stock"]),stock_max=max(d["stock"]),
                           lighthead_min=min(d["lighthead"],default=None),lighthead_max=max(d["lighthead"],default=None)))
    return result


def version(package):
    try:return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:return None


def capture_command(args):
    try:return subprocess.run(args,capture_output=True,text=True,timeout=15,check=True).stdout.strip()
    except (OSError,subprocess.SubprocessError):return None


def reuse_stock(source, manifest, a):
    """Reuse only matching, complete measured Stock data, never a new witness."""
    source=Path(source).resolve()
    old=read(source/"manifest.json")
    if not old.get("complete"):
        raise ValueError("reused Stock run must have a complete manifest")
    # Bit-width, repeat count, output directory, and measurement order may
    # change. Model, serving configuration, workload, device and sampler may not.
    for key in ("server_command","checkpoint","dataset_sha256","vllm_version","torch_version"):
        if old.get(key)!=manifest.get(key):
            raise ValueError(f"reused Stock configuration differs: {key}")
    for key in ("model","platform","devices","tp","dtype","concurrency","num_prompts",
                "output_len","temperature","top_k","top_p","seed","warmups"):
        if old["settings"].get(key)!=manifest["settings"].get(key):
            raise ValueError(f"reused Stock setting differs: {key}")
    if old["timed_server_environment"]["stock"]!=manifest["timed_server_environment"]["stock"]:
        raise ValueError("reused Stock sampler environment differs")
    # Topology is stable on the same host, unlike dynamic nvidia-smi utilization.
    if old.get("gpu_topology") and manifest.get("gpu_topology") and old["gpu_topology"]!=manifest["gpu_topology"]:
        raise ValueError("reused Stock GPU topology differs")
    evidence=read(source/"qrita_evidence.json")
    old_settings=argparse.Namespace(**old["settings"])
    changed={c for c in a.concurrency if prompt_count(old_settings,c)!=prompt_count(a,c)}
    rows=[];seen=set()
    with (source/"speed.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["mode"]!="stock":continue
            for key in ("tp","c","repeat","successful_requests","failed_requests","output_tokens","input_tokens"):
                if key in row:row[key]=int(row[key]) if row[key] else None
            for key in ("output_tok_s","duration_s","mean_ttft_ms","p99_ttft_ms","mean_tpot_ms","p99_tpot_ms"):
                if key in row:row[key]=float(row[key]) if row[key] else None
            ident=(row["c"],row["repeat"])
            if (ident in seen or row["c"] not in a.concurrency or row["repeat"]<1 or
                row["model"]!=a.model or row["platform"]!=a.platform or row["tp"]!=a.tp or
                row["successful_requests"]!=prompt_count(old_settings,row["c"]) or row["failed_requests"]!=0 or
                row["output_tok_s"] is None or not math.isfinite(row["output_tok_s"]) or row["output_tok_s"]<=0):
                raise ValueError("invalid reused Stock measurement")
            seen.add(ident);rows.append(row)
    counts={c:sum(r["c"]==c for r in rows) for c in a.concurrency}
    expected=old.get("stock_reused_repeats",old["settings"]["repeats"])
    by_c=old.get("stock_repeats_by_c",{})
    if not counts or any(n!=by_c.get(str(c),expected) for c,n in counts.items()):
        raise ValueError("reused Stock measurements are incomplete")
    if any({r["repeat"] for r in rows if r["c"]==c}!=set(range(1,counts[c]+1)) for c in a.concurrency):
        raise ValueError("reused Stock repeat sequence is incomplete")
    # Only the explicit C1 override may change the workload. Measure that
    # concurrency again in both arms; retain identical Stock C8/C16/C32.
    return [r for r in rows if r["c"] not in changed],evidence


def run(a):
    validate(a)
    required_device=a.tp2_device_fallback is True
    required_spec_device=a.tp2_spec_device_fallback is True
    a=argparse.Namespace(**vars(a))
    from .platform import is_auto,detect_gpu_names,platform_label
    if is_auto(a.platform):
        gpu_names=detect_gpu_names(a.devices.split(","))
        a.platform=platform_label(gpu_names)
        print(f"[serving] detected platform: {a.platform}",flush=True)
        if "Unknown" in gpu_names:print("[serving] WARNING: GPU name unavailable; specify --platform if known",flush=True)
    a.tp2_device_fallback=device_requested(a)
    a.tp2_spec_device_fallback=device_requested(a,speculative=True)
    if not shutil.which("vllm"):raise RuntimeError("vllm executable not found")
    root=a.out.resolve()
    if root.exists():raise FileExistsError(f"output directory already exists: {root}")
    checkpoint=checkpoint_metadata(a)
    settings=vars(a).copy();settings["out"]=str(root);settings["input_dataset"]=str(a.input_dataset.resolve())
    settings["reuse_stock"]=str(a.reuse_stock.resolve()) if a.reuse_stock else None
    settings["tp2_spec_draft"]=tp2_draft_requested(a)
    common=server_command(a)
    keys=("CUDA_VISIBLE_DEVICES","VLLM_ENABLE_V1_MULTIPROCESSING","VLLM_USE_V2_MODEL_RUNNER",
          "VLLM_USE_FLASHINFER_SAMPLER","USE_LIGHTHEAD","VLLM_PLUGINS",
          "LIGHTHEAD_MAX_M","LIGHTHEAD_PROGRESSIVE_BASE_BITS","LIGHTHEAD_TOP_K",
          "LIGHTHEAD_TOP_P","LIGHTHEAD_TEMPERATURE","LIGHTHEAD_TP2_QUERY_FALLBACK",
          "LIGHTHEAD_EXPERIMENTAL_BF16_STOCK_PRECISION","LIGHTHEAD_EXPERIMENTAL_TP1_RADIX_CUTOFF","LIGHTHEAD_EXPERIMENTAL_TP2_DENSE_TOPK_TRITON","LIGHTHEAD_EXPERIMENTAL_TP2_LATE_INIT","LIGHTHEAD_EXPERIMENTAL_TP2_EXPLICIT_DENSE_LT","LIGHTHEAD_EXPERIMENTAL_MTP_TARGET","LIGHTHEAD_TP2_QUERY_MODE","LIGHTHEAD_SPEC_DRAFT","LIGHTHEAD_TP2_SPEC_DRAFT_MODE","LIGHTHEAD_TP2_SPEC_GLOBAL_CUTOFF","LIGHTHEAD_SPEC_TARGET_SAMPLING","LIGHTHEAD_SPEC_TARGET_TOP_K","LIGHTHEAD_SPEC_TARGET_SHADOW","LIGHTHEAD_TP2_SPEC_TIMING","LIGHTHEAD_TP2_SPEC_FAST","LIGHTHEAD_SPEC_TIMING","LIGHTHEAD_SPEC_TIMING_EVERY","LIGHTHEAD_SPEC_CANDIDATE_OVERLAP","LIGHTHEAD_SPEC_MULTI_DENSE_RESCUE","LIGHTHEAD_SPEC_TILED_SEED","LIGHTHEAD_FUSED_RESTORE","LIGHTHEAD_SPEC_SPARSE_UNION","LIGHTHEAD_TP2_SERVING_PROFILE","LIGHTHEAD_TP2_SERVING_SHADOW","LIGHTHEAD_TP2_SAMPLER_RESCUE","LIGHTHEAD_TP2_DECISION_READBACK","LIGHTHEAD_TP2_TOKEN_REPAIR","LIGHTHEAD_TP2_DEVICE_FALLBACK","LIGHTHEAD_TP2_SPEC_DEVICE_FALLBACK")
    envs={mode:{k:e[k] for k in keys if k in e}
          for mode in MODES for e in [server_env(a,mode)]}
    manifest=dict(complete=False,settings=settings,server_command=common,checkpoint=checkpoint,
                  timed_server_environment=envs,
                  vllm_version=version("vllm"),torch_version=version("torch"),
                  git_revision=capture_command(["git","rev-parse","HEAD"]),
                  gpu_info=capture_command(["nvidia-smi"]),
                  gpu_topology=capture_command(["nvidia-smi","topo","-m"]),
                  dataset_sha256=sha(a.input_dataset),
                  stock_sampler="stock_unverified",timed_witness=False)
    rows=[];shapes=[];spec_evidence=None
    if spec_enabled(a) and a.tp==2:
        print("[serving] TP2 "+spec_method(a).upper()+": stochastic target acceleration, "+(a.tp2_spec_draft_mode+" compact draft" if tp2_draft_requested(a) else "original vLLM draft head")+"; verify replay evidence.",flush=True)
    evidence=dict(sampler="stock_unverified",per_c_witness={},full_vocab_dispatch_confirmed=False,
                  witness_not_in_timed_arms=True)
    stock_cs=list(a.concurrency)
    if a.reuse_stock:
        rows,evidence=reuse_stock(a.reuse_stock,manifest,a)
        reused_cs=sorted({r["c"] for r in rows})
        stock_cs=[c for c in a.concurrency if c not in reused_cs]
        manifest["stock_reused_from"]=str(a.reuse_stock.resolve())
        manifest["stock_reused_concurrency"]=reused_cs
        if not stock_cs and len({sum(r["c"]==c for r in rows) for c in reused_cs})==1:
            manifest["stock_reused_repeats"]=len(rows)//len(a.concurrency)
        print(f"[serving] reusing {len(rows)} Stock measurements from {a.reuse_stock}; remeasure Stock C={stock_cs}",flush=True)
    root.mkdir(parents=True,exist_ok=False)
    write(root/"manifest.json",manifest)
    if a.coverage_audit:
        manifest["diagnostic"]="ordinary_coverage"
        write(root/"manifest.json",manifest)
        folder=root/"lighthead";folder.mkdir()
        print("[serving] untimed natural route coverage; no Stock comparison",flush=True)
        with server(a,"lighthead",folder/"server.log"):
            for repeat in range(1,a.repeats+1):
                for c in a.concurrency:
                    run_client(a,c,folder/f"c{c}_r{repeat}.log")
        log=(folder/"server.log").read_text(errors="replace")
        diag=read(folder/"route_diagnostics.json") if (folder/"route_diagnostics.json").exists() else None
        coverage=route_coverage_report(log,a.tp,False,diag)
        write(root/"route_coverage.json",coverage)
        manifest.update(complete=True,route_coverage=coverage)
        write(root/"manifest.json",manifest)
        print("[serving] route coverage:",json.dumps(coverage),flush=True)
        return root
    if a.tp2_serving_profile or a.tp2_serving_shadow:
        manifest["diagnostic"]="tp2_serving_profile" if a.tp2_serving_profile else "tp2_serving_shadow"
        write(root/"manifest.json",manifest)
        folder=root/"lighthead";folder.mkdir()
        print(f"[serving] untimed {manifest['diagnostic']}; actual dynamic server route; no throughput comparison",flush=True)
        with server(a,"lighthead",folder/"server.log"):
            if getattr(a,"tp2_dense_topk_triton",False) and dense_topk_ranks((folder/"server.log").read_text(errors="replace"))!=set(range(a.tp)):
                raise RuntimeError("Triton dense Top-k qualification not established on all ranks")
            if a.tp2_device_fallback and not device_fallback_evidence((folder/"server.log").read_text(errors="replace"))["ready_shapes"]:
                raise RuntimeError("no common device fallback shape qualified; see lighthead/server.log")
            for repeat in range(1,a.repeats+1):
                for c in a.concurrency:
                    run_client(a,c,folder/f"c{c}_r{repeat}.log")
        log=(folder/"server.log").read_text(errors="replace")
        lines=[line for line in log.splitlines() if "[LightHead] TP2 serving " in line or "TP2 device" in line]
        (root/"profile.log").write_text("\n".join(lines)+("\n" if lines else ""))
        if a.tp2_serving_shadow:
            matches=re.findall(r"TP2 serving shadow checked=(\d+) mismatch=(\d+) ref_rank_bad=(\d+) actual_rank_bad=(\d+)",log)
            keys=("checked_rows","mismatched_rows","reference_rank_disagreements","actual_rank_disagreements")
            outcome={key:max((int(x[i]) for x in matches),default=0) for i,key in enumerate(keys)}
            outcome["passed"]=outcome["checked_rows"]>0 and not any(outcome[k] for k in keys[1:])
            if a.tp2_device_fallback:
                outcome["device_fallback_evidence"]=device_fallback_evidence(log)
                outcome["passed"]=outcome["passed"] and bool(outcome["device_fallback_evidence"]["ready_shapes"]) and outcome["device_fallback_evidence"]["replay"] and outcome["device_fallback_evidence"]["shadow_forced_steps"]>0

            write(root/"shadow_accuracy.json",outcome)
            manifest.update(complete=True,shadow_accuracy=outcome)
            write(root/"manifest.json",manifest)
            print("[serving] shadow audit:",json.dumps(outcome),flush=True)
            if not outcome["passed"]:raise RuntimeError("TP2 serving shadow did not pass; see shadow_accuracy.json")
        else:
            observed=any("TP2 serving timing" in line for line in lines)
            manifest.update(complete=observed,profile_samples_observed=observed)
            write(root/"manifest.json",manifest)
            if not observed:raise RuntimeError("no TP2 serving timing evidence; see lighthead/server.log")
            print("\n".join(lines[-8:]),flush=True)
        return root
    if a.spec_timing and a.tp==1:
        manifest["diagnostic"]="spec_timing"
        write(root/"manifest.json",manifest)
        folder=root/"lighthead";folder.mkdir()
        print("[serving] untimed TP1 paired speculative profiling; no throughput comparison",flush=True)
        with server(a,"lighthead",folder/"server.log"):
            for repeat in range(1,a.repeats+1):
                for c in a.concurrency:
                    run_client(a,c,folder/f"c{c}_r{repeat}.log")
        log=(folder/"server.log").read_text(errors="replace")
        lines=[line for line in log.splitlines() if "[LightHead] spec timing target" in line]
        overlap=[line for line in log.splitlines() if "[LightHead] spec candidate overlap " in line]
        (root/"profile.log").write_text("\n".join(lines+overlap)+("\n" if lines or overlap else ""))
        from .spec_overlap_report import report
        data,md=report(log)
        write(root/"profile.json",data)
        (root/"profile_summary.md").write_text(md)
        print(md,flush=True)
        if a.spec_candidate_overlap:
            write(root/"candidate_overlap.json",data)
            # A missing initial list is not equivalent to zero overlap.
            observed=any(row["stage"]=="initial" and row["groups"]>0 for row in data["overlap"])
            manifest["candidate_overlap_observed"]=observed
        else:observed=True
        if a.spec_seed_quality:
            quality_observed=bool(data.get('seed_quality'))
            manifest['seed_quality_observed']=quality_observed
            observed=observed and quality_observed
        if a.spec_uncertain_candidates:
            uncertain_observed=bool(data.get('uncertain_candidates'))
            manifest['uncertain_candidates_observed']=uncertain_observed
            observed=observed and uncertain_observed
        manifest.update(complete=bool(lines) and observed,profile_samples_observed=bool(lines))
        write(root/"manifest.json",manifest)
        if not lines:raise RuntimeError("no target timing evidence; see lighthead/server.log")
        if not observed:raise RuntimeError("no initial multi-row candidate overlap evidence; see profile_summary.md")
        print("\n".join(lines[-8:]),flush=True)
        return root
    if a.spec_shadow:
        manifest["diagnostic"]="spec_shadow"
        write(root/"manifest.json",manifest)
        folder=root/"lighthead";folder.mkdir()
        print("[serving] untimed speculative same-state audit; no throughput comparison",flush=True)
        with server(a,"lighthead",folder/"server.log"):
            if getattr(a,"tp2_dense_topk_triton",False) and dense_topk_ranks((folder/"server.log").read_text(errors="replace"),spec=True)!=set(range(a.tp)):
                raise RuntimeError("speculative Triton dense Top-k path not established on all ranks")
            for repeat in range(1,a.repeats+1):
                for c in a.concurrency:
                    run_client(a,c,folder/f"c{c}_r{repeat}.log")
        log=(folder/"server.log").read_text(errors="replace")
        events=re.findall(r"speculative target_sampling shadow checked=(\d+) mismatch=(\d+)(?: rows=(\d+))?",log)
        outcome=dict(checked_steps=max((int(x[0]) for x in events),default=0),
                     checked_rows=max((int(x[2] or 0) for x in events),default=0),
                     mismatched_steps=max((int(x[1]) for x in events),default=0),
                     speculative_evidence=speculative_evidence(log,a.tp))
        if a.tp==2:
            for key in ("compact_rows","sampler_rescue_rows","native_packet_rows"):
                counts=re.findall(r"speculative target_sampling shadow checked=[^\n]*? "+key+r"=(\d+)",log)
                outcome[key]=max(map(int,counts),default=0)
        outcome["passed"]=outcome["checked_steps"]>0 and outcome["mismatched_steps"]==0
        if getattr(a,"mtp",False):
            mtp_drafts=re.findall(r"speculative target_sampling shadow checked=[^\n]*? draft_rows=(\d+) draft_steps=(\d+)",log)
            outcome["verified_draft_rows"]=max((int(x[0]) for x in mtp_drafts),default=0)
            outcome["verified_draft_steps"]=max((int(x[1]) for x in mtp_drafts),default=0)
            outcome["passed"]=outcome["passed"] and outcome["speculative_evidence"]["target_replay"] and outcome["verified_draft_steps"]>0
            outcome["draft_scope"]="native_unchanged"
        if a.tp==1 and a.draft_model:
            events=re.findall(r"TP1 speculative draft shadow checked=(\d+) mismatch=(\d+)",log)
            outcome["draft_checked_rows"]=max((int(x[0]) for x in events),default=0)
            outcome["draft_mismatched_steps"]=max((int(x[1]) for x in events),default=0)
            ev=outcome["speculative_evidence"]
            outcome["passed"]=outcome["passed"] and outcome["draft_checked_rows"]>0 and outcome["draft_mismatched_steps"]==0 and ev["draft_replay"] and ev["target_replay"]
        if tp2_draft_requested(a):
            events=re.findall(r"TP2 speculative draft shadow checked=(\d+) mismatch=(\d+) certified_local_rows=(\d+) rank=(\d+) forced_steps=(\d+)",log)
            by_rank={r:[tuple(map(int,x)) for x in events if int(x[3])==r] for r in range(a.tp)}
            outcome["draft_checked_rows"]=min(max((x[0] for x in v),default=0) for v in by_rank.values())
            outcome["draft_mismatched_rows"]=sum(max((x[1] for x in v),default=0) for v in by_rank.values())
            outcome["draft_certified_local_rows"]={str(r):max((x[2] for x in v),default=0) for r,v in by_rank.items()}
            outcome["draft_forced_steps"]=min(max((x[4] for x in v),default=0) for v in by_rank.values())
            ev=outcome["speculative_evidence"]
            outcome["passed"]=outcome["passed"] and outcome["draft_checked_rows"]>0 and outcome["draft_mismatched_rows"]==0 and bool(ev["draft_shapes"]) and ev["draft_replay"]
            outcome["draft_certificate_observed"]=bool(ev.get("draft_certified_replay_shapes")) and any(outcome["draft_certified_local_rows"].values())
        if a.tp2_spec_device_fallback:
            ev=spec_device_evidence(log)
            outcome["spec_device_evidence"]=ev
            outcome["passed"]=outcome["passed"] and bool(ev["ready_shapes"]) and ev["replay"] and ev["shadow_forced_full"]>0 and ev["shadow_forced_packet"]>0
        if a.tp2_spec_device_profile:
            lines=[line for line in log.splitlines() if "TP2 spec paired timing rank=" in line]
            (root/"profile.log").write_text("\n".join(lines)+("\n" if lines else ""))
            outcome["paired_profile_samples_observed"]=bool(lines)
            outcome["passed"]=outcome["passed"] and bool(lines)
            print("\n".join(lines[-12:]),flush=True)
        write(root/"shadow_accuracy.json",outcome)
        manifest.update(complete=True,shadow_accuracy=outcome)
        write(root/"manifest.json",manifest)
        print("[serving] shadow audit:",json.dumps(outcome),flush=True)
        if not outcome["passed"]:raise RuntimeError("speculative same-state shadow did not pass; see shadow_accuracy.json")
        return root
    if rows:csvwrite(root/"speed.csv",rows)
    if not a.reuse_stock and not a.skip_witness:
        proof=root/"witness";proof.mkdir()
        (proof/"phase.txt").write_text("startup")
        v=checkpoint["vocab_size"]
        print(f"[serving] untimed sampler witness, vocabulary={v}",flush=True)
        try:
            with server(a,"stock",proof/"server.log",witness_dir=proof):
                for c in a.concurrency:
                    (proof/"phase.txt").write_text(f"probe_c{c}")
                    run_client(a,c,proof/f"c{c}.log",witness=True)
            evidence=witness_evidence(proof,v,a.concurrency)
        except (OSError,RuntimeError,ValueError) as exc:
            if not a.allow_witness_failure or isinstance(exc,ChatPreflightError):raise
            evidence["witness_error"]=str(exc)
            print(f"[serving] WARNING: witness failed; timing unverified Stock: {exc}",flush=True)
    write(root/"qrita_evidence.json",evidence)
    manifest["stock_sampler"]=evidence["sampler"]
    manifest["full_vocab_dispatch_confirmed"]=evidence["full_vocab_dispatch_confirmed"]
    write(root/"manifest.json",manifest)
    print("[serving] stock sampler:",evidence["sampler"],"per-C witness:",evidence["per_c_witness"],flush=True)
    if not evidence["full_vocab_dispatch_confirmed"]:
        print("[serving] WARNING: no native Triton dispatch evidence; results are unverified Stock, not Qrita.",flush=True)
    modes=("stock",) if a.stock_only else ("lighthead",) if not stock_cs else (tuple(reversed(MODES)) if a.stock_last else MODES)
    for mode in modes:
        folder=root/mode;folder.mkdir()
        print(f"[serving] starting timed {mode}",flush=True)
        with server(a,mode,folder/"server.log"):
            if mode=="lighthead":
                log=(folder/"server.log").read_text(errors="replace")
                if getattr(a,"tp1_radix_cutoff",False) and 'TP1 Triton radix cutoff qualified' not in log:
                    raise RuntimeError("TP1 Triton radix cutoff qualification absent")
                if getattr(a,"tp2_dense_topk_triton",False) and dense_topk_ranks(log,spec=spec_enabled(a))!=set(range(a.tp)):
                    raise RuntimeError("Triton dense Top-k qualification not established on all ranks")
                if getattr(a,"tp2_late_head_init",False) and late_init_ranks(log)!=set(range(a.tp)):
                    raise RuntimeError("late init not established on all ranks; see lighthead/server.log")
                if a.tp2_device_fallback and not device_fallback_evidence(log)["ready_shapes"]:
                    if required_device:raise RuntimeError("no common device fallback shape qualified; see lighthead/server.log")
                    print("[serving] WARNING: auto device fallback not qualified; host route retained",flush=True)
                if a.tp2_spec_device_fallback and not spec_device_evidence(log)["ready_shapes"]:
                    if required_spec_device:raise RuntimeError("no common spec device fallback shape qualified; see lighthead/server.log")
                    print("[serving] WARNING: auto spec device fallback not qualified; host route retained",flush=True)
                if spec_enabled(a):
                    spec_evidence=speculative_evidence(log,a.tp)
                    shapes=spec_evidence["target_shapes"]
                    if a.draft_model and not spec_evidence["draft_shapes"]:
                        print("[serving] WARNING: EAGLE3 draft did not qualify; this run uses Native draft",flush=True)
                else:shapes=ready_shapes(log,a.tp)
                if not shapes and not (spec_evidence and spec_evidence["draft_shapes"]):
                    print("[serving] WARNING: no LightHead ready shapes found; check server.log",flush=True)
            for repeat in range(1,a.repeats+1):
                for c in (stock_cs if mode=="stock" else a.concurrency):
                    r=run_client(a,c,folder/f"c{c}_r{repeat}.log")
                    rows.append(dict(model=a.model,platform=a.platform,tp=a.tp,mode=mode,c=c,repeat=repeat,**r))
                    csvwrite(root/"speed.csv",rows)
                    print(f"[serving] {mode} C={c} repeat={repeat}: {r['output_tok_s']:.2f} tok/s",flush=True)
        if mode=="lighthead" and spec_enabled(a):
            spec_evidence=speculative_evidence((folder/"server.log").read_text(errors="replace"),a.tp)
            shapes=spec_evidence["target_shapes"]
            print("[serving] speculative LightHead:",spec_evidence,flush=True)
        if mode=="lighthead":
            coverage=route_coverage_report((folder/"server.log").read_text(errors="replace"),a.tp,spec_enabled(a))
            write(root/"route_coverage.json",coverage)
            manifest["route_coverage"]=coverage
            route_warnings=warnings_for_run(coverage,spec_evidence,draft_requested=bool(a.draft_model),
                device_requested=bool(a.tp2_device_fallback or a.tp2_spec_device_fallback))
            manifest["route_warnings"]=route_warnings
            for warning in route_warnings:print("[serving] WARNING: "+warning,flush=True)
        if mode=="lighthead" and a.tp2_device_fallback:
            device_evidence=device_fallback_evidence((folder/"server.log").read_text(errors="replace"))
            manifest["device_fallback_evidence"]=device_evidence
            write(root/"manifest.json",manifest)
            print("[serving] TP2 device fallback:",device_evidence,flush=True)
            if not device_evidence["ready_shapes"] or not device_evidence["replay"]:
                if required_device:raise RuntimeError("device fallback not observed; see server.log (timed numbers are not device-only)")
                print("[serving] WARNING: auto device replay not observed; timed numbers are not device-only",flush=True)
        if mode=="lighthead" and a.tp2_spec_device_fallback:
            spec_device=spec_device_evidence((folder/"server.log").read_text(errors="replace"))
            manifest["spec_device_evidence"]=spec_device
            write(root/"manifest.json",manifest)
            print("[serving] TP2 spec device fallback:",spec_device,flush=True)
            if not spec_device["ready_shapes"] or not spec_device["replay"]:
                if required_spec_device:raise RuntimeError("spec device fallback not observed; see server.log")
                print("[serving] WARNING: auto spec device replay not observed; timed numbers are not device-only",flush=True)
        csvwrite(root/"summary.csv",summary(rows,a,evidence,shapes,spec_evidence))
    result=summary(rows,a,evidence,shapes,spec_evidence)
    manifest.update(complete=True,lighthead_qualified_shapes=shapes,speculative_evidence=spec_evidence,
                    stock_repeats_by_c={str(c):sum(r["mode"]=="stock" and r["c"]==c for r in rows) for c in a.concurrency})
    write(root/"manifest.json",manifest)
    print(f"Timed requests by C: { {c:prompt_count(a,c) for c in a.concurrency} }")
    print(f"Stock sampler: {evidence['sampler']} (per-C evidence in summary.csv)")
    print(f"{'C':>4} {'Stock tok/s':>14} {'LightHead tok/s':>17} {'Gain':>10}",flush=True)
    for r in result:
        if a.stock_only:print(f"{r['c']:4d} {r['stock_tok_s']:14.2f} {'—':>17} {'—':>10}")
        else:print(f"{r['c']:4d} {r['stock_tok_s']:14.2f} {r['lighthead_tok_s']:17.2f} {r['gain_pct']:+9.2f}%")
    return root


def main(argv=None):
    a=parser().parse_args(argv)
    try:run(a)
    except (OSError,RuntimeError,ValueError) as exc:
        print(f"[serving] {exc}",flush=True)
        return 1
    return 0
