"""Public commands; legacy schema keys stay internal for reproducibility."""
import argparse
import os
import runpy
import sys
from pathlib import Path

COMMANDS = {
    "evaluate": ("lighthead.evaluate", "Run independent development evaluations by target, method and metric."),
    "results": ("lighthead.benchmarks.results", "Report independent evaluation results."),
    "gpu-info": ("lighthead.hardware", "Detect visible GPU and architecture-specific defaults."),
    "evaluate-head": ("lighthead.benchmarks.head_eval", "One head benchmark task/method/shape."),
    "tp2-smoke": ("lighthead.integration.tensor_parallel.gpu_smoke", "Test compact packets and deferred sampling on one GPU."),
    "prepare": ("lighthead.data.channel_layout.prepare", "Build model-specific channel statistics (no calibration)."),
    "capture": ("lighthead.integration.vllm.capture", "Capture stock FP16-head decode hidden states."),
    "tune": ("lighthead.tuning.run", "Tune Humming Native kernels and audit the bounds."),
    "dispatch": ("lighthead.dispatch.run", "Tune candidate capacities and conditional graphs."),
    "benchmark": ("lighthead.integration.vllm.e2e", "Run paired vLLM stock/audit/speed benchmark."),
    "trace": ("lighthead.integration.vllm.trace_run", "Same-input token/FP16 audit and stock repeat diagnostics."),
    "report": ("lighthead.integration.vllm.report", "Summarize live model benchmark outputs."),
    "compare-qrita": ("lighthead.benchmarks.qrita.run", "Compare with stock vLLM Qrita sampler."),
    "compare-head": ("lighthead.benchmarks.head_compare.run", "Head/greedy/filtered/categorical capture benchmarks."),
    "report-head": ("lighthead.benchmarks.head_compare.report", "Summarize capture benchmark outputs."),
    "configure": ("lighthead.integration.configure", "Legacy research: benchmark and export an audit-qualified profile."),
    "export-plugin": ("lighthead.integration.export_plugin", "Legacy research: export a completed dynamic benchmark profile."),
    "serve": ("lighthead.integration.plugin_serve", "Legacy research: launch an audit-qualified profile."),
    "ablation": ("lighthead.research.cli", "Run optional research experiments."),
}

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print("LightHead\nServing: enable the plugin in ordinary vllm serve (see docs/PLUGIN.md).\nUsage: lighthead COMMAND [OPTIONS]\n\nDevelopment and research commands (not required for serving):")
        for name, (_, desc) in COMMANDS.items():
            print(f"  {name:16s} {desc}")
        print("\nUse lighthead COMMAND --help for command options.")
        return
    if argv[0] == "--version":
        from . import __version__
        print(__version__)
        return
    if argv[0] not in COMMANDS:
        raise SystemExit(f"unknown command: {argv[0]} (see lighthead --help)")
    name, *args = argv
    sys.argv = ["lighthead " + name, *args]
    runpy.run_module(COMMANDS[name][0], run_name="__main__", alter_sys=True)
