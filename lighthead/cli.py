"""LightHead command-line utilities."""
import runpy
import sys

COMMANDS = {
    "gpu-info": ("lighthead.hardware", "Detect visible GPUs and conditional CUDA graph support."),
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print("LightHead\nServing: enable the plugin in ordinary vllm serve (see docs/PLUGIN.md).\nUsage: lighthead COMMAND [OPTIONS]\n\nUtilities:")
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
