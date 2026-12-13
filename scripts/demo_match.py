#!/usr/bin/env python3
"""Console demo of independent vLLM E2E text/token equality (reference-only generation timing)."""
import sys
from pathlib import Path
from lighthead.research.e2e_accuracy import main


def demo(argv):
    if any(x=='--from-run' or x.startswith('--from-run=') for x in argv):
        return main(['--stock-repeats','1','--speed-repeats','1','--show-text','--stream',*argv],demo=True)
    defaults=['--batch-sizes','1','--max-m','1','--waves','1',
              '--input-len','256','--output-len','512','--warmup-output-len','16','--max-model-len','1024',
              '--seed','42','--stock-repeats','1','--speed-repeats','1',
              '--prompts',str(Path(__file__).resolve().with_name('demo_prompts.json'))]
    return main([*defaults,'--show-text','--stream',*argv],demo=True)


if __name__=='__main__':
    raise SystemExit(demo(sys.argv[1:]))
