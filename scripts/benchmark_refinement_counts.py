#!/usr/bin/env python3
"""Untimed refinement-stage comparison with per-row candidate CSV."""
import sys
from benchmark_refinement_head import main

if __name__=='__main__':
    if '--counts-only' not in sys.argv:sys.argv.append('--counts-only')
    raise SystemExit(main())
