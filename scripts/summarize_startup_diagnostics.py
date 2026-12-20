#!/usr/bin/env python3
"""Summarize startup diagnostics from one or more benchmark runs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lighthead.research.startup_diagnostics import main

if __name__ == "__main__":
    main()
