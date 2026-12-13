"""Run existing CPU tests without CUDA/vLLM/Humming installed."""
import subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
mods=['.'.join(p.relative_to(root).with_suffix('').parts) for p in sorted((root/'lighthead').rglob('test_cpu*.py'))]
for m in mods:
    print('===',m,flush=True)
    subprocess.run([sys.executable,'-m',m],cwd=root,check=True)
print('All',len(mods),'CPU test modules passed.')
