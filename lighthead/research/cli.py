"""Historical ablation entry points; not needed for LightHead inference."""
import runpy
import sys

EXPERIMENTS = {
    'segments': ('lighthead.research.segmented.run', 'Residual plane count and segmentation policies.'),
    'scale': ('lighthead.research.objectives.run', 'Quantization objectives, signed range, Hölder diagnostics.'),
    'joint': ('lighthead.research.joint.run', 'Joint fitting, norm exponent and channel-order sweep.'),
    'bounds': ('lighthead.research.metadata.run', 'Directed interval, capacity, Head and sampler audit.'),
    'sensitivity': ('lighthead.integration.vllm.sensitivity', 'Unrefined INT5 accuracy sensitivity.'),
}

def main():
    args=sys.argv[1:]
    if not args or args[0] in ('-h','--help'):
        print('Usage: lighthead ablation EXPERIMENT [OPTIONS]')
        for k,(_,s) in EXPERIMENTS.items():print(f'  {k:14s} {s}')
        return
    kind,*tail=args
    if kind not in EXPERIMENTS:raise SystemExit('unknown ablation experiment: '+kind)
    sys.argv=['lighthead ablation '+kind,*tail]
    runpy.run_module(EXPERIMENTS[kind][0],run_name='__main__',alter_sys=True)
if __name__=='__main__':main()
