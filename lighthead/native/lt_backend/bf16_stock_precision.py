"""Opt-in qualification with PyTorch's BF16 reduction permission unchanged.

The permission is not evidence of the selected arithmetic. Only accept a
strictly matched FP32-reduction descriptor and an observed unchanged stock
projection when permission is toggled in the isolated startup process.
This is conditional RN + empirical Native qualification, not a proof of
arbitrary BF16 reductions or all-input identity of opaque GPU kernels.
"""
from contextlib import contextmanager


def reduction_allowed(torch):
    value=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    return bool(value[0] if isinstance(value,tuple) else value)


def requested(torch,dtype):
    from lighthead.integration.runtime_compat import bf16_stock_precision_enabled
    return (dtype==torch.bfloat16 and bf16_stock_precision_enabled()
            and reduction_allowed(torch))


def fp32_reduction_descriptor(attrs):
    # cuBLASLt: NONE=0, INPLACE=1, COMPUTE_TYPE=2, OUTPUT_TYPE=4.
    # Missing attributes, bit masks and output-type/in-place reductions
    # must not be interpreted as FP32 accumulation.
    split=attrs.get('split_k')
    reduction=attrs.get('reduction')
    return (type(split) is int and 0<=split
            and type(reduction) is int
            and (split<=1 and reduction==0 or split>=2 and reduction==2))


@contextmanager
def strict_flag(torch):
    mm=torch.backends.cuda.matmul
    before=mm.allow_bf16_reduced_precision_reduction
    # Preserve split-K permission. A tuple-valued getter is supported by
    # recent PyTorch versions; legacy getters are bool.
    mm.allow_bf16_reduced_precision_reduction=(False,before[1]) if isinstance(before,tuple) else False
    try:yield
    finally:mm.allow_bf16_reduced_precision_reduction=before


def validate(q):
    if (q.get('signature_policy','strict')!='strict'
            or not fp32_reduction_descriptor(q['full_algo'].get('attrs',{}))):
        raise RuntimeError('BF16 stock precision: descriptor is not qualified FP32 reduction')
    r=q.get('bf16_stock_precision')
    if (not isinstance(r,dict) or r.get('signature_equal') is not True
            or r.get('strict_bits_bad')!=0 or not isinstance(r.get('tested_values'),int)
            or r['tested_values']<=0):
        raise RuntimeError('BF16 stock precision: missing stock precision invariance evidence')


def probe(torch,stock_fn,xs,refs,*,sig=None):
    from lighthead.native.qualification_tools.dispatch import bits_bad,signature
    with strict_flag(torch):
        bad=sum(bits_bad(stock_fn(x),ref) for x,ref in zip(xs,refs))
        equal=signature(lambda:stock_fn(xs[0]),xs[0].device)==sig if sig is not None else None
    return dict(strict_bits_bad=bad,signature_equal=equal,tested_values=sum(r.numel() for r in refs))
