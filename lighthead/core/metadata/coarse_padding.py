"""Physical Humming K alignment, separate from native/certificate geometry.

Only the packed coarse weight and its activation operand are zero extended.
The original head, permutation, residual planes, and native GEMM retain D.
"""
def padded_hidden_size(d):
    if d < 128 or d % 128:
        raise ValueError('coarse hidden size must be positive and aligned to 128')
    return ((d + 255) // 256) * 256


def pad_coarse_input(x, k):
    if x.shape[-1] == k:
        return x
    if x.shape[-1] > k:
        raise ValueError('coarse input exceeds physical K')
    import torch.nn.functional as F
    return F.pad(x, (0, k - x.shape[-1]))


def pad_coarse_payload(codes, scales, k, group):
    """Extend signed codes by zero and scales by one, one whole group at a time.

    In the Humming unsigned-on-disk representation the zero code becomes
    2**(bits-1); padding packed bytes with literal zero would be incorrect.
    A positive unit scale avoids degenerate scale metadata.
    """
    d = codes.shape[-1]
    if codes.ndim != 2 or group <= 0 or k < d or d % group or k % group or scales.shape != (len(codes), d // group):
        raise ValueError('invalid coarse payload geometry')
    if k == d:
        return codes, scales
    import torch.nn.functional as F
    return F.pad(codes, (0, k-d)), F.pad(scales, (0, (k-d)//group), value=1.)
