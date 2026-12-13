"""Fixed-shape one-collective wire: status, K pairs, active M, seed, position.

All ranks use the same max-M and K, even on an ineligible step. A zero active
M advertises bypass without entering a different collective. Signed int64
seed/position are transported losslessly, not packed into FP16 payloads.
"""

def reference_attach(packet, seeds, positions, rows):
    import torch
    m,w=packet.shape
    if not 1<=m<=rows or seeds.shape!=(m,) or positions.shape!=(m,):
        raise ValueError('sync metadata geometry')
    out=torch.zeros((rows,w+3),device=packet.device,dtype=torch.int64)
    out[:m,:w]=packet
    out[:m,w]=m
    out[:m,w+1]=seeds
    out[:m,w+2]=positions
    return out


def reference_ready(gathered,m,k):
    """Identical predicate on both ranks, independent of local eligibility."""
    w=k+4
    if gathered.ndim!=2 or gathered.shape[1]!=2*w or not 1<=m<=gathered.shape[0]:
        raise ValueError('sync packet geometry')
    a,b=gathered[:m].reshape(m,2,w).unbind(1)
    return ((a[:,k+1]==m)&(b[:,k+1]==m)&(a[:,k+2:]==b[:,k+2:]).all(1)).all()


def payload(gathered,m,k):
    """Original wire view for detailed validation (not used by speed path)."""
    return gathered[:m].reshape(m,2,k+4)[:,:,:k+1].contiguous().reshape(m,2*(k+1))


def rank_major_to_rows(gathered,m,width):
    """NCCL concatenates rank blocks; audit expects per-row rank pairs."""
    import torch
    if tuple(gathered.shape)!=(2*m,width) or gathered.dtype!=torch.int64:
        raise ValueError('graph gather tensor geometry')
    return gathered.view(2,m,width).transpose(0,1).contiguous().view(m,2*width)
