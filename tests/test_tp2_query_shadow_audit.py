"""Synthetic same-state packet audit regressions (CPU torch is sufficient)."""
import pytest

torch=pytest.importorskip('torch')
from lighthead.integration.tensor_parallel.query_shadow_audit import FIELDS,audit_rows,merge_stats


def setup(keys0,keys1,*,override=None,mask_missing=None,cut=7.):
    # Global top-3: 9, 8, and any logit 7 (multiple cutoff ties).
    ref=torch.tensor([[9.,8.,7.,7.,4.,3.,2.,1.,7.,7.,6.,5.,4.,3.,2.,1.]],dtype=torch.float16)
    keys=torch.tensor([keys0+keys1],dtype=torch.int64)
    vals=ref.gather(1,keys)
    if override:
        for slot,value in override.items():vals[0,slot]=value
    words=(keys<<16)|(vals.contiguous().view(torch.int16).long()&65535)
    packet=torch.cat((torch.tensor([[2]]),words[:,:4],torch.tensor([[2]]),words[:,4:]),dim=1)
    state=dict(mask=torch.ones((1,8),dtype=torch.bool),bad=torch.zeros(1,dtype=torch.int32),
               threshold=torch.tensor([cut],dtype=torch.float32))
    if mask_missing is not None:state['mask'][0,mask_missing]=False
    row=audit_rows(ref,packet,keys,3,4,0,state)
    return dict(zip(FIELDS,row[0].tolist()))


def test_cutoff_tie_different_native_id_is_not_value_failure():
    ref=torch.tensor([[9.,8.,7.,7.,4.,3.,2.,1.,7.,7.,6.,5.,4.,3.,2.,1.]],dtype=torch.float16)
    native_tie=int(ref.topk(3,dim=1).indices[0,-1])
    ids=[[i for i in pool if i!=native_tie][:4] for pool in (range(8),range(8,16))]
    z=setup(*ids)
    assert z['shadow_topk_id_missing']==1
    assert z['shadow_topk_cutoff_ties_missing']>=1
    assert z['shadow_topk_strict_missing']==0
    assert z['shadow_topk_tie_shortfall']==0
    assert z['shadow_packet_topk_wrong_rows']==0
    assert z['shadow_packet_invalid_rows']==0


def test_strict_missing_mask_and_bad_threshold():
    z=setup([1,2,3,4],[8,9,10,11],mask_missing=0,cut=8.)
    assert z['shadow_topk_strict_missing']==1
    assert z['shadow_mask_missing']==1
    assert z['shadow_threshold_violation_rows']==1
    assert z['shadow_packet_topk_wrong_rows']==1


def test_tie_shortfall_when_all_cutoff_ties_absent():
    z=setup([0,1,4,5],[10,11,12,13])
    assert z['shadow_topk_strict_missing']==0
    assert z['shadow_topk_tie_shortfall']==1
    assert z['shadow_packet_topk_wrong_rows']==1


def test_raw_rescore_error_with_complete_packet():
    z=setup([0,1,2,3],[8,9,10,11],override={0:1.})
    assert z['shadow_topk_strict_missing']==0
    assert z['shadow_topk_tie_shortfall']==0
    assert z['shadow_packet_topk_wrong_rows']==1
    assert z['shadow_retained_logit_bit_mismatch']==1
    assert z['shadow_retained_logit_value_mismatch']==1
    assert z['shadow_logit_max_abs_error']==8.


def test_duplicate_packet():
    z=setup([0,0,2,3],[8,9,10,11])
    assert z['shadow_packet_invalid_rows']==1


def test_max_error_not_summed():
    stats={}
    merge_stats(stats,{'shadow_logit_max_abs_error':.125,'shadow_topk_checked_rows':3})
    merge_stats(stats,{'shadow_logit_max_abs_error':.25,'shadow_topk_checked_rows':5})
    assert stats=={'shadow_logit_max_abs_error':.25,'shadow_topk_checked_rows':8}
