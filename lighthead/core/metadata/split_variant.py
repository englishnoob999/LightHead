"""Names shared by serving, benchmarking and NativeRescoreHead."""
import re

MODES=('split','fused','persistent')
TILES=(16,32,64,128)

def variant_name(high_bits, mode='split', tile=32):
    if high_bits==8:
        if mode!='split' or tile!=32:raise ValueError('direct INT8 has no low-bit refinement or tile option')
        return 'int8_direct'
    if high_bits not in range(3,8) or mode not in MODES or tile not in TILES:
        raise ValueError('split INT8 requires high bits 3..7 (8 = direct only), split/fused/persistent, tile 16/32/64/128')
    return f'split_int8_high{high_bits}' + (f'_{mode}{tile}' if mode!='split' else '')

def parse_split_variant(name):
    if name=='int8_direct':return 8,'split',32
    match=re.fullmatch(r'split_int8_high([3-7])(?:_(fused|persistent)(16|32|64|128))?',name)
    if match is None:
        if name.startswith('split_int8_'):
            raise ValueError('invalid split INT8 variant')
        return None
    return int(match[1]),match[2] or 'split',int(match[3] or 32)


def head_variant(tp,progressive_bits=5,split_bits=None,mode='split',tile=32,*,speculative=False):
    """Validate the opt-in coarse-width ablations without changing defaults."""
    if progressive_bits not in (5,6,7):
        raise ValueError('progressive base bits must be 5, 6 or 7')
    if progressive_bits!=5 and (tp!=1 or speculative or split_bits is not None):
        raise ValueError('progressive INT6/7 requires ordinary TP1 and no split INT8')
    if split_bits is None:
        if mode!='split' or tile!=32:raise ValueError('split mode/tile requires split INT8 high bits')
        return f'progressive_int{progressive_bits}'
    if tp not in (1,2):raise ValueError('split/direct INT8 requires TP1/TP2')
    return variant_name(split_bits,mode,tile)


def validate_variant_dtype(tp,dtype,split_bits=None,*,speculative=False):
    if split_bits is not None and dtype!='half':
        if dtype!='bfloat16' or tp!=1 or split_bits!=8 or speculative:
            raise ValueError('BF16 supports ordinary TP1 direct INT8 only (high bits=8)')
