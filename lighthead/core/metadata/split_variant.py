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
