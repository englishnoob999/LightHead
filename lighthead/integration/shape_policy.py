"""Qualified startup shapes and bounded candidate geometry; no GPU dependency."""
import re
MAX_M=64
MAX_SEED_UNION=2048
MAX_SPEC_M=128
MAX_TP_SPEC_M=512
MAX_SPEC_SEED_UNION=4096

def execution_mode(value=None):
    mode='performance' if value is None else value
    if mode not in ('performance','strict'):
        raise ValueError('LIGHTHEAD_MODE must be performance or strict')
    return mode


def padding_enabled(mode,tp,*,speculative=False,audit=False):
    return execution_mode(mode)=='performance' and tp in (1,2) and not speculative and not audit


def shapes(max_m, explicit=None, *, decode_widths=None, split_seeds=False, padding=False):
    # Padding changes dispatch only, not the default capture plan. Keep the
    # padding keyword for callers; extra captures must be explicitly requested.
    limit=MAX_M if decode_widths is None else MAX_TP_SPEC_M if split_seeds else MAX_SPEC_M
    if not 1<=max_m<=limit: raise ValueError(f'max M must be 1..{limit}')
    if explicit is None:
        selected=set(range(1,min(max_m,16)+1))
        if decode_widths is None:
            # Each CUDA Graph owns large shape-dependent buffers, even with
            # shared scratch. Reuse the previous memory footprint by default.
            selected.update(m for m in (32,64,max_m) if m<=max_m)
        else:
            # Keep all small shapes and a bounded number of exact shapes for
            # each decode width vLLM can schedule. Include the largest that fits.
            for width,max_requests in decode_widths.items():
                requests=min(max_requests,max_m//width)
                if requests:
                    selected.add(requests*width)
                    selected.update((1<<i)*width for i in range(requests.bit_length()))
        return sorted(selected)
    if not explicit or any(type(m) is not int or not 1<=m<=limit for m in explicit):
        raise ValueError(f'head shapes must be integers in 1..{limit}')
    selected=sorted(set(m for m in explicit if m<=max_m))
    if not selected: raise ValueError('no configured Head shape within engine maximum')
    return selected

def dispatch_shapes(qualified, *, padding=False):
    """Map real M to the smallest independently qualified capture >= M."""
    selected=sorted(set(qualified))
    if not padding:return {m:m for m in selected}
    result={};previous=0
    for m in selected:
        for real in range(previous+1,m+1):result[real]=m
        previous=m
    return result


def attempted_shapes(counts,qualified=()):
    """Actual rows, including intermediate M dispatched to a larger capture."""
    return sorted(set(qualified)|{int(match[1]) for key in counts
        if (match:=re.fullmatch(r'lighthead_runtime_m(\d+)_attempted',key))})


def geometry_ok(max_m, seed_count, *, speculative=False, split_seeds=False):
    if speculative and split_seeds:
        return 1<=max_m<=MAX_TP_SPEC_M and 1<=seed_count<=256
    max_rows,max_union=(MAX_SPEC_M,MAX_SPEC_SEED_UNION) if speculative else (MAX_M,MAX_SEED_UNION)
    return 1<=max_m<=max_rows and 1<=seed_count<=256 and max_m*seed_count<=max_union
