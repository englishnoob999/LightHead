"""Host-only geometry for qualified TP1 dense rescue buckets."""


def rescue_buckets(legacy, extra, m):
    legacy=int(legacy)
    extra=tuple(extra)
    if not 0<=legacy<=m//2:
        raise ValueError('invalid legacy dense rescue shape')
    if extra:
        if (not legacy or extra!=tuple(sorted(set(extra))) or extra[0]!=legacy
                or extra[-1]>m//2):
            raise ValueError('dense rescue buckets must start at legacy and be sorted, qualified, and bounded')
        return extra
    return (legacy,) if legacy else ()


def qualification_buckets(legacy, qualified, m):
    """Keep legacy fast shape; only add independently qualified larger shapes."""
    if not legacy:return ()
    return rescue_buckets(legacy,tuple(sorted({legacy,*(q for q in qualified if legacy<q<=m//2)})),m)


def selected_bucket(count, force, m, qs):
    """CPU reference/diagnostic, not a runtime planner."""
    if not 0<=count<=m:raise ValueError('invalid rescue count')
    if not count:return 0
    if not force:
        for q in qs:
            if count<=q:return q
    return m


def forced_probe_counts(qs):
    """Exercise mixed rescue at each bucket's lower boundary."""
    return (1,)+tuple(q+1 for q in qs[:-1])
