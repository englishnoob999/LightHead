"""Bound the peak of Humming's conversion by splitting the vocabulary axis.
Only used by callers explicitly setting transform_rows. No Humming monkeypatch.
The quantized rows, scales, order, and residual data remain unchanged.
"""
import torch

class ChunkedLayer:
    def __init__(self, parts, sizes):
        self.parts = tuple(parts)
        self.sizes = tuple(sizes)
    def __call__(self, x):
        outputs = []
        for layer, n in zip(self.parts, self.sizes):
            y = layer(x)
            if y.ndim != 2 or y.shape[0] != x.shape[0] or y.shape[1] < n:
                raise RuntimeError(f'unexpected chunk output shape {tuple(y.shape)} for {n} rows')
            outputs.append(y[:, :n])
        return torch.cat(outputs, dim=1)


def transform_layer(layer, n, rows, factory, *, align=128, progress=None):
    """factory(size) returns an untransformed layer with the same schema/K.
    Preserve original packed tensors verbatim; each chunk owns its storage.
    No padding of vocabulary rows is introduced by this helper.
    """
    if rows < 0 or (rows and rows % align):
        raise ValueError(f'transform_rows must be zero or a multiple of {align}')
    if rows == 0 or n <= rows:
        layer.transform()
        return layer
    if n % align:
        raise ValueError(f'chunked transform requires vocabulary aligned to {align}')
    parts, sizes = [], []
    for start in range(0, n, rows):
        end = min(start + rows, n)
        count = end - start
        part = factory(count)
        for key in ('weight', 'weight_scale'):
            src = getattr(layer, key)[start:end]
            dst = getattr(part, key)
            if src.shape != dst.shape or src.dtype != dst.dtype or src.device != dst.device:
                raise RuntimeError(f'incompatible chunk {key}: {src.shape}/{src.dtype} != {dst.shape}/{dst.dtype}')
            dst.copy_(src)
            # Do not keep aliases to the original packed weight across transform.
            del src, dst
        part.transform()
        parts.append(part)
        sizes.append(count)
        if progress is not None:
            progress(end, n)
    return ChunkedLayer(parts, sizes)
