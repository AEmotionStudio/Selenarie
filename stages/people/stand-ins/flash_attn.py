"""Stands in for flash_attn, which has to be compiled: the one function LHM++ calls, with PyTorch's own flash attention.

Without it LHM++ falls back to writing out the whole attention table, which did not fit on a 12 GB card.
"""

import torch
from torch.nn.functional import scaled_dot_product_attention


def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen=None, dropout_p=0.0, softmax_scale=None, **_):
    """``qkv`` is (points, 3, heads, width); points only see those of their own stretch between two ``cu_seqlens``."""
    cuts = cu_seqlens.tolist()
    out = torch.empty_like(qkv[:, 0])
    start = 0
    while start < len(cuts) - 1:
        # Stretches of one length go together.
        length, end = cuts[start + 1] - cuts[start], start + 1
        while end < len(cuts) - 1 and cuts[end + 1] - cuts[end] == length:
            end += 1
        if length:
            q, k, v = qkv[cuts[start]:cuts[end]].reshape(end - start, length, *qkv.shape[1:]).permute(2, 0, 3, 1, 4).unbind(0)
            made = scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, scale=softmax_scale)
            out[cuts[start]:cuts[end]] = made.transpose(1, 2).flatten(0, 1)
        start = end
    return out
