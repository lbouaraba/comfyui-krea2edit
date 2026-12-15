"""ref_boost must not allocate a full (L, L) attention bias.

The boost is an additive log(b) on [target rows x reference columns]. All target rows
share the same values, so one row is enough. These tests pin that the split attention
(text/ref rows unbiased, target rows with the one-row bias) equals attention with the
full matrix, and that the bias stays one row.

Run standalone:  python tests/test_ref_boost_bias.py
Or via pytest:   pytest tests/test_ref_boost_bias.py
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_pre_encode import _load_pack  # noqa: E402  (reuses the ComfyUI stub)

PACK = _load_pack()
TXT, TGT, HEADS, DIM = 7, 12, 3, 16


def _attention(q, k, v, heads, mask=None, skip_output_reshape=False, **_):
    """Exact attention with the comfy calling convention (q/k/v already (B, H, L, D))."""
    s = (q @ k.transpose(-1, -2)) / q.shape[-1] ** 0.5
    if mask is not None:
        s = s + mask
    out = s.softmax(-1) @ v
    return out if skip_output_reshape else out.transpose(1, 2).flatten(2)


def _case(boosts, slens, cols=None, boost_mask=None, grids=None, batch=1):
    """-> (q, k, v, full (L, L) bias, one-row bias, first target row)"""
    g = torch.Generator().manual_seed(0)
    rows0 = TXT + sum(slens)
    L = rows0 + TGT
    q, k, v = (torch.randn(batch, HEADS, L, DIM, generator=g, dtype=torch.float64) for _ in range(3))
    grids = grids or [(n, 1) for n in slens]
    row = PACK._ref_attn_bias(boosts, boost_mask, TXT, slens, TGT, grids, "cpu", torch.float64)
    full = torch.zeros(1, 1, L, L, dtype=torch.float64)
    off = TXT
    for i, (b, n) in enumerate(zip(boosts, slens)):
        c = off + (cols if cols is not None and i == len(slens) - 1 else torch.arange(n))
        full[:, :, rows0:, c] = math.log(b)
        off += n
    assert row.shape == (1, 1, 1, L)
    return q, k, v, full, row, rows0


def _check(*args, **kwargs):
    q, k, v, full, row, rows0 = _case(*args, **kwargs)
    expected = _attention(q, k, v, HEADS, mask=full)
    got = PACK._boost_attention_override(row, rows0)(_attention, q, k, v, HEADS)
    assert torch.allclose(got, expected, atol=1e-10)
    assert not torch.allclose(got, _attention(q, k, v, HEADS), atol=1e-4)   # the boost does something


def test_one_reference():
    _check([4.0], [10])
    _check([0.5], [10])
    _check([4.0], [10], batch=2)


def test_two_references():
    _check([2.0, 3.0], [9, 11])
    _check([1.0, 2.0], [9, 11])


def test_boost_mask():
    mask = torch.zeros(1, 4, 5)
    mask[:, 1:3, 1:4] = 1
    _check([4.0], [20], cols=torch.nonzero(mask.reshape(-1))[:, 0], boost_mask=mask, grids=[(4, 5)])


def test_output_layout():
    q, k, v, full, row, rows0 = _case([4.0], [10])
    got = PACK._boost_attention_override(row, rows0)(_attention, q, k, v, HEADS, skip_output_reshape=True)
    assert torch.allclose(got, _attention(q, k, v, HEADS, mask=full, skip_output_reshape=True), atol=1e-10)


def test_existing_mask_is_kept():
    q, k, v, full, row, rows0 = _case([4.0], [10])
    L = q.shape[2]
    keep = torch.ones(L, L, dtype=torch.bool)
    keep[:, 2:4] = False
    keep[:5, 8] = False
    other = torch.zeros(L, L, dtype=torch.float64).masked_fill(~keep, float("-inf"))
    expected = _attention(q, k, v, HEADS, mask=full + other)
    for mask in (keep, other, other[None], other[None, None]):
        got = PACK._boost_attention_override(row, rows0)(_attention, q, k, v, HEADS, mask=mask)
        assert torch.allclose(got, expected, atol=1e-10)


def test_selected_backend_and_previous_override_are_used():
    q, k, v, _full, row, rows0 = _case([4.0], [10])
    used = []

    def backend(*a, **kw):
        used.append("backend")
        return _attention(*a, **kw)

    def previous(func, *a, **kw):
        used.append("previous")
        return func(*a, **kw)

    PACK._boost_attention_override(row, rows0, backend=backend)(_attention, q, k, v, HEADS)
    PACK._boost_attention_override(row, rows0, previous=previous)(_attention, q, k, v, HEADS)
    assert used == ["backend"] * 2 + ["previous"] * 2


if __name__ == "__main__":
    failures = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:                               # noqa: BLE001
                failures += 1
                print(f"FAIL {name}: {e!r}")
    sys.exit(1 if failures else 0)
