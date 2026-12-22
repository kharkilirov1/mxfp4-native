"""Bit-parity with the PyTorch reference (skipped when torch is not installed).

Integer/bit planes must match exactly; float reductions may differ by <= 1 ulp
(summation order differs between frameworks).
"""
from __future__ import annotations

import numpy as np
import pytest
import mlx.core as mx

torch = pytest.importorskip("torch")

from mx6 import pack as tpack, update as tupdate
from mx6_mlx import pack as mpack, update as mupdate


def assert_same(got, want, name):
    got, want = np.asarray(got), np.asarray(want)
    assert got.shape == want.shape, name
    if want.dtype.kind in "iu":
        assert np.array_equal(got, want), name
    else:
        assert np.allclose(got, want, rtol=2e-7, atol=0), name


def test_quantize_and_pack_parity():
    torch.manual_seed(42)
    w = torch.randn(16, 96) * 0.05
    wm = mx.array(w.numpy())
    for mode in ("headroom", "mse", "auto"):
        tc, ts = tpack.quantize(w, mode=mode)
        mc, ms = mpack.quantize(wm, mode=mode)
        assert_same(mc, tc.numpy(), f"codes {mode}")
        assert_same(ms, ts.numpy(), f"scale {mode}")
        assert_same(mpack.dequantize(mc, ms), tpack.dequantize(tc, ts).numpy(), f"deq {mode}")

    residual = torch.randint(0, 4, (16, 96), dtype=torch.uint8)
    tc, ts = tpack.quantize(w)
    blob = tpack.pack(tc, residual, ts)
    mblob = mpack.pack(mx.array(tc.numpy()), mx.array(residual.numpy()), mx.array(ts.numpy()))
    assert_same(mblob, blob.numpy(), "blob")
    c2, r2, s2 = mpack.unpack(mblob, 16, 96)
    assert_same(c2, tc.numpy(), "unpack codes")
    assert_same(r2, residual.numpy(), "unpack residual")
    assert_same(s2, ts.numpy(), "unpack scale")

    w2 = w * 1.7
    assert_same(mpack.scale_bytes(mx.array(w2.numpy()), reference=mx.array(ts.numpy())),
                tpack.scale_bytes(w2, reference=ts).numpy(), "sticky scale")

    tcs, tss = tpack.quantize_split(w)
    mcs, mss = mpack.quantize_split(wm)
    assert_same(mcs, tcs.numpy(), "split codes")
    assert_same(mss, tss.numpy(), "split scale")
    assert_same(mpack.dequantize_split(mcs, mss),
                tpack.dequantize_split(tcs, tss).numpy(), "split deq")


def test_update_parity():
    torch.manual_seed(7)
    w = torch.randn(16, 96) * 0.05
    codes, scale = tpack.quantize(w)
    kappa = torch.randint(0, 4, (16, 96), dtype=torch.uint8)
    grad = torch.randn(16, 96) * 0.01
    cm, sm, km, gm = (mx.array(t.numpy()) for t in (codes, scale, kappa, grad))

    tv, tg = tupdate.rms_update(grad, torch.full((16, 1), 1e-3), 0.9, 1e-3)
    mv, mg = mupdate.rms_update(gm, mx.full((16, 1), 1e-3), 0.9, 1e-3)
    assert_same(mv, tv.numpy(), "v_new")
    assert_same(mg, tg.numpy(), "g_hat")

    tc, tk, ts = tupdate.step(codes, kappa, scale, tg, 0.03,
                              rounding="deterministic", feedback=True)
    mc, mk, ms = mupdate.step(cm, km, sm, mg, 0.03,
                              rounding="deterministic", feedback=True)
    assert_same(mc, tc.numpy(), "step codes")
    assert_same(mk, tk.numpy(), "step kappa")
    assert_same(ms, ts.numpy(), "step scale")

    tb, tgh = tupdate.rms_update_block(grad, torch.full((16, 3), 127, dtype=torch.uint8),
                                       0.9, 1e-3, codec=tupdate.encode_fp8,
                                       decoder=tupdate.decode_fp8)
    mb, mgh = mupdate.rms_update_block(gm, mx.full((16, 3), 127, dtype=mx.uint8),
                                       0.9, 1e-3, codec=mupdate.encode_fp8,
                                       decoder=mupdate.decode_fp8)
    assert_same(mb, tb.numpy(), "block bytes")
    assert_same(mgh, tgh.numpy(), "block ghat")

    x = torch.rand(1000) * 12 - 6
    assert_same(mupdate.deterministic_round_ladder(mx.array(x.numpy())),
                tupdate.deterministic_round_ladder(x).numpy(), "det round")
    assert_same(mupdate.delta(cm, "rel"), tupdate.delta(codes, "rel").numpy(), "delta")
    assert_same(mupdate.code_from_index(mupdate.signed_index(cm)),
                tupdate.code_from_index(tupdate.signed_index(codes)).numpy(), "index roundtrip")