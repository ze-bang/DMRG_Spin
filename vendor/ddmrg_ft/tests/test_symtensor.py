"""Randomised validation of the block-sparse tensor core against dense numpy."""
import numpy as np
import pytest

from ddmrg_ft.linalg import symtensor as st
from ddmrg_ft.linalg.charges import ChargeInfo, LegCharge, LegPipe, make_pipe

MODS = [[1], [1, 1], [2], [1, 3], []]


def rand_leg(rng, ci, n, qconj=1, qmax=2):
    if ci.qnumber:
        qf = ci.make_valid(rng.integers(-qmax, qmax + 1, size=(n, ci.qnumber)))
        qf = qf[np.lexsort(tuple(qf[:, i] for i in reversed(range(ci.qnumber))))]
    else:
        qf = np.zeros((n, 0), dtype=int)
    return LegCharge.from_qflat(ci, qf, qconj)


def rand_t(rng, ci, legs, qtotal=None):
    return st.SymTensor.from_func(lambda sh: rng.standard_normal(sh), legs,
                                  np.float64, qtotal)


@pytest.mark.parametrize("trial", range(40))
def test_tensordot_matches_dense(trial):
    rng = np.random.default_rng(1000 + trial)
    ci = ChargeInfo(MODS[trial % len(MODS)])
    r = int(rng.integers(2, 5))
    legs = [rand_leg(rng, ci, int(rng.integers(2, 7)), int(rng.choice([1, -1])))
            for _ in range(r)]
    qt = ci.make_valid(rng.integers(-1, 2, size=ci.qnumber)) if ci.qnumber else None
    a = rand_t(rng, ci, legs, qt)
    da = a.to_ndarray()

    nc = int(rng.integers(1, r))
    ax_a = sorted(rng.choice(r, size=nc, replace=False).tolist())
    r2 = int(rng.integers(nc, nc + 3))
    ax_b = sorted(rng.choice(r2, size=nc, replace=False).tolist())
    bl = [None] * r2
    for k, j in enumerate(ax_b):
        bl[j] = legs[ax_a[k]].conj()
    extra = iter([rand_leg(rng, ci, int(rng.integers(2, 6)), int(rng.choice([1, -1])))
                  for _ in range(r2 - nc)])
    for j in range(r2):
        if bl[j] is None:
            bl[j] = next(extra)
    qt2 = ci.make_valid(rng.integers(-1, 2, size=ci.qnumber)) if ci.qnumber else None
    b = rand_t(rng, ci, bl, qt2)

    res = st.tensordot(a, b, (ax_a, ax_b))
    ref = np.tensordot(da, b.to_ndarray(), (ax_a, ax_b))
    got = res.to_ndarray() if isinstance(res, st.SymTensor) else res
    assert np.allclose(got, ref, atol=1e-11)


@pytest.mark.parametrize("trial", range(20))
def test_transpose_and_combine_split_roundtrip(trial):
    rng = np.random.default_rng(2000 + trial)
    ci = ChargeInfo(MODS[trial % len(MODS)])
    r = int(rng.integers(3, 5))
    legs = [rand_leg(rng, ci, int(rng.integers(2, 6)), int(rng.choice([1, -1])))
            for _ in range(r)]
    a = rand_t(rng, ci, legs)
    da = a.to_ndarray()
    perm = list(rng.permutation(r))
    assert np.allclose(a.transpose(perm).to_ndarray(), da.transpose(perm))

    g = sorted(rng.choice(r, size=2, replace=False).tolist())
    singles = [x for x in range(r) if x not in g]
    order = []
    for pos, kind in sorted([(min(g), "g")] + [(s, "s") for s in singles]):
        order.extend(g if kind == "g" else [pos])
    back = a.combine_legs([g]).split_legs()
    assert np.allclose(back.to_ndarray(), da.transpose(order), atol=1e-12)


def test_svd_qr_eigh():
    rng = np.random.default_rng(7)
    ci = ChargeInfo([1])
    l0, l1 = rand_leg(rng, ci, 8, 1), rand_leg(rng, ci, 7, -1)
    a = rand_t(rng, ci, [l0, l1], ci.make_valid([1]))
    U, S, V, err, rn = st.svd(a)
    U = U.copy()
    U.iscale_axis(S, 1)
    assert np.allclose(st.tensordot(U, V, (1, 0)).to_ndarray(), a.to_ndarray(), atol=1e-11)
    Q, R = st.qr(a)
    assert np.allclose(st.tensordot(Q, R, (1, 0)).to_ndarray(), a.to_ndarray(), atol=1e-11)
    h = st.tensordot(a, a.conj().transpose([1, 0]), (1, 0))
    h.iset_leg_labels([None, None])
    W, _ = st.eigh(h)
    assert np.allclose(np.sort(W), np.sort(np.linalg.eigvalsh(h.to_ndarray())), atol=1e-10)


def test_svd_truncation_reports_error():
    rng = np.random.default_rng(11)
    ci = ChargeInfo([1])
    l0, l1 = rand_leg(rng, ci, 10, 1), rand_leg(rng, ci, 10, -1)
    a = rand_t(rng, ci, [l0, l1])
    U, S, V, err, rn = st.svd(a, chi_max=3)
    assert len(S) <= 3
    assert 0.0 < err < 1.0


def test_pipe_cache_distinguishes_pipes_from_plain_legs():
    """A LegPipe and a plain leg with identical charges must not share a cache slot."""
    ci = ChargeInfo([1])
    leg = LegCharge.from_qflat(ci, [[-1], [1]])
    pipe = make_pipe([leg, leg])
    plain = LegCharge(ci, pipe.slices, pipe.charges, pipe.qconj)
    assert pipe.hash_key() != plain.hash_key()
    assert make_pipe([pipe]) is not make_pipe([plain])
    assert isinstance(make_pipe([pipe]).legs[0], LegPipe)


def test_concat_legs_handles_qconj_mismatch():
    ci = ChargeInfo([1])
    la = LegCharge.from_qflat(ci, [[0], [1]], qconj=+1)
    lb = LegCharge.from_qflat(ci, [[0], [-1]], qconj=-1)
    out = st.concat_legs(la, lb)
    assert out.qconj == +1
    signed = np.concatenate([la.qconj * la.charges, lb.qconj * lb.charges])
    assert np.array_equal(ci.make_valid(out.qconj * out.charges), ci.make_valid(signed))
