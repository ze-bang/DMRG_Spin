"""Measurements on infinite-MPS ground states (TeNPy iMPS): the transfer-matrix spectrum and correlation lengths by
charge sector, momentum polarization with its diagnostics, string and plaquette expectation values, and the central
charge from finite-entanglement scaling.

Momentum polarization (Tu, Zhang, Qi 2013; Zaletel, Mong, Pollmann 2013; Cincio, Vidal 2013). On an infinite
cylinder of circumference Ly, let T_y translate once around it. Its action on the left Schmidt states of a
translation-invariant iMPS is a unitary U (TeNPy ``compute_K``), known only up to a phase; compute_K also returns the
eigenvalues W_j = s_j^2 e^{i k_j} of s U s (s the Schmidt values), with an arbitrary common phase. A full turn is the
identity on the spins, so U^Ly = e^{i phi} 1: every e^{i Ly k_j} equals e^{i phi}. With w_j = |W_j|,

    theta = arg sum_j W_j - arg(sum_j w_j e^{i Ly k_j}) / Ly        (mod 2 pi / Ly)

does not depend on the common phase, and (Ly / 2 pi) theta = h_a - c/24 (mod 1) up to non-universal corrections, for
the minimally entangled state of anyon flux a. It is computed from W, not from U: U = s^-1 (s U s) s^-1 divides by the
Schmidt values, so it is only as good as the smallest one kept. A Schmidt state of near-zero weight (TeNPy's iDMRG
with a mixer can leave values far below its cutoff; see ``drop_null_schmidt``) makes U, and through U^Ly the whole
matrix, meaningless: on such a toric-code state ||U^Ly - e^{i phi}|| / sqrt(chi) was 20-130 and the fermion's h = 1/2
read as 0. In W such states carry their (tiny) weight. Once they are dropped, both readings agree (to 1e-14 on the
toric code), but the W-based one does not depend on how clean the Schmidt spectrum is.
``momentum_polarization`` returns theta with the diagnostics a reading needs: the overlap |ov| of the state with its
translate (1 for an invariant state), the weight-averaged deviation of the e^{i Ly k_j} from e^{i phi}, |sum W| = |Tr
rho U| (a polarization phase is meaningless when it is ~0), the truncation error of the permutation, and the U-based
quantities of earlier scripts (``legacy``).
"""
from __future__ import annotations

import math

import numpy as np

TWO_PI = 2 * np.pi


def _canonical(psi, tol=1e-6):
    psi.convert_form("B")
    if np.linalg.norm(psi.norm_test()) > tol:
        psi.canonical_form()


def drop_null_schmidt(psi, cutoff: float) -> int:
    """Remove from an infinite MPS, on every bond, the Schmidt states whose value is below ``cutoff``, then restore
    canonical form (only if any were removed). Returns how many were removed.

    TeNPy's iDMRG with a mixer can end with such states still in the MPS (values from 1e-16 down to exact zeros, far
    below its own svd_min, after tens of sweeps without the mixer). TeNPy's norm_test weights every tensor with the
    Schmidt values and does not see them; but the B form divides by those values, so on them B is arbitrary (up to
    ~1/S), and everything that contracts B without that weight returns garbage: the transfer matrix (eigenvalues
    ~1e14), the MPO energy per site, string expectation values, and TeNPy's canonical_form itself, which diagonalizes
    the transfer matrix (toric code at Ly = 2, fermion flux: <W_x> = 0.57 for -1, MPO energy -3e29 for -1.5). On the
    states kept, B is well defined (it divides only by S >= cutoff), so the projection changes the state by at most the
    dropped weight, sum S^2 <= chi cutoff^2 per bond, and the transfer matrix is then well conditioned."""
    if psi.finite:
        raise ValueError("drop_null_schmidt is for infinite MPS")
    psi.convert_form("B")
    dropped = 0
    for i in range(psi.L):
        S = np.asarray(psi.get_SL(i), dtype=float)
        keep = S >= cutoff           # as TeNPy's svd_min: keep S >= cutoff
        if keep.all():
            continue
        if not keep.any():
            raise ValueError(f"drop_null_schmidt: no Schmidt value >= {cutoff} on bond {i}")
        dropped += int(np.count_nonzero(~keep))
        j = (i - 1) % psi.L          # the site whose right bond this is (L - 1 for bond 0)
        Bj = psi.get_B(j, "B").copy()
        Bj.iproject(keep, "vR")
        psi.set_B(j, Bj, "B")
        Bi = psi.get_B(i, "B").copy()
        Bi.iproject(keep, "vL")
        psi.set_B(i, Bi, "B")
        psi.set_SL(i, S[keep] / np.linalg.norm(S[keep]))
    if dropped:
        psi.canonical_form()
    return dropped


def transfer_spectrum(psi, dsz=(0, 1), n=4, cell_length=None, momenta=False, Ty=None, Ly=None, columns=None,
                      tol=1e-4, degeneracy_tol=1e-8, extra=None, trunc_par=None, label_tol=0.1):
    """Leading eigenvalues eta of the transfer matrix of one unit cell, in the sector whose eigenvector changes S^z
    by Delta S^z (U(1) states; a state without charges has one sector, reported as Delta S^z = 0), and the lengths
    xi = -cell_length / ln|eta|. ``cell_length``: the unit cell's length in the unit wanted (default: sites, psi.L;
    columns for a cylinder). In the Delta S^z = 0 sector the identity eigenvalue 1 is dropped. Sectors +q and -q
    have the same |eta| (eta and momenta are complex conjugated), so only q >= 0 is needed. Returns
    {dsz: {"eta": [...], "xi": [...]}}.

    ``momenta=True`` adds to each sector a list ``modes`` of the n leading eigenvalues with their momenta, and a key
    ``"momenta"`` with the checks they rest on (``transfer_momenta``; the keyword arguments after ``momenta`` are
    its options). The lists ``eta``, ``abs_eta`` and ``xi`` are computed as without it."""
    from tenpy.networks.mps import TransferMatrix
    _canonical(psi)
    if momenta:
        out = transfer_spectrum(psi, dsz=dsz, n=n, cell_length=cell_length)
        mom = transfer_momenta(psi, dsz=dsz, n=n, cell_length=cell_length, Ty=Ty, Ly=Ly, columns=columns, tol=tol,
                               degeneracy_tol=degeneracy_tol, extra=extra, trunc_par=trunc_par, label_tol=label_tol)
        for q, modes in mom["modes"].items():
            out.setdefault(q, {})["modes"] = modes
        out["momenta"] = mom["check"]
        return out
    cell_length = psi.L if cell_length is None else cell_length
    charged = psi.chinfo.qnumber > 0
    out = {}
    for q in (dsz if charged else (0,)):
        sector = psi.chinfo.make_valid([2 * q]) if charged else 0
        k = n + 1 if q == 0 else n
        try:
            T = TransferMatrix(psi, psi, charge_sector=sector, form="B")
            eta, _ = T.eigenvectors(num_ev=k, which="LM")
        except Exception as err:     # an empty sector (no such charge difference at this chi)
            out[int(q)] = {"eta": [], "xi": [], "error": repr(err)}
            continue
        eta = np.asarray(eta, dtype=complex)
        eta = eta[np.argsort(-np.abs(eta))]
        lead = None
        if q == 0:
            lead = complex(eta[0])
            eta = eta[1:]
        eta = eta[:n]
        mag = np.abs(eta)
        xi = [float(-cell_length / np.log(m)) if 0 < m < 1 else (np.inf if m >= 1 else 0.0) for m in mag]
        rec = {"eta": [[float(e.real), float(e.imag)] for e in eta], "abs_eta": [float(m) for m in mag], "xi": xi}
        if lead is not None:
            rec["leading"] = [lead.real, lead.imag]
        out[int(q)] = rec
    return out


def correlation_length(spectrum: dict) -> float:
    """The largest xi over the sectors of a ``transfer_spectrum`` result."""
    xs = [x for q, rec in spectrum.items() if q != "momenta" for x in rec.get("xi", [])[:1]]
    return float(max(xs)) if xs else 0.0


# ---- momenta of the transfer-matrix spectrum ------------------------------------------------------------------------
MOMENTUM_CONVENTION = (
    "A mode of momentum (kx, ky) is the channel whose amplitude in <O(0) P(r)> is multiplied by exp(i kx) when P moves "
    "one column along the cylinder and by exp(i ky) when P moves one site around it (site i to Ty[i]); so "
    "<O(0,0) P(x,y)> ~ sum over modes of |eta|^x exp(i kx x + i ky y), x in columns. Sector Delta S^z = q holds the "
    "correlations with P raising S^z by q; sector -q has the complex-conjugate eta and momenta (-kx, -ky). kx and ky "
    "in [0, 2 pi).")


def _angle(z) -> float:
    """arg z in [0, 2 pi), with values within 1e-12 of 2 pi given as 0."""
    a = float(np.angle(z) % TWO_PI)
    return 0.0 if a > TWO_PI - 1e-12 else a


def _perm_order(perm) -> int:
    """How many applications of a permutation give the identity (the lcm of its cycle lengths)."""
    perm = [int(p) for p in perm]
    seen = [False] * len(perm)
    order = 1
    for i in range(len(perm)):
        n, j = 0, i
        while not seen[j]:
            seen[j], j, n = True, perm[j], n + 1
        if n:
            order = order * n // math.gcd(order, n)
    return order


def _polar(R, s):
    """For a square matrix R with legs (vL, vL*) whose vL* leg is a bond with Schmidt values s: (the unitary polar
    part of R, ||R^+ R - 1|| / sqrt(chi), ||(R^+ R - 1) diag(s)|| with s normalized). The weighted deviation is the
    one that matters: Schmidt states of tiny weight are not converged by DMRG, so a gauge map between two bonds of an
    invariant state is unitary on the states that carry the weight, not on those (TFI chain at chi 15: singular
    values of the one-site shift map down to 0.9989 on states of weight < 1e-13, with an overlap per cell 1 to
    2e-16; within near-degenerate pairs of such states it rotates by ~0.2 rad)."""
    import tenpy.linalg.np_conserved as npc
    s = np.asarray(s, dtype=float)
    s = s / np.linalg.norm(s)
    RR = npc.tensordot(R.conj(), R, axes=("vL*", "vL")).itranspose(["vL", "vL*"])
    w = float(np.real(np.sum(s ** 2 * np.real(np.diag(RR.to_ndarray())))))
    RR = RR / w                     # normalized on the weighted states (a Frobenius norm would spread the tiny
    D = RR - npc.eye_like(RR, 0, labels=["vL", "vL*"])   # states' deviation over all of them)
    raw = float(npc.norm(D) / np.sqrt(RR.shape[0]))
    weighted = float(npc.norm(D.scale_axis(s, "vL*")))
    U, _, VH = npc.svd(R, inner_labels=["i", "i*"])
    Ru = npc.tensordot(U, VH, axes=("i", "i*")).itranspose(["vL", "vL*"])
    return Ru, raw, weighted


def _ad(V, X):
    """V X V^+ for X with legs (vL, vL*) on the bond where V acts."""
    import tenpy.linalg.np_conserved as npc
    Y = npc.tensordot(V, X, axes=("vL*", "vL"))
    return npc.tensordot(Y, V.conj(), axes=("vL*", "vL")).itranspose(["vL", "vL*"])


def translation_gauge(psi, perm, trunc_par=None):
    """How a permutation of the sites of every unit cell (``perm``: new site i <- old site perm[i], as
    ``momentum_polarization``) acts on bond 0 of an iMPS invariant under it: the unitary V with
    B'(s) = V B(s) V^+, where B is the unit cell's tensor (right canonical) and B' that of the permuted state. V is
    the dominant right eigenvector of the mixed transfer matrix of psi and its permuted copy (whose overlap per cell,
    the eigenvalue, has modulus 1 for an invariant state). The transfer matrix then commutes with X -> V X V^+, so
    its eigenvectors carry an eigenvalue lambda of that map, a power of exp(2 pi i / order of perm). Direction
    (measured; test_momentum_convention_against_correlations): V X V^+ takes
    the right vector of an operator at site perm[i] to that of the same operator at site i, so moving an operator
    from i to perm[i] multiplies a mode's amplitude by conj(lambda).
    Returns (V, overlap per cell, truncation error of the permutation, unitarity, Schmidt-weighted unitarity), V the
    unitary polar part of the eigenvector (``_polar``)."""
    import tenpy.linalg.np_conserved as npc
    from tenpy.networks.mps import TransferMatrix
    _canonical(psi)
    if trunc_par is None:
        trunc_par = {"chi_max": 4 * max(psi.chi), "svd_min": 1e-12}
    psi_t = psi.copy()
    terr = psi_t.permute_sites(np.asarray(perm, dtype=int), trunc_par=trunc_par)
    psi_t.convert_form("B")
    T = TransferMatrix(psi, psi_t, transpose=False, charge_sector=0, form="B")
    ov, vec = T.eigenvectors(num_ev=1, which="LM")
    V = vec[0].split_legs(0).itranspose(["vL", "vL*"])
    V = V * (np.sqrt(V.shape[0]) / npc.norm(V))
    Vu, raw, weighted = _polar(V, psi.get_SL(0))
    return Vu, complex(ov[0]), float(terr.eps), raw, weighted


def column_shift(psi, columns):
    """Is the iMPS (unit cell of ``columns`` columns of psi.L / columns sites each, in order) invariant under a
    shift by one column? The dominant right eigenvector R of the mixed transfer matrix of psi and psi shifted by one
    column maps bond 0 to the bond after the first column; for an invariant state the eigenvalue (the overlap per
    cell) has modulus 1, R is unitary on the Schmidt states that carry weight (``_polar``), and the first column's
    tensors with R's unitary polar part appended, B1 ... B_m R, form a one-column iMPS of the same state, whose
    transfer matrix F has F^columns = the cell's. Returns (tensors or None, check) with check = {"overlap_cell":
    [|ov|, arg ov], "overlap_column": |ov|^(1/columns), "unitarity", "unitarity_weighted", "charge": the charge R
    carries, "chi"}."""
    import tenpy.linalg.np_conserved as npc
    from tenpy.networks.mps import TransferMatrix
    L = psi.L
    if columns < 1 or L % columns:
        raise ValueError(f"column_shift: {L} sites do not split into {columns} columns")
    spc = L // columns
    _canonical(psi)
    if columns == 1:
        return [psi.get_B(i, "B").copy() for i in range(L)], {"overlap_cell": [1.0, 0.0], "overlap_column": 1.0,
                                                              "unitarity": 0.0, "unitarity_weighted": 0.0,
                                                              "charge": None, "trivial": True}
    psi_r = psi.copy()
    psi_r.roll_mps_unit_cell(-spc)          # its cell starts at the second column
    chi0, chim = psi.get_B(0).get_leg("vL").ind_len, psi.get_B(spc).get_leg("vL").ind_len
    check = {"chi": [int(chi0), int(chim)]}
    if chi0 != chim:
        check.update(overlap_cell=[0.0, 0.0], overlap_column=0.0, unitarity=None, unitarity_weighted=None,
                     charge=None, reason="bond dimensions at the column boundaries differ")
        return None, check
    T = TransferMatrix(psi, psi_r, transpose=False, charge_sector=None, form="B")
    ov, vec = T.eigenvectors(num_ev=1, which="LM")
    R = vec[0].split_legs(0).itranspose(["vL", "vL*"])
    R = R * (np.sqrt(chi0) / npc.norm(R))
    ov = complex(ov[0])
    R, raw, weighted = _polar(R, psi.get_SL(0))
    check.update(overlap_cell=[abs(ov), float(np.angle(ov))], overlap_column=abs(ov) ** (1.0 / columns),
                 unitarity=raw, unitarity_weighted=weighted,
                 charge=[int(x) for x in np.asarray(R.qtotal).ravel()])
    Bs = [psi.get_B(i, "B").copy() for i in range(spc)]
    last = npc.tensordot(Bs[-1], R, axes=("vR", "vL"))
    last.ireplace_label("vL*", "vR")
    Bs[-1] = last.itranspose(["vL", "p", "vR"])
    return Bs, check


def _groups(eta, tol):
    """Indices of eta grouped by |eta_i - eta_j| <= tol (transitively)."""
    n, done, groups = len(eta), set(), []
    for i in range(n):
        if i in done:
            continue
        g, k = [i], 0
        done.add(i)
        while k < len(g):
            for j in range(n):
                if j not in done and abs(eta[j] - eta[g[k]]) <= tol:
                    done.add(j)
                    g.append(j)
            k += 1
        groups.append(sorted(g))
    return groups


def _group_labels(eta, vecs, ops, degeneracy_tol, weight=None):
    """Eigenvalues of maps that commute with a transfer matrix (``ops``: name -> function on X with legs vL, vL*),
    on its eigenvectors: within each group of equal eigenvalues eta (an eigenspace is mapped into itself) each map's
    matrix R_op (op X_b = sum_c X_c R_cb) is computed and the maps are diagonalized together (through a generic
    linear combination, as they commute). ``weight``: the Schmidt values s of the bond; inner products and norms are
    then taken of s X s, the form in which a right eigenvector enters correlation functions (the left environment of
    an operator carries s on both legs). Without it, components on Schmidt states of tiny weight, which DMRG does not
    converge and on which a symmetry's gauge map is not exact, count fully: on a two-leg ladder at chi 32 every
    leg-exchange label failed (closure 0.4 to 1) although the state is invariant to 2.5e-14. Per index: {"group",
    "lam": {op: eigenvalue}, "closure": {op: max_b ||op X_b - sum_c X_c R_cb|| / ||X_b|| (weighted), 0 when the group
    is a whole eigenspace of an exact symmetry}, "offdiag": {op: off-diagonal norm left after the joint
    diagonalization}}."""
    import tenpy.linalg.np_conserved as npc
    scale = max(abs(eta[0]), 1e-300) if len(eta) else 1.0
    labels = [None] * len(eta)
    names = list(ops)
    if weight is not None:
        w = np.asarray(weight, dtype=float)
        w = w / np.linalg.norm(w)

        def wt(x):
            return x.scale_axis(w, "vL").iscale_axis(w, "vL*")
    else:
        def wt(x):
            return x
    for gid, g in enumerate(_groups(eta, degeneracy_tol * scale)):
        X = [vecs[i] for i in g]
        WX = [wt(x) for x in X]
        S = np.array([[npc.inner(a, b, axes="labels", do_conj=True) for b in WX] for a in WX])
        Rs, closure = {}, {}
        for name in names:
            OX = [wt(ops[name](x)) for x in X]
            A = np.array([[npc.inner(a, b, axes="labels", do_conj=True) for b in OX] for a in WX])
            R = np.linalg.solve(S, A)
            cl = 0.0
            for b in range(len(g)):
                Y = OX[b].copy()
                for c in range(len(g)):
                    Y = Y - R[c, b] * WX[c]
                cl = max(cl, float(npc.norm(Y) / npc.norm(WX[b])))
            Rs[name], closure[name] = R, cl
        mix = sum(R * (0.6180339887 + 0.3141592654j) ** k for k, R in enumerate(Rs.values()))
        _, W = np.linalg.eig(mix)
        Wi = np.linalg.inv(W)
        diag = {name: Wi @ R @ W for name, R in Rs.items()}
        off = {name: float(np.linalg.norm(D - np.diag(np.diag(D)))) for name, D in diag.items()}
        for pos, i in enumerate(g):
            labels[i] = {"group": gid, "lam": {name: complex(D[pos, pos]) for name, D in diag.items()},
                         "closure": dict(closure), "offdiag": dict(off)}
    return labels


def transfer_momenta(psi, dsz=(0, 1), n=4, cell_length=None, Ty=None, Ly=None, columns=None, tol=1e-4,
                     degeneracy_tol=1e-8, extra=None, trunc_par=None, label_tol=0.1):
    """Momenta of the leading transfer-matrix modes of an iMPS on a cylinder (``MOMENTUM_CONVENTION``). The modes are
    the eigenvalues and eigenvectors of the unit cell's transfer matrix, as in ``transfer_spectrum``; the momenta are
    the eigenvalues, on those eigenvectors, of maps that commute with it (``_group_labels``, in the Schmidt-weighted
    metric in which a mode enters correlation functions). A label is a choice among discrete candidates; it is kept
    when the map's closure on the mode's group is at most ``label_tol`` and the phase lies within a quarter of the
    candidates' spacing of one of them.

    Around the cylinder (``Ty``: the translation by one site around it as a permutation of the cell's sites, new
    site i <- old site perm[i], e.g. ``spec.lattice["Ty"]``; ``Ly`` defaults to the permutation's order): the map
    X -> V X V^+ of ``translation_gauge``, eigenvalue exp(i ky), ky one of 2 pi m / Ly (also ||lambda| - 1| <=
    label_tol). Refused for the state (``ky_refused``) when 1 - |overlap per cell| exceeds ``tol`` or the
    Schmidt-weighted unitarity of V exceeds sqrt(tol).
    Along the cylinder: arg(eta) fixes the momentum per cell only, kx modulo 2 pi / columns for a cell of ``columns``
    columns (default 1: kx = arg eta). When the state is invariant under a one-column shift (``column_shift``, same
    two tests), the one-column transfer matrix F (of B1 ... B_m R; F^columns = the cell's for an exactly invariant
    MPS) has on each mode an eigenvalue lambda_x, and kx is the candidate (arg eta + 2 pi j) / columns nearest to
    arg lambda_x. The eigenvalues stay the cell's: an iDMRG state is exactly invariant only on the Schmidt states that
    carry weight, and F^columns differs from the cell's transfer matrix on the others (``cell_match`` =
    ||lambda_x|^columns / |eta| - 1|, reported: 0.002 to 0.03 on the leading modes of TFI and spin-1 Heisenberg
    chains at chi 15 and 64, the phases unambiguous). ``kx_cell`` = arg eta and the candidates are always given.
    ``extra``: eigenvalues computed beyond n, so that a degenerate group at the cut is complete (default Ly + 2).

    Returns {"modes": {q: [mode, ...]}, "check": {...}}; mode = {"eta", "abs_eta", "xi" (cell_length units),
    "xi_columns", "kx_cell", "kx_candidates", "kx", "kx_dev", "lambda_x", "cell_match", "closure_x", "ky", "m_y",
    "ky_dev", "lambda_y", "closure_y", "group"}."""
    from tenpy.networks.mps import TransferMatrix
    _canonical(psi)
    L = psi.L
    columns = 1 if columns is None else int(columns)
    if columns < 1 or L % columns:
        raise ValueError(f"transfer_momenta: {L} sites do not split into {columns} columns")
    cell_length = L if cell_length is None else cell_length
    check = {"columns": columns, "sites_per_column": L // columns, "tol": tol, "label_tol": label_tol,
             "degeneracy_tol": degeneracy_tol, "convention": MOMENTUM_CONVENTION}
    ops = {}
    if Ty is not None:
        Ly = _perm_order(Ty) if Ly is None else int(Ly)
        V, ov, terr, udev, uw = translation_gauge(psi, Ty, trunc_par)
        ok = bool(1 - abs(ov) <= tol and uw <= math.sqrt(tol))
        check["Ty"] = {"Ly": Ly, "overlap_cell": [abs(ov), float(np.angle(ov))], "trunc_err": terr, "unitarity": udev,
                       "unitarity_weighted": uw, "ok": ok}
        if ok:
            ops["y"] = lambda X, V=V: _ad(V, X)
        else:
            check["ky_refused"] = (f"the state is not invariant under Ty: 1 - |overlap per cell| = {1 - abs(ov):.3g} "
                                   f"(tol {tol}), weighted unitarity of the gauge {uw:.3g} (tol {math.sqrt(tol):.3g})")
    if columns > 1:
        Bs, cs = column_shift(psi, columns)
        ok = bool(Bs is not None and 1 - cs["overlap_cell"][0] <= tol and cs["unitarity_weighted"] <= math.sqrt(tol))
        cs["ok"] = ok
        check["column_shift"] = cs
        if ok:
            F = TransferMatrix.from_Ns_Ms([B.copy() for B in Bs], [B.copy() for B in Bs], transpose=False,
                                          charge_sector=None, unit_cell_width=1)
            ops["x"] = lambda X, F=F: F.matvec(X).itranspose(["vL", "vL*"])
        else:
            uw = cs.get("unitarity_weighted")
            check["kx_refused"] = (f"the state is not invariant under a one-column shift: 1 - |overlap per cell| = "
                                   f"{1 - cs['overlap_cell'][0]:.3g} (tol {tol})"
                                   + (f", weighted unitarity {uw:.3g} (tol {math.sqrt(tol):.3g})" if uw is not None
                                      else "")
                                   + (f" ({cs['reason']})" if cs.get("reason") else ""))
    check["kx_resolved"] = columns == 1 or "x" in ops
    unit = cell_length / columns
    charged = psi.chinfo.qnumber > 0
    extra = (Ly + 2 if Ly else 2) if extra is None else int(extra)
    modes = {}
    for q in (dsz if charged else (0,)):
        sector = psi.chinfo.make_valid([2 * q]) if charged else 0
        k = n + extra + (1 if q == 0 else 0)
        try:
            T = TransferMatrix(psi, psi, charge_sector=sector, form="B")
            eta, vecs = T.eigenvectors(num_ev=k, which="LM")
        except Exception as err:     # an empty sector (no such charge difference at this chi)
            modes[int(q)] = [{"error": repr(err)}]
            continue
        eta = np.asarray(eta, dtype=complex)
        order = np.argsort(-np.abs(eta), kind="stable")
        eta = eta[order]
        vecs = [vecs[i].split_legs(0).itranspose(["vL", "vL*"]) for i in order]
        if q == 0:                   # the identity
            check["leading"] = [float(eta[0].real), float(eta[0].imag)]
            eta, vecs = eta[1:], vecs[1:]
        labels = (_group_labels(eta, vecs, ops, degeneracy_tol, weight=psi.get_SL(0)) if ops
                  else [None] * len(eta))
        rows = []
        for i in range(min(n, len(eta))):
            e = complex(eta[i])
            a = abs(e)
            kx_cell = _angle(e)
            cands = sorted(_angle(np.exp(1j * (kx_cell + TWO_PI * j) / columns)) for j in range(columns))
            row = {"eta": [e.real, e.imag], "abs_eta": a,
                   "xi": float(-cell_length / np.log(a)) if 0 < a < 1 else (np.inf if a >= 1 else 0.0),
                   "xi_columns": float(-columns / np.log(a)) if 0 < a < 1 else (np.inf if a >= 1 else 0.0),
                   "kx_cell": kx_cell, "kx_candidates": cands, "kx": kx_cell if columns == 1 else None, "ky": None,
                   "m_y": None}
            lab = labels[i]
            if lab is not None:
                row["group"] = lab["group"]
                if "x" in lab["lam"]:
                    lx = lab["lam"]["x"]
                    ax = _angle(lx)
                    d = [abs((ax - c + np.pi) % TWO_PI - np.pi) for c in cands]
                    j = int(np.argmin(d))
                    match = abs(abs(lx) ** columns / max(a, 1e-300) - 1)
                    row.update(lambda_x=[lx.real, lx.imag], kx_dev=float(d[j]), cell_match=float(match),
                               closure_x=lab["closure"]["x"], offdiag_x=lab["offdiag"]["x"])
                    if d[j] <= np.pi / (4 * columns) and lab["closure"]["x"] <= label_tol:
                        row["kx"] = cands[j]
                    else:
                        row["kx_refused"] = "one-column map: closure above label_tol or phase between candidates"
                if "y" in lab["lam"]:
                    ly = lab["lam"]["y"]
                    ky = _angle(np.conj(ly))       # moving P from i to Ty[i] multiplies by conj(lambda)
                    m = int(round(ky * Ly / TWO_PI)) % Ly
                    dev = abs((ky - TWO_PI * m / Ly + np.pi) % TWO_PI - np.pi)
                    row.update(lambda_y=[ly.real, ly.imag], ky_dev=float(dev), closure_y=lab["closure"]["y"],
                               offdiag_y=lab["offdiag"]["y"])
                    if (dev <= np.pi / (2 * Ly) and abs(abs(ly) - 1) <= label_tol
                            and lab["closure"]["y"] <= label_tol):
                        row.update(ky=TWO_PI * m / Ly, m_y=m)
                    else:
                        row["ky_refused"] = ("translation gauge: closure or ||lambda| - 1| above label_tol, or phase "
                                             "between candidates")
            rows.append(row)
        modes[int(q)] = rows
    return {"modes": modes, "check": check}


def momentum_polarization(psi, perm, Ly, trunc_par=None):
    """Momentum polarization of an iMPS on a cylinder (module docstring). ``perm``: the translation around the
    cylinder as a permutation of the unit cell's sites, new site i <- old site perm[i] (``lattice.translations
    ["Ty"]``); ``Ly``: how many translations make a full turn. Returns a dict: ``h_minus_c24_mod1`` = (Ly/2pi) theta
    in [0, 1), ``theta``, ``abs_rho_U`` = |Tr rho U|, ``abs_rho_ULy`` (1 for an exact state), ``ULy_dev_weighted`` =
    sqrt(sum_j w_j |e^{i(Ly k_j - phi)} - 1|^2), ``ov`` (|ov|, arg ov), ``trunc_err``, and ``legacy``: the U-based
    formula theta' = arg(sum W) - arg tr(U^Ly) / Ly with ||U^Ly - e^{i phi'}|| / sqrt(chi) (unweighted). compute_K
    normalizes the phase of W but not of U, so theta' also depends on the eigensolver's arbitrary phase unless the
    state is real; kept to reproduce earlier readings."""
    _canonical(psi)
    if trunc_par is None:
        trunc_par = {"chi_max": 4 * max(psi.chi), "svd_min": 1e-12}
    U, W, _, ov, terr = psi.compute_K(np.asarray(perm), trunc_par=trunc_par)
    W = np.asarray(W, dtype=complex)
    w = np.abs(W)
    w = w / w.sum()
    k = np.angle(W)
    z1 = complex(np.sum(w * np.exp(1j * k)))
    zL = complex(np.sum(w * np.exp(1j * Ly * k)))
    phi = float(np.angle(zL))
    theta = float((np.angle(z1) - phi / Ly) % (TWO_PI / Ly))
    dev_w = float(np.sqrt(np.sum(w * np.abs(np.exp(1j * (Ly * k - phi)) - 1) ** 2)))
    Ud = U.to_ndarray()
    ULy = np.linalg.matrix_power(Ud, Ly)
    phi_u = float(np.angle(np.trace(ULy)))
    dev_u = float(np.linalg.norm(ULy - np.exp(1j * phi_u) * np.eye(len(ULy))) / np.sqrt(len(ULy)))
    lam_legacy = complex(np.sum(W) * np.exp(-1j * phi_u / Ly))
    theta_legacy = float(np.angle(lam_legacy) % (TWO_PI / Ly))
    return {"h_minus_c24_mod1": theta * Ly / TWO_PI, "theta": theta, "abs_rho_U": abs(z1), "abs_rho_ULy": abs(zL),
            "phi": phi, "ULy_dev_weighted": dev_w, "ov": [float(abs(ov)), float(np.angle(ov))],
            "trunc_err": float(terr.eps), "chi": int(len(W)), "Ly": int(Ly),
            "legacy": {"theta": theta_legacy, "h_minus_c24_mod1": theta_legacy * Ly / TWO_PI,
                       "lam_abs": abs(lam_legacy), "ULy_dev": dev_u, "phi": phi_u}}


def mod1_distance(x: float, target: float) -> float:
    """Distance between x and target on the circle R / Z."""
    d = (x - target) % 1.0
    return float(min(d, 1.0 - d))


def string_expectation(psi, ops) -> complex:
    """<prod_k op_k(site_k)> for ops = [(opname, site), ...] on distinct sites (sites >= psi.L reach into later
    unit cells of an infinite MPS). Like the other functions here it first brings psi to canonical form, in place,
    when its norm test fails: TeNPy's expectation values assume canonical form, and on a state left away from it (as
    an unconverged iDMRG run can end) they are off by about the norm error, or without meaning (|<W>| >> 1) when the
    state is far from it."""
    _canonical(psi)
    term = sorted(((o, int(s)) for o, s in ops), key=lambda t: t[1])
    return complex(psi.expectation_value_term(term))


def plaquette_sz2(psi, plaquettes) -> list:
    """<(sum_{i in p} S^z_i)^2> for each plaquette p (tuples of sites): 0 for every plaquette of a state obeying a
    'S^z = 0 per plaquette' rule (e.g. the kagome hexagon rule). Brings psi to canonical form first, as
    ``string_expectation`` does."""
    _canonical(psi)
    site = psi.sites[0]
    sz2 = float(np.real(np.trace(site.get_op("Sz").to_ndarray() @ site.get_op("Sz").to_ndarray()))) / site.dim
    spin_half = site.dim == 2
    out = []
    for p in plaquettes:
        p = sorted(int(s) for s in p)
        v = 0.0
        for k, i in enumerate(p):
            if spin_half:
                v += sz2           # S^z^2 = 1/4 exactly
            else:
                v += float(np.real(psi.expectation_value_term([("Sz Sz", i)])))
            for j in p[k + 1:]:
                v += 2 * float(np.real(psi.expectation_value_term([("Sz", i), ("Sz", j)])))
        out.append(v)
    return out


def entanglement_scaling(S, xi) -> dict:
    """Central charge from finite-entanglement scaling of a critical chain (Calabrese-Cardy; Pollmann et al. 2009):
    S = (c / 6) ln xi + const over states at several chi. Least-squares fit; returns c and the fit residual."""
    S, lx = np.asarray(S, dtype=float), np.log(np.asarray(xi, dtype=float))
    A = np.vstack([lx, np.ones_like(lx)]).T
    (slope, b), res, *_ = np.linalg.lstsq(A, S, rcond=None)
    return {"c": float(6 * slope), "intercept": float(b),
            "rms_residual": float(np.sqrt(np.mean((A @ [slope, b] - S) ** 2)))}
