"""Stage S5: real- and imaginary-time evolution of finite MPS (epic §7.5 "Time evolution").

|psi(t)> = exp(-i H t)|psi(0)> (real time) or exp(-tau H)|psi(0)> (``imaginary=True``; the norm of the result is kept
as ``log_norm``). H is the spec's Hamiltonian without its constant (``Trajectory.const`` holds it: add -i const t to
phases, -tau const to log_norm).

Methods (TeNPy backend, finite MPS):

- ``tebd``: Trotter orders 1, 2 and 4 (Suzuki's fractal composition of order-2 steps) for any Hamiltonian of one- and
  two-site terms. The pairs (a, b) are coloured into layers of disjoint pairs (greedy, shortest range first: even and
  odd bonds on a nearest-neighbour chain). A pair that is not adjacent in the
  MPS order is brought together by swap gates and swapped back. A one-site term rides on a gate of its site. Every gate
  is applied at the orthogonality centre and split by a truncated SVD, so the same code runs unitary (real time) and
  non-unitary (imaginary time) gates exactly in the canonical form; the norm the gates remove is accumulated in
  ``log_norm`` (real time: the truncation loss only, the state is kept normalized). Terms on three or more sites are
  refused (use TDVP).
- ``tdvp``: TeNPy's two-site (``nsite=2``, grows the bond dimension up to ``chi``) and one-site (``nsite=1``) engines
  on the spec's MPO: any range, any number of bodies. One-site TDVP cannot grow the bond dimension by itself, so it
  takes a global subspace expansion before each step (``gse`` Krylov vectors H^k|psi>, Yang and White 2020). TeNPy
  1.1.1's own expansion with an MPO raises AttributeError (``self.Krylov_options`` is undefined in
  ``TDVPEngine.prepare_evolve``); the suite does the expansion itself (``_GseTDVP``).
  Imaginary time with TDVP from a state of low bond dimension under a long-range H: ``Evolution.warmup`` takes a few
  steps of size dtau/5 by MPO application first (DDMRG_FT_Spin's rule: two-site TDVP grows each bond by at most
  a factor d per sweep, and the weight it cannot represent is O(dtau), which degrades the run to first order). The
  suite applies TeNPy's W^II exponential (ExpMPOEvolution, order 2) where DDMRG_FT_Spin took fourth-order Taylor steps.
- Backends ``itensors`` / ``itensors-gpu``: real-time TDVP through ``ItensorsBackend.evolve`` (stage S4), same verb.

Refused with the reason (``support``): block2 (no time evolution is wired), infinite MPS, TEBD of many-body terms,
TEBD and imaginary time on ITensors.

Checkpoints: ``Evolution.checkpoint`` names an HDF5 file written at measurement times (every ``checkpoint_every``-th
one, default each): the MPS in canonical form, the time, log_norm, the records so far. ``evolve(..., resume=True)``
continues from it. Partner runs: ``Evolution.partner = {"chi": 2, "dt": 0.5}`` declares the certification run (bond
dimension times 2, time step times 1/2) that ``certify`` runs next to the main one; it reports the largest difference
of every recorded number and the time up to which the two agree within a tolerance."""
from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np

from .backends import GroundState, Schedule, Unsupported
from .model import ModelSpec, canonical_terms, merged_site_ops

METHODS = ("tebd", "tdvp")
TROTTER_ORDERS = (1, 2, 4)


@dataclass
class Evolution:
    """Time-evolution settings. ``dt``: the step (each interval between measurement times is split into equal steps of
    at most ``dt``). ``chi``, ``cutoff``: truncation (largest bond dimension, smallest kept singular value).
    ``order``: TEBD Trotter order 1, 2 or 4. ``nsite``: TDVP 1 or 2. ``gse``: Krylov vectors of the global subspace
    expansion before each one-site TDVP step (0 = none); ``gse_svd_min``: smallest singular value it keeps. ``krylov``:
    TeNPy lanczos_params of the local exponentials. ``warmup``: imaginary-time TDVP only, {"steps": 4, "frac": 0.2}
    (DDMRG_FT_Spin's rule) or None (off). ``checkpoint``: HDF5 file; ``checkpoint_every``: every n-th measurement time.
    ``partner``: {"chi": factor, "dt": factor} of the certification run (``certify``)."""
    method: str = "tdvp"
    dt: float = 0.05
    chi: int = 128
    cutoff: float = 1e-12
    order: int = 2
    nsite: int = 2
    gse: int = 0
    gse_svd_min: float = 1e-10
    krylov: dict | None = None
    warmup: dict | None = None
    checkpoint: str | None = None
    checkpoint_every: int = 1
    partner: dict | None = None

    def to_dict(self):
        return asdict(self)


@dataclass
class Trajectory:
    """One evolution. ``records``: one dict per measurement time with ``t``, ``steps``, ``chi`` (largest bond
    dimension), ``trunc_err`` (accumulated discarded weight), ``log_norm`` (log of the norm the evolution removed or
    added: imaginary time; real time: the truncation loss), ``wall_s`` and the observables. ``psi``: the final MPS
    (TeNPy; ``psi.norm`` is the norm of the evolved state including the start state's norm, for imaginary time
    times exp(log_norm)). ``const``: the spec's constant, not in the evolution operator."""
    records: list
    psi: Any = field(default=None, repr=False)
    backend: str = "tenpy"
    method: str = "tdvp"
    imaginary: bool = False
    const: float = 0.0
    config: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)

    @property
    def t(self):
        return np.array([r["t"] for r in self.records])

    def series(self, key):
        """The recorded values of ``key`` as an array over the measurement times."""
        return np.array([r[key] for r in self.records])


# ---- what runs where ----------------------------------------------------------------------------------------------
def support(spec: ModelSpec, method: str = "tdvp", backend: str = "tenpy", imaginary: bool = False,
            nsite: int = 2) -> tuple:
    """(True, "") when ``backend`` runs ``method`` on this spec, else (False, the reason). ``nsite``: that of a TDVP
    run (``Evolution.nsite``; TeNPy's two-site TDVP needs 2 or more sites)."""
    if method not in METHODS:
        return False, f"method {method!r}: have {METHODS}"
    if spec.infinite:
        return False, "time evolution runs on finite MPS only (infinite MPS are not in stage S5)"
    if backend == "block2":
        return False, "block2: no time evolution is wired in dmrg_suite (use tenpy, or itensors for real-time TDVP)"
    if backend in ("itensors", "itensors-gpu"):
        if method != "tdvp":
            return False, f"{backend}: only real-time TDVP is wired (stage S4); TEBD runs on tenpy"
        if imaginary:
            return False, f"{backend}: only real-time TDVP is wired (stage S4); imaginary time runs on tenpy"
        return True, ""
    if backend != "tenpy":
        return False, f"unknown backend {backend!r}"
    if method == "tdvp" and nsite == 2 and spec.N < 2:
        return False, (f"tdvp: two-site TDVP needs 2 or more sites (this spec has {spec.N}); a single site evolves "
                       "by tebd or one-site TDVP (nsite 1)")
    if method == "tebd":
        terms, _ = canonical_terms(spec)
        many = [ops for _, ops in terms if len({s for _, s in ops}) > 2]
        if many:
            return False, (f"tebd: {len(many)} terms act on three or more sites (e.g. {list(many[0])}); TEBD gates "
                           "are two-site: use tdvp")
    return True, ""


def _check(spec, cfg: Evolution, backend, imaginary):
    ok, why = support(spec, cfg.method, backend, imaginary, cfg.nsite)
    if not ok:
        raise Unsupported(why)
    if cfg.method == "tebd" and cfg.order not in TROTTER_ORDERS:
        raise Unsupported(f"tebd: Trotter order {cfg.order}; have {TROTTER_ORDERS}")
    if cfg.method == "tdvp" and cfg.nsite not in (1, 2):
        raise Unsupported(f"tdvp: nsite {cfg.nsite}; have 1 and 2")
    if not cfg.dt > 0:
        raise ValueError("dt must be positive")


# ---- states and models --------------------------------------------------------------------------------------------
def tenpy_model(spec: ModelSpec, symmetry="U1:Sz"):
    """(TeNPy model, constant) of a finite spec, as the TeNPy backend builds it."""
    from .backends.tenpy_backend import TenpyBackend
    be = TenpyBackend()
    be.check(spec, symmetry)
    return be.build(spec, symmetry)


def start_state(spec: ModelSpec, start, symmetry="U1:Sz", sector=0, model=None):
    """A copy of the TeNPy MPS to start from: ``start`` is a GroundState of the TeNPy backend, a TeNPy MPS, "neel" or a
    list of S^z values (a product state in the sector / spin list asked for)."""
    from tenpy.networks.mps import MPS
    if isinstance(start, GroundState):
        start = start.psi
    if isinstance(start, MPS):
        if start.L != spec.N or not start.finite:
            raise ValueError(f"start MPS has {start.L} sites ({start.bc}); the spec has N = {spec.N} (finite)")
        return start.copy()
    from .backends.tenpy_backend import TenpyBackend
    be = TenpyBackend()
    M = model if model is not None else be.build(spec, symmetry)[0]
    return be._product_state(spec, M, Schedule(chi=[1], init=start), sector)


def _as_complex(psi):
    for i in range(psi.L):
        psi.set_B(i, psi.get_B(i, form=None).astype(np.complex128), form=psi.form[i])
    if hasattr(psi, "dtype"):
        psi.dtype = np.dtype(np.complex128)
    return psi


# ---- TEBD ----------------------------------------------------------------------------------------------------------
def _site_matrix(site, factors):
    m = np.eye(site.dim, dtype=complex)
    for f in factors:
        m = m @ site.get_op(f).to_ndarray()
    return m


def bond_terms(spec: ModelSpec, sites):
    """({(a, b): h_ab} over pairs a < b, {a: h_a} for sites in no pair, constant): the spec's one- and two-site terms as
    matrices in the TeNPy sites' bases (index a d_b + b), each one-site term folded into the shortest pair of its
    site."""
    terms, const = canonical_terms(spec)
    pair, one = {}, {}
    for c, ops in terms:
        loc = merged_site_ops(ops)
        if len(loc) == 1:
            a, fa = loc[0]
            one[a] = one.get(a, 0) + c * _site_matrix(sites[a], fa)
        elif len(loc) == 2:
            (a, fa), (b, fb) = loc
            pair[(a, b)] = pair.get((a, b), 0) + c * np.kron(_site_matrix(sites[a], fa), _site_matrix(sites[b], fb))
        else:
            raise Unsupported(f"tebd: term on {len(loc)} sites {list(ops)}; TEBD gates are two-site: use tdvp")
    single = {}
    order = sorted(pair, key=lambda k: (k[1] - k[0], k))
    for a, h1 in sorted(one.items()):
        p = next((k for k in order if a in k), None)
        if p is None:
            single[a] = h1
            continue
        da, db = sites[p[0]].dim, sites[p[1]].dim
        pair[p] = pair[p] + (np.kron(h1, np.eye(db)) if a == p[0] else np.kron(np.eye(da), h1))
    return pair, single, float(np.real(const))


def layers(pairs):
    """Greedy colouring of pairs into layers of disjoint pairs, shortest range first, then by the left site."""
    todo = sorted(pairs, key=lambda k: (k[1] - k[0], k))
    out = []
    while todo:
        used, layer, rest = set(), [], []
        for a, b in todo:
            if a in used or b in used:
                rest.append((a, b))
            else:
                layer.append((a, b))
                used.update((a, b))
        out.append(layer)
        todo = rest
    return out


def trotter_sequence(n_layers: int, order: int):
    """[(layer, fraction of dt)] of one Trotter step: order 1 = each layer once; order 2 = the symmetric
    half-step sequence; order 4 = Suzuki's U2(p) U2(p) U2(1 - 4p) U2(p) U2(p), p = 1/(4 - 4^(1/3)). Adjacent entries of
    the same layer are merged."""
    if order not in TROTTER_ORDERS:
        raise Unsupported(f"Trotter order {order}; have {TROTTER_ORDERS}")
    if n_layers == 0:
        return []

    def o2(f):
        return ([(l, 0.5 * f) for l in range(n_layers - 1)] + [(n_layers - 1, f)]
                + [(l, 0.5 * f) for l in reversed(range(n_layers - 1))])

    if order == 1:
        seq = [(l, 1.0) for l in range(n_layers)]
    elif order == 2:
        seq = o2(1.0)
    else:
        p = 1.0 / (4.0 - 4.0 ** (1.0 / 3.0))
        seq = [x for f in (p, p, 1.0 - 4.0 * p, p, p) for x in o2(f)]
    out = []
    for l, f in seq:
        if out and out[-1][0] == l:
            out[-1] = (l, out[-1][1] + f)
        else:
            out.append((l, f))
    return out


class _Tebd:
    """TEBD on a TeNPy MPS kept in mixed canonical form: sites left of the centre ``c`` in form 'A', the centre in
    'Th', sites right of it in 'B'. Only isometries and the centre tensor are used (never a stored S of another bond),
    so non-unitary gates keep the form exact. ``canonical()`` returns the MPS to TeNPy's right-canonical form with
    every S correct (for measurements and checkpoints)."""

    def __init__(self, psi, spec, cfg: Evolution, imaginary: bool):
        import tenpy.linalg.np_conserved as npc
        self.npc = npc
        self.psi = psi
        self.L = psi.L
        self.sites = list(psi.sites)
        pair, single, self.const = bond_terms(spec, self.sites)
        self.layers = layers(list(pair))
        self.h = dict(pair)
        if single:
            self.layers.append([(a, None) for a in sorted(single)])
            self.h.update({(a, None): h for a, h in single.items()})
        self.seq = trotter_sequence(len(self.layers), cfg.order)
        self.trunc_par = {"chi_max": int(cfg.chi), "svd_min": float(cfg.cutoff), "trunc_cut": None}
        self.exact = {"chi_max": 10 ** 9, "svd_min": 1e-15, "trunc_cut": None}
        self.imag = imaginary
        self.logn = 0.0
        self.trunc = 0.0
        self._gates = {}
        self._dir = 1
        self.n0 = float(psi.norm)
        psi.norm = 1.0
        if not imaginary:
            _as_complex(psi)
        self.c = 0
        psi.set_B(0, psi.get_B(0, "Th"), form="Th")
        for i in range(1, self.L):          # TeNPy's own conversion (valid for any consistent TeNPy MPS)
            psi.set_B(i, psi.get_B(i, "B"), form="B")
        self.canonical(keep_norm=True)

    # -- gates
    def _gate(self, key, x):
        k = (key, complex(x))
        if k in self._gates:
            return self._gates[k]
        import scipy.linalg
        npc = self.npc
        a, b = key
        U = scipy.linalg.expm(x * self.h[key])
        if b is None:
            leg = self.sites[a].leg
            G = npc.Array.from_ndarray(U, [leg, leg.conj()], labels=["p", "p*"], cutoff=1e-13)
        else:
            la, lb = self.sites[a].leg, self.sites[b].leg
            da, db = self.sites[a].dim, self.sites[b].dim
            G = npc.Array.from_ndarray(U.reshape(da, db, da, db), [la, lb, la.conj(), lb.conj()],
                                       labels=["p0", "p1", "p0*", "p1*"], cutoff=1e-13)
        if not self.imag or np.iscomplexobj(U):
            G = G.astype(np.complex128)
        self._gates[k] = G
        return G

    # -- centre moves (no truncation beyond exact zeros)
    def _svd(self, theta, par):
        from tenpy.linalg.truncation import svd_theta
        return svd_theta(theta, par, inner_labels=["vR", "vL"])

    def _move_right(self):
        psi, c, npc = self.psi, self.c, self.npc
        Th = psi.get_B(c, "Th").combine_legs(["vL", "p"], qconj=+1)
        U, S, V, _, ren = self._svd(Th, self.exact)
        psi.set_B(c, U.split_legs(["(vL.p)"]), form="A")
        psi.set_SR(c, S)
        T = npc.tensordot(V.iscale_axis(S * ren, "vL"), psi.get_B(c + 1, "B"), axes=("vR", "vL"))
        psi.set_B(c + 1, T, form="Th")
        self.c = c + 1

    def _move_left(self):
        psi, c, npc = self.psi, self.c, self.npc
        Th = psi.get_B(c, "Th").combine_legs(["p", "vR"], qconj=-1)
        U, S, V, _, ren = self._svd(Th, self.exact)
        psi.set_B(c, V.split_legs(["(p.vR)"]), form="B")
        psi.set_SL(c, S)
        T = npc.tensordot(psi.get_B(c - 1, "A"), U.iscale_axis(S * ren, "vR"), axes=("vR", "vL"))
        psi.set_B(c - 1, T, form="Th")
        self.c = c - 1

    def _goto(self, lo, hi=None):
        hi = lo if hi is None else hi
        while self.c < lo:
            self._move_right()
        while self.c > hi:
            self._move_left()

    def _theta(self, k):
        """Two-site wavefunction of sites k, k+1 (labels vL p0 p1 vR); the centre is at k or k+1."""
        psi, npc = self.psi, self.npc
        self._goto(k, k + 1)
        if self.c == k:
            L, R = psi.get_B(k, "Th"), psi.get_B(k + 1, "B")
        else:
            L, R = psi.get_B(k, "A"), psi.get_B(k + 1, "Th")
        return npc.tensordot(L.replace_label("p", "p0"), R.replace_label("p", "p1"), axes=("vR", "vL"))

    def _update(self, k, G, toward_right: bool, swap: bool = False):
        """Apply the two-site gate G (or a swap) on sites k, k+1 and split; the centre ends at k+1 (toward_right) or k."""
        psi, npc = self.psi, self.npc
        theta = self._theta(k)
        theta.itranspose(["vL", "p0", "p1", "vR"])
        if swap:
            theta.iset_leg_labels(["vL", "p1", "p0", "vR"])
        else:
            theta = npc.tensordot(G, theta, axes=(["p0*", "p1*"], ["p0", "p1"]))
        theta.itranspose(["vL", "p0", "p1", "vR"])
        theta = theta.combine_legs([["vL", "p0"], ["p1", "vR"]], qconj=[+1, -1])
        U, S, V, err, ren = self._svd(theta, self.trunc_par)
        self.trunc += float(err.eps)
        self.logn += float(np.log(ren))
        A = U.split_legs(["(vL.p0)"]).ireplace_label("p0", "p")
        B = V.split_legs(["(p1.vR)"]).ireplace_label("p1", "p")
        if swap:
            psi.sites[k], psi.sites[k + 1] = psi.sites[k + 1], psi.sites[k]
        psi.set_SR(k, S)
        if toward_right:
            psi.set_B(k, A, form="A")
            psi.set_B(k + 1, B.iscale_axis(S, "vL"), form="Th")
            self.c = k + 1
        else:
            psi.set_B(k, A.iscale_axis(S, "vR"), form="Th")
            psi.set_B(k + 1, B, form="B")
            self.c = k

    def _apply_one(self, a, G):
        npc = self.npc
        self._goto(a)
        T = npc.tensordot(G, self.psi.get_B(a, "Th"), axes=("p*", "p"))
        T.itranspose(["vL", "p", "vR"])
        n = npc.norm(T)
        self.logn += float(np.log(n))
        self.psi.set_B(a, T / n, form="Th")

    def _apply(self, key, G):
        a, b = key
        if b is None:
            return self._apply_one(a, G)
        if b == a + 1:
            return self._update(a, G, toward_right=self._dir > 0)
        self._goto(b - 1, b)
        for k in range(b - 1, a, -1):               # bring site b next to a
            self._update(k, None, toward_right=False, swap=True)
        self._update(a, G, toward_right=True)
        for k in range(a + 1, b):                   # and back
            self._update(k, None, toward_right=True, swap=True)

    def step(self, dt):
        x = -dt if self.imag else -1j * dt
        for l, f in self.seq:
            gates = sorted(self.layers[l], key=lambda k: k[0], reverse=self._dir < 0)
            for key in gates:
                self._apply(key, self._gate(key, x * f))
            self._dir = -self._dir

    def canonical(self, keep_norm=False):
        """Right-canonical form with every S correct and the centre at site 0 (form 'B'); the norm of the centre goes
        into log_norm (``keep_norm``: into n0, for the start state)."""
        npc = self.npc
        self._goto(self.L - 1)
        self._goto(0)
        T = self.psi.get_B(0, "Th")
        n = float(npc.norm(T))
        if keep_norm:
            self.n0 *= n
        else:
            self.logn += float(np.log(n))
        self.psi.set_B(0, T / n, form="Th")

    def state(self):
        """The MPS in TeNPy's canonical form, psi.norm = start norm (real time) or start norm * exp(log_norm)."""
        self.canonical()
        psi = self.psi
        psi.set_B(0, psi.get_B(0, "Th"), form="B")
        psi.norm = self.n0 * (math.exp(self.logn) if self.imag else 1.0)
        return psi

    def resume(self):
        """Back to the evolution form after ``state()``."""
        psi = self.psi
        psi.norm = 1.0
        psi.set_B(0, psi.get_B(0, "B"), form="Th")
        self.c = 0

    @property
    def chi(self):
        return int(max(self.psi.chi)) if self.L > 1 else 1


# ---- TDVP ----------------------------------------------------------------------------------------------------------
def _gse_class():
    from tenpy.algorithms.tdvp import SingleSiteTDVPEngine

    class _GseTDVP(SingleSiteTDVPEngine):
        """One-site TDVP with a global subspace expansion before each step (Yang and White 2020): the Krylov vectors
        H|psi>, ..., H^k|psi> (MPO applied with SVD compression) enlarge every bond without changing the state.
        Replaces TeNPy 1.1.1's prepare_evolve, which raises AttributeError for an MPO expansion."""
        gse_k = 0
        gse_trunc = None
        gse_apply = None

        def prepare_evolve(self, dt):
            if self.gse_k <= 0:
                return
            self.env.clear()
            basis, phi = [], self.psi.copy()
            for _ in range(self.gse_k):
                self.model.H_MPO.apply(phi, {"compression_method": "SVD", "trunc_params": self.gse_apply})
                basis.append(phi.copy())
            self.psi.subspace_expansion(expand_into=basis, trunc_par=self.gse_trunc)

    return _GseTDVP


class _Tdvp:
    def __init__(self, psi, model, cfg: Evolution, imaginary: bool):
        from tenpy.algorithms import tdvp
        self.psi, self.model, self.imag = psi, model, imaginary
        self.n0 = float(psi.norm)
        psi.norm = 1.0
        if not imaginary:
            _as_complex(psi)
        lanczos = dict(cfg.krylov or {})
        opts = {"trunc_params": {"chi_max": int(cfg.chi), "svd_min": float(cfg.cutoff)},
                "lanczos_params": lanczos, "max_trunc_err": None}
        if cfg.nsite == 2:
            self.eng = tdvp.TwoSiteTDVPEngine(psi, model, opts)
        else:
            self.eng = _gse_class()(psi, model, opts)
            self.eng.gse_k = int(cfg.gse)
            self.eng.gse_trunc = {"chi_max": int(cfg.chi), "svd_min": float(cfg.gse_svd_min)}
            self.eng.gse_apply = {"chi_max": int(cfg.chi), "svd_min": float(cfg.cutoff)}
        self.logn = 0.0

    def step(self, dt):
        self.eng.run_evolution(1, -1j * dt if self.imag else dt)
        if self.imag:                     # TeNPy keeps the norm of exp(-tau H)|psi> in psi.norm
            self.logn += float(np.log(self.psi.norm))
            self.psi.norm = 1.0

    @property
    def trunc(self):
        return float(self.eng.trunc_err.eps)

    def state(self):
        self.psi.norm = self.n0 * (math.exp(self.logn) if self.imag else 1.0)
        return self.psi

    def resume(self):
        self.psi.norm = 1.0

    @property
    def chi(self):
        return int(max(self.psi.chi)) if self.psi.L > 1 else 1


def warmup(psi, model, tau, cfg: Evolution, steps=4, frac=0.2):
    """DDMRG_FT_Spin's warm-up for imaginary-time TDVP: ``steps`` steps of size min(frac * dt, tau / steps) by MPO
    application (TeNPy ExpMPOEvolution, W^II, order 2, SVD compression at ``cfg.chi``). Returns (psi, tau done,
    log_norm)."""
    from tenpy.algorithms.mpo_evolution import ExpMPOEvolution
    dw = min(frac * cfg.dt, tau / steps)
    n0 = float(psi.norm)
    psi.norm = 1.0
    eng = ExpMPOEvolution(psi, model, {"compression_method": "SVD", "approximation": "II", "order": 2,
                                       "trunc_params": {"chi_max": int(cfg.chi), "svd_min": float(cfg.cutoff)},
                                       "max_trunc_err": None})
    eng.run_evolution(steps, -1j * dw)
    logn = float(np.log(eng.psi.norm))
    eng.psi.norm = n0
    return eng.psi, steps * dw, logn


# ---- the verb -------------------------------------------------------------------------------------------------------
def _measure(psi, observables, model, const):
    out = {}
    for ob in observables:
        if ob == "Sz":
            out["Sz"] = np.real(psi.expectation_value("Sz")).tolist()
        elif ob == "energy":
            out["energy"] = float(np.real(model.H_MPO.expectation_value(psi))) + const
        elif ob == "entropy":
            out["entropy"] = [float(x) for x in psi.entanglement_entropy()]
        elif ob == "norm":
            out["norm"] = float(psi.norm)
        else:
            raise Unsupported(f"evolve: observable {ob!r} (have Sz, energy, entropy, norm; or pass measure=)")
    return out


def _save(path, data):
    import h5py
    from tenpy.tools import hdf5_io
    tmp = path + ".tmp"
    with h5py.File(tmp, "w") as f:
        hdf5_io.save_to_hdf5(f, data)
    os.replace(tmp, path)


def _load(path):
    import h5py
    from tenpy.tools import hdf5_io
    with h5py.File(path, "r") as f:
        return hdf5_io.load_from_hdf5(f)


def _steps(t0, t1, dt):
    n = int(math.ceil((t1 - t0) / dt - 1e-9))
    return (n, (t1 - t0) / n) if n > 0 else (0, 0.0)


def evolve(spec: ModelSpec, start, times, cfg: Evolution | None = None, backend="tenpy", symmetry="U1:Sz", sector=0,
           imaginary=False, observables=("Sz",), measure: Callable | None = None, resume=False,
           model=None) -> Trajectory:
    """Evolve ``start`` (GroundState, TeNPy MPS, "neel" or a list of S^z values) under the spec's H and measure at each
    of ``times`` (ascending, >= 0; real time t or imaginary time tau). ``observables``: "Sz", "energy", "entropy",
    "norm"; ``measure(psi, t) -> dict`` adds more (psi in canonical form, psi.norm as in Trajectory). ``resume``:
    continue from ``cfg.checkpoint`` (same spec and settings). ``model``: a prebuilt (TeNPy model, constant) of the
    spec (saves a rebuild)."""
    cfg = cfg or Evolution()
    _check(spec, cfg, backend, imaginary)
    times = [float(t) for t in times]
    if any(b < a for a, b in zip(times, times[1:])) or (times and times[0] < 0):
        raise ValueError("times must ascend from >= 0")
    if backend != "tenpy":
        return _evolve_itensors(spec, start, times, cfg, backend, symmetry, observables, measure)
    M, const = model if model is not None else tenpy_model(spec, symmetry)
    records, t_now, steps = [], 0.0, 0
    extra = {"warmup": None}
    ck = cfg.checkpoint
    if resume and ck and os.path.exists(ck):
        data = _load(ck)
        if data["spec_hash"] != spec.hash():
            raise ValueError(f"checkpoint {ck} is of another spec")
        same = {k: v for k, v in cfg.to_dict().items() if k not in ("checkpoint", "checkpoint_every")}
        if {k: data["config"][k] for k in same} != same or bool(data["imaginary"]) != bool(imaginary):
            raise ValueError(f"checkpoint {ck} has other settings: {data['config']}")
        psi, t_now, steps, records = data["psi"], float(data["t"]), int(data["steps"]), list(data["records"])
        logn0, extra = float(data["log_norm"]), dict(data.get("extra", {}))
        trunc0 = float(data["trunc_err"])
        psi.norm = float(data["norm0"])
        extra["resumed_at"] = t_now
    else:
        psi = start_state(spec, start, symmetry, sector, M)
        logn0, trunc0 = 0.0, 0.0
        if imaginary and cfg.method == "tdvp" and cfg.warmup and times and times[-1] > 0:
            w = dict(cfg.warmup)
            psi, tau_w, logn0 = warmup(psi, M, times[-1], cfg, int(w.get("steps", 4)), float(w.get("frac", 0.2)))
            t_now = tau_w
            extra["warmup"] = {"steps": int(w.get("steps", 4)), "tau": tau_w, "log_norm": logn0}
    eng = _Tebd(psi, spec, cfg, imaginary) if cfg.method == "tebd" else _Tdvp(psi, M, cfg, imaginary)
    eng.logn += logn0
    trunc_base = trunc0
    n_meas = len(records)
    wall0 = time.time()
    for T in times:
        if records and T <= records[-1]["t"] + 1e-12:       # measured before the checkpoint
            continue
        if T < t_now - 1e-12:
            raise ValueError(f"time {T} lies before the start {t_now} (warm-up or checkpoint)")
        n, h = _steps(t_now, T, cfg.dt)
        for _ in range(n):
            eng.step(h)
        steps += n
        t_now = T
        st = eng.state()
        rec = {"t": T, "steps": steps, "chi": eng.chi, "trunc_err": trunc_base + eng.trunc, "log_norm": eng.logn,
               "wall_s": time.time() - wall0}
        rec.update(_measure(st, observables, M, const))
        if measure is not None:
            rec.update(measure(st, T))
        records.append(rec)
        n_meas += 1
        if ck and (n_meas % max(int(cfg.checkpoint_every), 1) == 0 or T == times[-1]):
            _save(ck, {"psi": st, "t": T, "steps": steps, "records": records, "log_norm": eng.logn,
                       "trunc_err": trunc_base + eng.trunc, "norm0": eng.n0, "config": cfg.to_dict(),
                       "imaginary": bool(imaginary), "spec_hash": spec.hash(), "extra": extra})
        eng.resume()
    psi = eng.state()
    return Trajectory(records=records, psi=psi, backend="tenpy", method=cfg.method, imaginary=imaginary,
                      const=const, config=cfg.to_dict(), extra=extra)


def _evolve_itensors(spec, start, times, cfg, backend, symmetry, observables, measure):
    from .backends.itensors_backend import ItensorsBackend
    if measure is not None:
        raise Unsupported(f"{backend}: measure= callbacks run on tenpy only (observables: Sz)")
    be = ItensorsBackend("gpu" if backend == "itensors-gpu" else "cpu")
    gs = start if isinstance(start, GroundState) else None
    init = None if gs is not None else start
    if init == "neel":
        from .backends import neel
        init = neel(spec, 0)
    res = be.evolve(spec, times, cfg.dt, cfg.chi, psi=gs, init=init, method="tdvp", nsite=cfg.nsite,
                    cutoff=cfg.cutoff, symmetry=symmetry or "none", observables=tuple(observables))
    records = []
    for k, t in enumerate(res["t"]):
        rec = {"t": float(t), "chi": int(res["chi"][k]), "norm": float(res["norm"][k]), "wall_s": float(res["wall_s"][k])}
        for ob in observables:
            rec[ob] = np.asarray(res[ob][k]).tolist()
        records.append(rec)
    return Trajectory(records=records, psi=None, backend=backend, method="tdvp", imaginary=False, const=0.0,
                      config=cfg.to_dict(), extra={"itensors": True})


def certify(spec: ModelSpec, start, times, cfg: Evolution, keys=("Sz",), tol=None, **kw) -> dict:
    """Run ``cfg`` and its declared partner (``cfg.partner``: chi times ``chi``, dt times ``dt``; default chi x2, dt
    x1/2) on the same start and times. Returns {"main", "partner" (Trajectories), "max_diff": {key: largest |diff| over
    times and entries}, "diff": {key: per-time largest |diff|}, "certified_until": {key: last time up to which every
    earlier diff <= tol} (when tol is given)}."""
    p = dict(cfg.partner or {"chi": 2, "dt": 0.5})
    cfg2 = Evolution(**{**cfg.to_dict(), "chi": int(round(cfg.chi * p.get("chi", 2))),
                        "dt": cfg.dt * p.get("dt", 0.5), "checkpoint": None, "partner": None})
    main = evolve(spec, start, times, cfg, **kw)
    partner = evolve(spec, start, times, cfg2, **kw)
    out = {"main": main, "partner": partner, "max_diff": {}, "diff": {}, "partner_config": cfg2.to_dict()}
    for key in keys:
        d = np.array([np.max(np.abs(np.asarray(a[key]) - np.asarray(b[key])))
                      for a, b in zip(main.records, partner.records)])
        out["diff"][key] = d.tolist()
        out["max_diff"][key] = float(d.max()) if len(d) else 0.0
        if tol is not None:
            bad = np.nonzero(d > tol)[0]
            ts = main.t
            out.setdefault("certified_until", {})[key] = float(ts[bad[0] - 1]) if len(bad) and bad[0] > 0 else \
                (None if len(bad) else float(ts[-1]))
    return out
