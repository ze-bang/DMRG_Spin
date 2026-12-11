"""TeNPy backend: two-site DMRG on finite and infinite MPS (iDMRG), U(1) or no symmetry, any spin S (1/2 to 20,
also one S per site: mixed spins), any-range many-body terms.

Threads. TeNPy threads through BLAS: the run holds BLAS at the resolved thread count and restores it after. TeNPy
works on many small charge blocks, so its BLAS calls gain little from threads: on a 48-site cylinder at chi 1024 a
sweep took 1.6 x less time on 4 threads than on 1, and more time on 8 or 16 than on 4 (up to 5 x more with a
multithreaded BLIS-family BLAS). The automatic count (``threads=None``) is therefore at most ``AUTO_MAX_THREADS``;
an explicit ``threads`` is used as given. TeNPy runs ``max_sweeps + 1`` sweeps; the backend passes n - 1 so a
schedule of n sweeps runs n.

Mixer trap. TeNPy's ``chi_list`` option re-activates the mixer at each of its entries unless
``chi_list_reactivates_mixer`` is False (TeNPy's default is True). The backend passes the schedule's chi as a
``chi_list`` entry for every sweep, so with TeNPy's default the mixer would be re-activated at every sweep and never
switch off, whatever ``Schedule.mixer_sweeps`` says: the subspace expansion keeps enlarging and truncating every
bond, which leaves energies above the converged value at a given chi (an 18-site kagome cylinder at chi 512, where the
state is exact at bond dimension 386: 9e-9 high, discarded weight 5e-8 per sweep; 1e-14 without the mixer) and
inflates the recorded discarded weights. The backend passes ``chi_list_reactivates_mixer=False``: the mixer runs for
the first ``mixer_sweeps`` sweeps, as the schedule says (``extra["mixer_on_at_end"]`` records the state at the end).
Versions of this code before 0.1.0 did not, and their TeNPy energies at a given chi sit above the converged value.

Short chains. TeNPy's two-site DMRG asserts that a finite chain has more than 2 sites, and iDMRG that the unit cell has
at least 2. A finite chain of 1 or 2 sites (``EXACT_MAX_N``) is one two-site block, so a single two-site update is the
whole problem: ``ground_state`` and ``excited`` solve it exactly instead (dense diagonalization of the model's MPO, in
the S^z sector of the start state DMRG would use, the whole space without symmetry; no truncation, since the bond
dimension is at most 2S + 1; ``extra["exact"]`` says so). An infinite spec with a 1-site unit cell is refused by
``check`` (double the cell). Earlier versions raised TeNPy's AssertionError in both cases.

Excited-state trap. TeNPy's ``orthogonal_to`` keeps a state orthogonal to the earlier ones by projecting, at each local
update, out of the local space V of the two optimised sites the projection of each earlier state onto V, normalised
(``_wrap_ortho_eff_H``; TeNPy's Gram-Schmidt drops it only below norm 1e-14). Where an earlier state has no weight
in V (it happens once the mixer is off and the bond bases have shrunk to the state's own: on the 3 x 4 periodic
ring-exchange cluster, the second S^z = 0 level, at the two-site positions next to each end of the chain), that
projection is rounding noise of norm 1e-13 to 3e-11, and normalising it gives a random direction of V, which the
update must then avoid: it removes part of the state being sought, the energy rises by up to 3e-4 at such an update and
falls back at the next interior one, and the run ends 1e-5 to 3e-4 above the level, by a different amount each run,
with the MPS out of canonical form by about 1e-3. With the mixer on the bases stay wide and the projection is of
order 1, which is why the first sweeps reach the level. The backend's engine for excited states (``_dmrg_engine``)
drops a projection whose norm (after projecting out the ones kept before it) is below ``ORTHO_DROP_TOL``: the state
is then within that norm of orthogonal to the earlier state whatever the update does, and its energy cannot fall
below the sought level by more than ``ORTHO_DROP_TOL**2`` times the gap to it (the variational bound).
``extra["ortho_dropped"]`` counts the local updates of a run at which a projection was dropped. Versions of this
code before the fix used TeNPy's engine as it is."""
from __future__ import annotations

import logging
import warnings

import numpy as np

from ..infinite import drop_null_schmidt
from ..model import ModelSpec, canonical_terms, merged_site_ops, sector_states
from . import GroundState, Schedule, Unsupported, neel, resolve_threads
from ._threads import blas_threads

CAPS = {"ground_state": {"U1:Sz", "none"}, "S": "any S = 1/2 .. 20, one per site (mixed spins allowed)",
        "measure": {"Sz", "SzSz", "string"}, "bc": {"finite", "infinite"}}
AUTO_MAX_THREADS = 4      # the automatic thread count's ceiling (module docstring); threads=n overrides it
EXACT_MAX_N = 2           # finite chains up to this length are solved exactly (module docstring, "Short chains")
ORTHO_DROP_TOL = 1e-6     # excited states: smallest local projection of an earlier state kept (module docstring)
_ENGINES = {}


def _dmrg_engine(orthogonal: bool):
    """TeNPy's TwoSiteDMRGEngine; with ``orthogonal`` (excited states) a subclass that drops local projections of
    the earlier states below ``ORTHO_DROP_TOL`` (module docstring, "Excited-state trap")."""
    from tenpy.algorithms import dmrg
    if not orthogonal:
        return dmrg.TwoSiteDMRGEngine
    if "ortho" not in _ENGINES:
        from tenpy.linalg import np_conserved as npc
        from tenpy.linalg.krylov_based import gram_schmidt
        from tenpy.linalg.sparse import OrthogonalNpcLinearOperator

        class OrthoDropDMRGEngine(dmrg.TwoSiteDMRGEngine):
            ortho_dropped = 0      # local updates at which a projection was dropped

            def _wrap_ortho_eff_H(self):
                # TeNPy 1.1.1's method, with Gram-Schmidt at rcond = ORTHO_DROP_TOL instead of its 1e-14
                n, i0 = self.eff_H.length, self.i0
                vecs = []
                for o_env in self.ortho_to_envs:          # environments <psi|ortho>
                    th = o_env.ket.get_theta(i0, n=n)
                    th = npc.tensordot(o_env.get_LP(i0, store=True), th, axes=("vR", "vL"))
                    th = npc.tensordot(th, o_env.get_RP(i0 + n - 1, store=True), axes=("vR", "vL"))
                    th.ireplace_labels(["vR*", "vL*"], ["vL", "vR"])
                    if self.eff_H.combine:
                        th = self.eff_H.combine_theta(th)
                    th.itranspose(self.eff_H.acts_on)
                    vecs.append(th)
                kept = gram_schmidt(vecs, rcond=ORTHO_DROP_TOL)
                if len(kept) < len(vecs):
                    self.ortho_dropped += 1
                if kept:
                    self.eff_H = OrthogonalNpcLinearOperator(self.eff_H, kept)

        _ENGINES["ortho"] = OrthoDropDMRGEngine
    return _ENGINES["ortho"]


def _site(S, conserve):
    from tenpy.networks.site import SpinHalfSite, SpinSite
    return SpinHalfSite(conserve) if S == 0.5 else SpinSite(S, conserve)


def _sites(spec, conserve):
    """One TeNPy site per MPS index of the spec (of its unit cell when infinite): with one S for every site the same
    object N times, with mixed S one object per distinct S."""
    if not spec.mixed_S:
        return [_site(spec.S, conserve)] * spec.N
    by = {S: _site(S, conserve) for S in sorted(set(spec.S_list))}
    return [by[S] for S in spec.S_list]


def _add_by_mps_index(model, named, real):
    """Add named terms to a TeNPy CouplingModel by MPS index (sites ascending; beyond N for infinite MPS)."""
    for c, loc in named:
        c = float(np.real(c)) if real else complex(c)
        ops, ss = [o for o, _ in loc], [s for _, s in loc]
        if len(loc) == 1:
            model.add_onsite_term(c, ss[0], ops[0])
        elif len(loc) == 2:
            model.add_coupling_term(c, ss[0], ss[1], ops[0], ops[1])
        else:
            model.add_multi_coupling_term(c, ss, ops, ["Id"] * (len(loc) - 1))


class TenpyBackend:
    name = "tenpy"
    caps = CAPS

    @property
    def version(self):
        import tenpy
        return "tenpy " + tenpy.__version__

    def check(self, spec: ModelSpec, symmetry):
        if (symmetry or "none") not in CAPS["ground_state"]:
            raise Unsupported(f"tenpy: symmetry {symmetry!r} not supported (SU2 runs on block2)")
        spec.validate()          # any half-integer S, one per site or one for all
        if spec.infinite and spec.N < 2:
            raise Unsupported(f"tenpy: iDMRG needs a unit cell of 2 or more sites (TeNPy's two-site update spans two "
                              f"sites of the cell); this spec's cell has {spec.N}: double it (a lattice-form file: "
                              f"cluster L = [2])")

    def check_excited(self, spec: ModelSpec, symmetry):
        """The refusals of ``excited`` (the run's own first step; ``run.check_excited``): those of ``check``, and
        infinite MPS (excited states there: ``excitations.excitations``, the plane-wave ansatz)."""
        self.check(spec, symmetry)
        if spec.infinite:
            raise Unsupported("tenpy: excited states on finite MPS only")

    @staticmethod
    def _named_terms(spec, site):
        """Canonical terms as [(c, [(opname, site), ...])], several factors on one site merged into one named
        operator added to the TeNPy site (``site``: one Site, or a list of them per MPS index of the unit cell);
        and the constant."""
        terms, const = canonical_terms(spec)
        named = []
        for c, ops in terms:
            loc = []
            for s, fac in merged_site_ops(ops):
                if len(fac) == 1:
                    loc.append((fac[0], s))
                    continue
                name = "_".join(fac)
                site_s = site[s % spec.N] if isinstance(site, list) else site
                if name not in site_s.opnames:
                    m = np.eye(site_s.dim)
                    for f in fac:
                        m = m @ site_s.get_op(f).to_ndarray()
                    site_s.add_op(name, m)
                loc.append((name, s))
            named.append((c, loc))
        return named, const

    def build(self, spec: ModelSpec, symmetry, shift=0.0):
        """(model, constant). Products of several factors on one site become one named local operator. Infinite
        specs: (model, constant per site). ``shift`` (finite only): add shift * identity to the MPO (spread over the
        sites), so that every energy the engine sees is lower by ``shift``; the constant returned does not include
        it."""
        if spec.infinite:
            if shift:
                raise Unsupported("tenpy: shift is for finite MPS only")
            return self._build_infinite(spec, symmetry)
        if spec.mixed_S:
            return self._build_sites(spec, symmetry, shift)
        from tenpy.models.lattice import Chain
        from tenpy.models.model import CouplingMPOModel
        conserve = "Sz" if symmetry == "U1:Sz" else None
        site = _site(spec.S, conserve)
        named, const = self._named_terms(spec, site)
        real = all(abs(np.imag(c)) < 1e-15 for c, _ in named)
        N = spec.N

        class _M(CouplingMPOModel):
            def init_sites(self, p):
                return site

            def init_lattice(self, p):
                return Chain(N, site, bc="open", bc_MPS="finite")

            def init_terms(self, p):
                for c, loc in named:
                    c = float(np.real(c)) if real else c
                    if len(loc) == 1:
                        self.add_onsite_term(c, loc[0][1], loc[0][0])
                    else:
                        self.add_local_term(c, [(o, [s, 0]) for o, s in loc])
                if shift:
                    for i in range(N):
                        self.add_onsite_term(float(shift) / N, i, "Id")

        return _M({}), float(np.real(const))     # the site is built above; the model takes no options

    def _build_sites(self, spec: ModelSpec, symmetry, shift=0.0):
        """Finite MPS with one S per site: a TeNPy TrivialLattice of the N sites, terms by MPS index."""
        from tenpy.models.lattice import TrivialLattice
        from tenpy.models.model import CouplingModel, MPOModel
        conserve = "Sz" if symmetry == "U1:Sz" else None
        sites = _sites(spec, conserve)
        named, const = self._named_terms(spec, sites)
        real = all(abs(np.imag(c)) < 1e-15 for c, _ in named)
        lat = TrivialLattice(sites, bc_MPS="finite", bc="open")
        N = spec.N

        class _MS(CouplingModel, MPOModel):
            def __init__(self):
                CouplingModel.__init__(self, lat)
                _add_by_mps_index(self, named, real)
                if shift:
                    for i in range(N):
                        self.add_onsite_term(float(shift) / N, i, "Id")
                MPOModel.__init__(self, lat, self.calc_H_MPO())

        return _MS(), float(np.real(const))

    def _build_infinite(self, spec: ModelSpec, symmetry):
        """Infinite MPS: a periodic chain of spec.N sites (the unit cell); terms by MPS index, sites >= N reaching
        into later cells (``add_coupling_term`` / ``add_multi_coupling_term``). Mixed S: a TrivialLattice of the
        unit cell's sites."""
        from tenpy.models.lattice import Chain, TrivialLattice
        from tenpy.models.model import CouplingModel, MPOModel
        conserve = "Sz" if symmetry == "U1:Sz" else None
        if spec.mixed_S:
            site = _sites(spec, conserve)
            named, const = self._named_terms(spec, site)
            lat = TrivialLattice(site, bc="periodic", bc_MPS="infinite")
        else:
            site = _site(spec.S, conserve)
            named, const = self._named_terms(spec, site)
            lat = Chain(spec.N, site, bc="periodic", bc_MPS="infinite")
        real = all(abs(np.imag(c)) < 1e-15 for c, _ in named)

        class _MI(CouplingModel, MPOModel):
            def __init__(self):
                CouplingModel.__init__(self, lat)
                for c, loc in named:
                    c = float(np.real(c)) if real else complex(c)
                    ops, ss = [o for o, _ in loc], [s for _, s in loc]
                    if len(loc) == 1:
                        self.add_onsite_term(c, ss[0], ops[0])
                    elif len(loc) == 2:
                        self.add_coupling_term(c, ss[0], ss[1], ops[0], ops[1])
                    else:
                        self.add_multi_coupling_term(c, ss, ops, ["Id"] * (len(loc) - 1))
                MPOModel.__init__(self, lat, self.calc_H_MPO())

        return _MI(), float(np.real(const)) / spec.N

    @staticmethod
    def _start_sz(spec, schedule, sector):
        """The S^z value of each site in the start state of ``schedule.init`` (a list, "neel" or "random") for
        ``sector``; its 2 S^z_total is the sector a U(1) run stays in."""
        if isinstance(schedule.init, (list, tuple)):
            sz = [float(z) for z in schedule.init]
            if len(sz) != spec.N:
                raise ValueError(f"init has {len(sz)} S^z values for {spec.N} sites")
        elif schedule.init == "neel":
            sz = neel(spec, sector)
        elif schedule.init == "random":     # the Neel S^z values in a random order (seeded by schedule.seed)
            sz = list(neel(spec, sector))
            if not spec.mixed_S:
                np.random.default_rng(schedule.seed).shuffle(sz)
            else:                           # mixed S: shuffled among the sites of each S
                rng = np.random.default_rng(schedule.seed)
                for S in sorted(set(spec.S_list)):
                    pos = [i for i, x in enumerate(spec.S_list) if x == S]
                    vals = [sz[i] for i in pos]
                    rng.shuffle(vals)
                    for i, v in zip(pos, vals):
                        sz[i] = v
        else:
            raise Unsupported(f"tenpy: init must be 'neel', 'random' or a list of S^z values, not {schedule.init!r}")
        return sz

    def _product_state(self, spec, M, schedule, sector):
        from tenpy.networks.mps import MPS
        msites = M.lat.mps_sites()
        szds = [np.real(np.diag(st.get_op("Sz").to_ndarray())) for st in msites]
        sz = self._start_sz(spec, schedule, sector)
        idx = [int(np.argmin(abs(szd - z))) for szd, z in zip(szds, sz)]
        if max(abs(szd[k] - z) for szd, k, z in zip(szds, idx, sz)) > 1e-12:
            bad = next(i for i, (szd, k, z) in enumerate(zip(szds, idx, sz)) if abs(szd[k] - z) > 1e-12)
            raise ValueError(f"init: S^z value {sz[bad]} of site {bad} not in {sorted(szds[bad])}")
        # permute=False: idx counts states in each site's own (charge-sorted) basis, the basis szd was read in.
        # TeNPy's default (permute=True) reads integer states in the unsorted basis; on a U(1) spin-1/2 site the two
        # orders are reversed, so a U(1) spin-1/2 start would be spin-flipped (sector s run as -s; equal energies
        # unless a term is odd under the flip, e.g. a field along z). Regression tests in tests/test_sg.py.
        with warnings.catch_warnings():   # TeNPy 1.1 notes a future unit_cell_width argument; its default is right here
            warnings.filterwarnings("ignore", message="unit_cell_width is a new argument")
            return MPS.from_product_state(M.lat.mps_sites(), idx, bc="infinite" if spec.infinite else "finite",
                                          permute=False)

    def ground_state(self, spec: ModelSpec, schedule: Schedule, symmetry="U1:Sz", sector=0, threads=None, psi0=None,
                     keep_state=False):
        """``psi0``: start from a copy of this MPS (of the same spec size and symmetry) instead of ``schedule.init``:
        on a finite MPS a warm start (e.g. from a neighbouring point of a scan; the schedule's first chi truncates
        it), on an infinite MPS e.g. to continue a converged state at a larger chi. ``keep_state`` is accepted for the
        common backend interface: TeNPy always returns its MPS as ``gs.psi``. A finite chain of 1 or 2 sites is solved
        exactly (``_exact_states``; module docstring, "Short chains")."""
        if spec.infinite:
            return self._ground_state_infinite(spec, schedule, symmetry, sector, psi0, threads=threads)
        return self._ground_state_finite(spec, schedule, symmetry, sector, psi0=psi0, threads=threads)

    def excited(self, spec: ModelSpec, schedule: Schedule, symmetry="U1:Sz", sector=0, n_states=2, threads=None,
                weight=None):
        """The ``n_states`` lowest states of the sector, one after the other: state k is found by DMRG in the
        orthogonal complement of the states j < k (TeNPy ``orthogonal_to``: exact projection, no weight; ``weight``
        is ignored), each on the full schedule. TeNPy needs the target energies negative for this projection to hold
        (its issue 329), so states k >= 1 run on H + shift with shift = -(max(E_0, 0) + 2 |E_0| + 1); the energies
        returned are of H. Local projections of the earlier states that are only rounding noise are dropped (module
        docstring, "Excited-state trap"; ``extra["ortho_dropped"]`` counts the updates where that happened). Returns a
        list of GroundState; ``extra["overlaps"]`` holds |<psi_j|psi_k>| for j < k. A sector with fewer than
        ``n_states`` states (the S^z sector of the start state, ``_start_sz``; the whole space without symmetry)
        returns all of them, and each state's ``extra["sector_states"]`` gives their number (DMRG would otherwise
        return the last state again with a meaningless energy)."""
        self.check_excited(spec, symmetry)
        if spec.N <= EXACT_MAX_N:      # one two-site block: exact (module docstring, "Short chains")
            return self._exact_states(spec, schedule, symmetry, sector, n_states, threads)
        twoSz = int(round(2 * sum(self._start_sz(spec, schedule, sector)))) if symmetry == "U1:Sz" else None
        n_sector = sector_states(spec.S_list, twoSz)
        n = min(n_states, n_sector)
        out = [self._ground_state_finite(spec, schedule, symmetry, sector, threads=threads)]
        out[0].extra.update(state=0, overlaps=[])
        E0 = out[0].energy
        shift = -(max(E0, 0.0) + 2 * abs(E0) + 1.0)
        for k in range(1, n):
            g = self._ground_state_finite(spec, schedule, symmetry, sector, orthogonal_to=[o.psi for o in out],
                                          shift=shift, threads=threads)
            g.extra.update(state=k, shift=shift, overlaps=[abs(complex(o.psi.overlap(g.psi))) for o in out])
            out.append(g)
        if n < n_states:
            for g in out:
                g.extra["sector_states"] = n_sector
        return out

    def _ground_state_finite(self, spec: ModelSpec, schedule: Schedule, symmetry, sector, psi0=None,
                             orthogonal_to=None, shift=0.0, threads=None):
        logging.getLogger("tenpy").setLevel(logging.WARNING)
        self.check(spec, symmetry)
        if spec.N <= EXACT_MAX_N and not orthogonal_to:    # one two-site block: exact ("Short chains")
            return self._exact_states(spec, schedule, symmetry, sector, 1, threads)[0]
        np.random.seed(schedule.seed)
        M, const = self.build(spec, symmetry, shift=shift)
        if psi0 is not None:
            if psi0.L != spec.N or not psi0.finite:
                raise ValueError("psi0 must be a finite MPS with the spec's N sites")
            psi = psi0.copy()
        else:
            psi = self._product_state(spec, M, schedule, sector)
        n = len(schedule.chi)   # TeNPy stops once sweeps > max_sweeps, so max_sweeps = n - 1 gives n sweeps
        params = {"trunc_params": {"chi_max": max(schedule.chi), "svd_min": schedule.cutoff},
                  "chi_list": {i: c for i, c in enumerate(schedule.chi)},
                  "mixer": bool(schedule.mixer_sweeps) or None,
                  "mixer_params": {"amplitude": schedule.mixer, "decay": 1.0,
                                   "disable_after": max(schedule.mixer_sweeps, 1)},
                  "max_sweeps": n - 1, "min_sweeps": n - 1, "max_E_err": 0.0, "max_S_err": 0.0,
                  "lanczos_params": {"E_tol": schedule.solver_tol},
                  # TeNPy re-activates the mixer at every chi_list entry by default, and chi_list has one per sweep:
                  # the mixer would never switch off (see the module docstring)
                  "chi_list_reactivates_mixer": False}
        if schedule.stop_after_s:
            params["max_hours"] = schedule.stop_after_s / 3600
        nthreads = resolve_threads(threads, auto_max=AUTO_MAX_THREADS)
        with blas_threads(nthreads) as blas:
            eng = _dmrg_engine(bool(orthogonal_to))(psi, M, params,
                                                    orthogonal_to=list(orthogonal_to) if orthogonal_to else None)
            E, psi = eng.run()
        st = eng.sweep_stats
        t = st["time"]
        sweeps = [{"sweep": k + 1, "energy": float(st["E"][k]) + const - shift,
                   "max_discarded_weight": float(st["max_trunc_err"][k]), "chi": int(st["max_chi"][k]),
                   "wall_s": float(t[k] - (t[k - 1] if k else 0.0))} for k in range(len(t))]
        return GroundState(energy=float(E) + const - shift, sweeps=sweeps, backend=self.name,
                           backend_version=self.version, symmetry=symmetry or "none", sector=sector,
                           wall_s=float(t[-1]), psi=psi,
                           extra={"stopped_early": len(sweeps) < n, "mpo_bond_dim": int(max(M.H_MPO.chi)),
                                  "schedule": schedule.to_dict(), "mixer_on_at_end": eng.mixer is not None,
                                  "threads": nthreads, "blas_threads": blas,
                                  **({"ortho_dropped": int(eng.ortho_dropped)} if orthogonal_to else {})})

    @staticmethod
    def _dense_H(M):
        """H of a finite TeNPy model of a few sites as a dense matrix on the product of its sites' bases (each site in
        its own basis order, site 0 the slowest index), contracted from the model's MPO."""
        mpo = M.H_MPO
        T = None
        for i in range(mpo.L):
            W = mpo.get_W(i).copy()
            W.itranspose(["wL", "wR", "p", "p*"])
            W = W.to_ndarray()
            if T is None:
                T = W[mpo.get_IdL(0)]                                 # (wR, row, col)
            else:
                T = np.einsum("wab,wvcd->vacbd", T, W)
                T = T.reshape(T.shape[0], T.shape[1] * T.shape[2], T.shape[3] * T.shape[4])
        H = T[mpo.get_IdR(mpo.L - 1)]
        if mpo.explicit_plus_hc:
            H = H + H.conj().T
        return H

    def _exact_states(self, spec: ModelSpec, schedule: Schedule, symmetry, sector, n_states=1, threads=None):
        """The ``n_states`` lowest states of a finite chain of N <= EXACT_MAX_N sites, by dense exact diagonalization of
        the model's MPO (``_dense_H``), as a list of GroundState with TeNPy MPS. U1:Sz: the S^z sector of the start
        state the DMRG path would use (``schedule.init``, ``sector``); no symmetry: the whole space. No truncation (the
        bond dimension is at most 2S + 1); ``schedule`` gives the start state only, and a warm start is not used.
        ``extra["overlaps"]`` holds |<psi_j|psi_k>| for j < k, as in ``excited``; a sector with fewer than ``n_states``
        states returns all of them, with ``extra["sector_states"]``, as ``excited``. (TeNPy's ExactDiag is not used: it
        leaves an MPO leg open on a single site, and MPS.from_full needs 2 sites.)"""
        import time
        import tenpy.linalg.np_conserved as npc
        from tenpy.networks.mps import MPS
        t0 = time.time()
        M, const = self.build(spec, symmetry)
        sites = M.lat.mps_sites()
        start = self._product_state(spec, M, schedule, sector)      # the DMRG path's start: its sector and checks
        nthreads = resolve_threads(threads, auto_max=AUTO_MAX_THREADS)
        with blas_threads(nthreads) as blas:
            H = self._dense_H(M)
            sz = np.zeros(1)
            for st in sites:
                sz = (sz[:, None] + np.real(np.diag(st.get_op("Sz").to_ndarray()))[None, :]).ravel()
            twoSz = int(round(2 * float(np.sum(np.real(start.expectation_value("Sz"))))))
            idx = np.nonzero(np.rint(2 * sz).astype(int) == twoSz)[0] if symmetry == "U1:Sz" else np.arange(len(sz))
            E, V = np.linalg.eigh(H[np.ix_(idx, idx)])
        capped = n_states > len(E)             # a sector with fewer states: all of them (as ``excited``)
        n_states = min(n_states, len(E))
        qtotal = start.get_total_charge(only_physical_legs=True) if symmetry == "U1:Sz" else None
        exact = (f"exact diagonalization of the MPO: a chain of {spec.N} site(s) is one two-site block, which "
                 f"TeNPy's two-site DMRG does not sweep")
        out = []
        for k in range(n_states):
            v = np.zeros(len(sz), dtype=V.dtype)
            v[idx] = V[:, k]
            with warnings.catch_warnings():   # TeNPy 1.1 notes a future unit_cell_width argument (as _product_state)
                warnings.filterwarnings("ignore", message="unit_cell_width is a new argument")
                if spec.N == 1:
                    psi = MPS.from_product_state(sites, [v], bc="finite", dtype=v.dtype, permute=False)
                else:
                    arr = npc.Array.from_ndarray(v.reshape([st.dim for st in sites]), [st.leg for st in sites],
                                                 dtype=v.dtype, qtotal=qtotal,
                                                 labels=[f"p{i}" for i in range(spec.N)])
                    psi = MPS.from_full(sites, arr, form="B", normalize=True, bc="finite")
            dt = time.time() - t0
            energy = float(E[k]) + const
            out.append(GroundState(
                energy=energy, sweeps=[{"sweep": 1, "energy": energy, "max_discarded_weight": 0.0,
                                        "chi": int(max(psi.chi, default=1)), "wall_s": dt}],
                backend=self.name, backend_version=self.version, symmetry=symmetry or "none", sector=sector,
                wall_s=dt, psi=psi,
                extra={"exact": exact, "sector_twoSz": twoSz if symmetry == "U1:Sz" else None,
                       "stopped_early": False, "mpo_bond_dim": int(max(M.H_MPO.chi, default=1)),
                       "schedule": schedule.to_dict(),
                       "mixer_on_at_end": False, "threads": nthreads, "blas_threads": blas, "state": k,
                       "overlaps": [abs(complex(o.psi.overlap(psi))) for o in out],
                       **({"sector_states": len(E)} if capped else {})}))
        return out

    def _ground_state_infinite(self, spec: ModelSpec, schedule: Schedule, symmetry, sector, psi0=None,
                               threads=None):
        """iDMRG (TeNPy TwoSiteDMRGEngine on an infinite MPS). Energy per site; one record per convergence check
        (every ``check_every`` sweeps). Schmidt states below the run's svd_min that TeNPy leaves in the state are
        dropped at the end and canonical form restored (``extra["null_schmidt"]``: how many, at which cutoff)."""
        from tenpy.algorithms import dmrg
        logging.getLogger("tenpy").setLevel(logging.WARNING)
        self.check(spec, symmetry)
        np.random.seed(schedule.seed)
        M, const_site = self.build(spec, symmetry)
        if psi0 is not None:
            if psi0.L != spec.N or psi0.finite:
                raise ValueError("psi0 must be an infinite MPS with the spec's unit cell")
            psi = psi0.copy()
        else:
            psi = self._product_state(spec, M, schedule, sector)
        n = len(schedule.chi)
        if schedule.raw_options is not None:
            params = dict(schedule.raw_options)
        else:
            converge = schedule.E_tol > 0 or schedule.S_tol > 0
            ramp_end = max((k for k in range(n) if schedule.chi[k] != schedule.chi[-1]), default=-1) + 1
            params = {"trunc_params": {"chi_max": max(schedule.chi), "svd_min": schedule.cutoff},
                      "chi_list": {i: c for i, c in enumerate(schedule.chi)},
                      "mixer": bool(schedule.mixer_sweeps) or None,
                      "mixer_params": {"amplitude": schedule.mixer, "decay": 1.0,
                                       "disable_after": max(schedule.mixer_sweeps, 1)},
                      "max_sweeps": n - 1, "min_sweeps": max(ramp_end, 1) if converge else n - 1,
                      "max_E_err": schedule.E_tol if converge else 0.0,
                      "max_S_err": (schedule.S_tol or np.inf) if converge else 0.0,
                      "lanczos_params": {"E_tol": schedule.solver_tol},
                      # TeNPy >= 1.1 raises at the end of run() when the last sweep (or the clean-up sweeps of a
                      # state left far from canonical form) discarded more than 1e-4, losing the state of a long
                      # run; the discarded weights and norm errors are in the per-check records instead
                      "max_trunc_err": None,
                      # else every chi_list entry (one per sweep) re-activates the mixer: it never switches off
                      "chi_list_reactivates_mixer": False}
            if schedule.E_tol == 0 and converge:
                params["max_E_err"] = np.inf
            if schedule.degeneracy_tol is not None:
                params["trunc_params"]["degeneracy_tol"] = float(schedule.degeneracy_tol)
            if schedule.check_every:
                params["N_sweeps_check"] = int(schedule.check_every)
            if schedule.stop_after_s:
                params["max_hours"] = schedule.stop_after_s / 3600
        nthreads = resolve_threads(threads, auto_max=AUTO_MAX_THREADS)
        with blas_threads(nthreads) as blas:
            eng = dmrg.TwoSiteDMRGEngine(psi, M, params)
            E, psi = eng.run()
        # TeNPy can return Schmidt states far below svd_min (left by the mixer), on which the B tensors are arbitrary:
        # every transfer-matrix quantity is then garbage (infinite.drop_null_schmidt). Drop them, as the run's own
        # truncation would have (TeNPy's svd_min default 1e-14 when the options leave it unset).
        svd_min = dict(params.get("trunc_params") or {}).get("svd_min")
        null = {"dropped": 0, "cutoff": float(svd_min if svd_min else 1e-14)}
        try:
            null["dropped"] = drop_null_schmidt(psi, null["cutoff"])
        except ValueError as err:    # e.g. a degenerate transfer matrix (a non-injective state): returned as is
            null["error"] = repr(err)
        st = eng.sweep_stats
        t = st["time"]
        sweeps = [{"sweep": int(st["sweep"][k]), "energy": float(np.real(st["E"][k])) + const_site,
                   "max_discarded_weight": float(st["max_trunc_err"][k]), "chi": int(st["max_chi"][k]),
                   "wall_s": float(t[k] - (t[k - 1] if k else 0.0)), "entropy": float(st["S"][k]),
                   "delta_E": float(np.real(st["Delta_E"][k])), "norm_err": float(st["norm_err"][k])}
                  for k in range(len(t))]
        upd = eng.update_stats
        return GroundState(energy=float(np.real(E)) + const_site, sweeps=sweeps, backend=self.name,
                           backend_version=self.version, symmetry=symmetry or "none", sector=sector,
                           wall_s=float(t[-1]) if len(t) else 0.0, psi=psi,
                           extra={"bc": "infinite", "energy_unit": "per site", "n_sweeps": int(eng.sweeps),
                                  "stopped_early": bool(eng.shelve), "mpo_bond_dim": int(max(M.H_MPO.chi)),
                                  "mpo_chi": [int(c) for c in M.H_MPO.chi], "chi": [int(c) for c in psi.chi],
                                  "entropy": [float(x) for x in psi.entanglement_entropy()],
                                  "n_lanczos_mean": float(np.mean(upd["N_lanczos"])) if upd["N_lanczos"] else None,
                                  "null_schmidt": null, "schedule": schedule.to_dict(),
                                  "mixer_on_at_end": eng.mixer is not None, "threads": nthreads,
                                  "blas_threads": blas})

    def measure(self, gs: GroundState, observables):
        psi = gs.psi
        out = {}
        for ob in observables:
            if ob == "Sz":
                out["Sz"] = np.real(psi.expectation_value("Sz"))
            elif ob == "SzSz":
                out["SzSz"] = np.real(psi.correlation_function("Sz", "Sz"))
            elif ob == "string":   # <Sz_i exp(i pi sum_{i<k<j} Sz_k) Sz_j>
                for site in {id(x): x for x in psi.sites}.values():
                    if "Pi" not in site.opnames:
                        site.add_op("Pi", np.diag(np.exp(1j * np.pi * np.diag(site.get_op("Sz").to_ndarray()))).real)
                out["string"] = np.real(psi.correlation_function("Sz", "Sz", opstr="Pi", str_on_first=False))
            else:
                raise Unsupported(f"tenpy: observable {ob!r}")
        return out
