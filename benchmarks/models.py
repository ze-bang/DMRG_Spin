"""The benchmark problems, as ModelSpecs and as plain bond lists (for the raw-engine runs).

  chain100     Heisenberg chain, 100 sites, open                       J = 1
  tri_yc6      triangular J1-J2 Heisenberg, YC6 cylinder, 8 x 6 = 48    J1 = 1, J2 = 0.125
  kagome_yc8   kagome Heisenberg, YC8 cylinder, 4 x 4 cells = 48 sites  J1 = 1
  tri_yc4      triangular J1-J2 Heisenberg, YC4 cylinder, 6 x 4 = 24    J1 = 1, J2 = 0.125 (profiling, checks)
YC: a bond direction runs around the cylinder; YC6 / YC8 have circumference 6 / 8 nearest-neighbour spacings.
"""
from dmrg_suite import lattice as L, model as M

MODELS = {
    "chain100": lambda: (L.chain(100, nshells=1), (1.0,)),
    "tri_yc6": lambda: (L.triangular(8, 6, "cylinder", nshells=2), (1.0, 0.125)),
    "kagome_yc8": lambda: (L.kagome(4, 4, "cylinder", nshells=1), (1.0,)),
    "tri_yc4": lambda: (L.triangular(6, 4, "cylinder", nshells=2), (1.0, 0.125)),
    "chain16": lambda: (L.chain(16, nshells=1), (1.0,)),     # smoke tests
}

# backend mode -> (backend, symmetry)
MODES = {"tenpy-u1": ("tenpy", "U1:Sz"), "block2-u1": ("block2", "U1:Sz"), "block2-su2": ("block2", "SU2")}


def spec(name):
    lat, J = MODELS[name]()
    return M.j_xxz(lat, J, 1.0, name=name)


def bonds(name):
    """[(i, j, J), ...] with i < j in MPS order: what a hand-written engine script would loop over."""
    lat, J = MODELS[name]()
    return [(i, j, Jk) for k, Jk in enumerate(J, start=1) for i, j in lat.bonds[k]]
