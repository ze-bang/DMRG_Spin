"""dmrg_suite reads ``spin_model/1`` files, a model file format shared with other spin codes (its reference reader is
the optional package ``spin_model``, whose docs/spec.md is the format; old ``dmrg_suite.model/1`` files load
without it).

    from dmrg_suite import spinmodel
    spec = spinmodel.load("model.json")                       # spin_model/1 (lattice or explicit) or dmrg_suite.model/1
    spec = spinmodel.load("model.json", cluster={"L": [2, 4], "bc": ["infinite", "periodic"]})   # -> iDMRG
    doc = spinmodel.to_document(spec)                         # any ModelSpec as a spin_model/1 explicit document
    spinmodel.support(spec)                                   # every backend: claims it, or the reason it refuses
    spinmodel.support_answer("model.json")                    # support/1: each task (ground state, spectrum, ...)

Mapping (a file's lattice form expands to the explicit form in spin_model's documented site order, which is the MPS
order):
- a finite cluster (open, cylinder or torus, any dimension) becomes a finite ModelSpec; a cluster infinite along
  direction 0 becomes an infinite ModelSpec whose unit cell is the file's L[0] columns (iDMRG, TeNPy);
- the canonical terms of the file become the spec's terms, its constant an ``Id`` term; one S for every site
  becomes ``sites.S``, mixed S a list of S per site;
- the symmetry hints (spin_model's checks) become the declared symmetries (U1:Sz, SU2); dmrg_suite checks each
  again in its own terms before a run (``model.check_symmetry``);
- the spin_model model hash goes to ``params["spin_model_hash"]`` and every result records it.

Old ``dmrg_suite.model/1`` files still load (``load``), and every ModelSpec (every builder) round-trips through
``to_document`` / ``from_document`` to an identical spec with the same dmrg_suite hash.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import model as M
from .backends import Unsupported, get_backend

FORMAT = "spin_model/1"


def _sm():
    try:
        import spin_model
    except ImportError as e:                                    # pragma: no cover
        raise ImportError("spin_model/1 files need the spin_model package, which is not installed (in a source tree "
                          "that has it in vendor/spin_model, add that folder to PYTHONPATH)") from e
    return spin_model


def _translation(geometry: dict, axis: int):
    """The translation along lattice direction ``axis`` (0-based) of a spin_model geometry: the format names the
    translation along direction d "T<d + 1>"; None when the file gives none."""
    return (geometry.get("translations") or {}).get(f"T{axis + 1}")


# ---- ModelSpec -> spin_model document and back --------------------------------------------------------------------
def to_document(spec: M.ModelSpec) -> dict:
    """The spin_model/1 explicit document of a ModelSpec: its terms exactly as held (so ``from_document`` gives an
    identical spec, with the same dmrg_suite hash), the dmrg_suite fields under ``meta["dmrg_suite"]``."""
    spec.validate()
    d = {"format": FORMAT, "name": spec.name, "energy_unit": "", "N": int(spec.N), "S": spec.sites.get("S", 0.5),
         "terms": [{"c": [complex(c).real, complex(c).imag], "ops": [[o, int(s)] for o, s in ops]}
                   for c, ops in spec.terms],
         "constant": 0.0,
         "meta": {"dmrg_suite": {"spec": M.SPEC, "name": spec.name, "sites": spec.sites,
                                 "symmetry": list(spec.symmetry), "lattice": spec.lattice, "params": spec.params}}}
    if spec.infinite:
        d["bc"] = "infinite"
    return d


def from_document(doc: dict, cluster: dict | None = None) -> M.ModelSpec:
    """A ModelSpec from a document: dmrg_suite.model/1 (old files), a spin_model/1 document written by
    ``to_document`` (rebuilt exactly), or any spin_model/1 document (lattice or explicit form; ``from_model``)."""
    if doc.get("spec") == M.SPEC:
        if cluster is not None:
            raise ValueError("cluster: a dmrg_suite.model/1 file has no lattice form")
        return M.ModelSpec.from_dict(doc)
    if doc.get("format") != FORMAT:
        raise ValueError(f"neither {M.SPEC} nor {FORMAT} (format = {doc.get('format')!r}, spec = {doc.get('spec')!r})")
    sm = _sm()
    meta = (doc.get("meta") or {}).get("dmrg_suite")
    if meta and "lattice" not in doc and cluster is None:
        sm.from_dict(doc)                                     # spin_model validates the document
        terms = []
        for t in doc["terms"]:
            c = t["c"]
            terms.append((complex(c[0], c[1]) if isinstance(c, list) else complex(c),
                          tuple((str(o), int(s)) for o, s in t["ops"])))
        if complex(sm.core.parse_c(doc.get("constant", 0.0))) != 0:
            terms.append((sm.core.parse_c(doc["constant"]), (("Id", 0),)))
        return M.ModelSpec(N=int(doc["N"]), terms=terms, sites=meta["sites"], symmetry=list(meta["symmetry"]),
                           lattice=meta["lattice"], params=meta["params"], name=meta["name"],
                           bc=doc.get("bc", "finite"))
    return from_model(sm.from_dict(doc, cluster))


def from_model(m) -> M.ModelSpec:
    """A ModelSpec from a spin_model Model: canonical terms, constant as an Id term, S per site, the symmetry hints
    as declared symmetries, the spin_model hash in ``params``. Refuses a non-Hermitian model (spin_model.check)."""
    sm = _sm()
    rep = sm.check(m)
    terms, const = m.canonical()
    terms = [(complex(c), tuple(ops)) for c, ops in terms]
    if const != 0:
        terms.append((complex(const), (("Id", 0),)))
    S = m.uniform_S
    sym = (["U1:Sz"] if rep["hints"]["U1:Sz"] else []) + (["SU2"] if rep["hints"]["SU2"] else [])
    g = m.geometry or {}
    lat = {"kind": "spin_model", "N": m.N, "frames": m.frames is not None,
           "cluster": g.get("cluster"), "dim": g.get("dim"), "groups": g.get("groups"),
           "translations": g.get("translations", {})}
    if m.infinite and g.get("sites_per_column"):
        lat["sites_per_column"] = g["sites_per_column"]
        ty = _translation(g, 1)                                 # around the cylinder (direction 1)
        if ty is not None:
            lat["Ty"] = ty
    return M.ModelSpec(N=m.N, terms=terms, sites={"type": "spin", "S": S if S is not None else m.S},
                       symmetry=sym, lattice=lat,
                       params={"spin_model_hash": m.hash, "energy_unit": m.energy_unit,
                               "spin_model_version": getattr(sm, "__version__", "?")},
                       name=m.name, bc=m.bc)


def load(path_or_doc, cluster: dict | None = None) -> M.ModelSpec:
    """A ModelSpec from a file (or dict, or JSON string) in either format; ``cluster`` replaces a lattice-form
    cluster (e.g. ``{"L": [2], "bc": "infinite"}`` for iDMRG)."""
    if isinstance(path_or_doc, dict):
        doc = path_or_doc
    elif str(path_or_doc).lstrip().startswith("{"):
        doc = json.loads(str(path_or_doc))
    else:
        doc = json.loads(Path(path_or_doc).read_text())
    return from_document(doc, cluster)


def spin_model_hash(spec: M.ModelSpec) -> str:
    """The spin_model model hash of any ModelSpec (of its canonical explicit form)."""
    if "spin_model_hash" in spec.params:
        return spec.params["spin_model_hash"]
    return _sm().from_dict(to_document(spec)).hash


def to_model(spec: M.ModelSpec):
    """The spin_model Model of a ModelSpec (for spin_model's checks, reference ED or sign certificate)."""
    return _sm().from_dict(to_document(spec))


# ---- what each backend supports -----------------------------------------------------------------------------------
SUPPORT = {
    "tenpy": "finite and infinite MPS; U(1) or no symmetry; any S (1/2 .. 20), one per site or mixed; any-range "
             "terms on any number of sites, complex couplings, products of factors on one site",
    "block2": "finite MPS; U(1) or SU(2); spin 1/2 on every site; real couplings; one factor per site per term "
              "(SU(2): two-site S.S terms only)",
    "itensors": "finite MPS (CPU; itensors-gpu on CUDA); U(1) or no symmetry; one S for every site, 1/2 or 1; "
                "complex couplings; several factors on one site for spin 1/2 only",
}


def support(spec: M.ModelSpec, backends=("tenpy", "block2", "itensors")) -> list:
    """For every backend and symmetry: ``{"backend", "symmetry", "claims": bool, "reason"}`` (the reason it
    refuses, from the backend's own check, or the symmetry check)."""
    rows = []
    for name in backends:
        be = get_backend(name)
        for sym in sorted(be.caps["ground_state"]):
            s = None if sym == "none" else sym
            try:
                if s is not None:
                    M.check_symmetry(spec, s)
                be.check(spec, sym)
                rows.append({"backend": name, "symmetry": sym, "claims": True, "reason": ""})
            except (Unsupported, ValueError) as e:
                rows.append({"backend": name, "symmetry": sym, "claims": False, "reason": f"{type(e).__name__}: {e}"})
    return rows


def support_answer(model, cluster: dict | None = None) -> dict:
    """The support/1 answer for ``model`` (a ModelSpec, or a model file: path, document or JSON text; ``cluster`` as
    in ``load``): for each of the tasks ground_state, spectrum, thermodynamics, dynamics, quench and classical_order,
    whether dmrg_suite can run it, the engine that would, and every engine's verdict with its reason, each from the
    check its run makes first. ``dmrg support <file>`` prints it. Details: ``dmrg_suite.tasks``."""
    from . import tasks
    return tasks.answer(model, cluster)


# ---- lattice-form documents of the dmrg_suite lattice builders ------------------------------------------------------
def lattice_document(kind: str, Lx: int, Ly: int = 1, boundary: str = "open", J=(1.0,), Delta: float = 1.0,
                     order: str = "column", S=0.5, name: str | None = None) -> dict:
    """The spin_model/1 lattice-form document of ``model.j_xxz(lattice.build(kind, Lx, Ly, boundary, order), J,
    Delta)`` with the same geometry (primitive vectors, basis, site order): its expansion has the same canonical
    terms, hence the same spin_model hash. ``boundary``: open, cylinder, torus, ring (chain) or infinite (a chain,
    or a cylinder infinite along a1 with Lx columns per unit cell)."""
    from .lattice import _DEFS
    if kind == "chain":
        vectors, basis = [[1.0]], [{"pos": [0.0], "S": S}]
        L = [Lx]
        bc = {"open": "open", "ring": "periodic", "periodic": "periodic", "infinite": "infinite"}[boundary]
        ordr = [0]
    else:
        a1, a2, bas, _, _ = _DEFS[kind]
        vectors = [[float(a1[0]), float(a1[1])], [float(a2[0]), float(a2[1])]]
        basis = [{"pos": [float(p[0]), float(p[1])], "S": S} for p in bas]
        L = [Lx, Ly]
        bc = {"open": ["open", "open"], "cylinder": ["open", "periodic"], "torus": ["periodic", "periodic"],
              "infinite": ["infinite", "periodic"]}[boundary]
        ordr = [0, 1] if order == "column" else [1, 0]
    return {"format": FORMAT, "name": name or f"{kind}_{Lx}x{Ly}_{boundary}_J{'-'.join(map(str, J))}_D{Delta}",
            "lattice": {"vectors": vectors, "basis": basis},
            "cluster": {"L": L, "bc": bc, "order": ordr},
            "bonds": {f"J{k}": {"shell": k} for k in range(1, len(J) + 1)},
            "terms": [{"on": f"J{k}", "exchange": [float(Jk), float(Jk), Delta * Jk]}
                      for k, Jk in enumerate(J, start=1)]}


def aklt_document(L: int, boundary: str = "open") -> dict:
    """The spin-1 AKLT chain sum_i [S_i.S_{i+1} + (1/3)(S_i.S_{i+1})^2] in the lattice form (``model.aklt_chain``,
    ``aklt_chain_infinite``): products of four factors on a bond, two on each site."""
    ss = [(1.0, "Sz", "Sz"), (0.5, "Sp", "Sm"), (0.5, "Sm", "Sp")]
    terms = [{"on": "nn", "exchange": 1.0}]
    terms += [{"on": "nn", "c": a * b / 3.0, "ops": [[oa, 0], [ob, 1], [oc, 0], [od, 1]]}
              for a, oa, ob in ss for b, oc, od in ss]
    bc = {"open": "open", "ring": "periodic", "infinite": "infinite"}[boundary]
    return {"format": FORMAT, "name": f"aklt_{boundary}_{L}", "lattice": {"vectors": [[1.0]],
            "basis": [{"pos": [0.0], "S": 1}]}, "cluster": {"L": [L], "bc": bc}, "bonds": {"nn": {"shell": 1}},
            "terms": terms}
