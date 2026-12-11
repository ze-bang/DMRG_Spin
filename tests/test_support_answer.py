"""The support/1 answer (``spinmodel.support_answer``, ``dmrg support``): which tasks dmrg_suite can run on a model
file, with which engine, or why not. Tier 0; nothing is computed (needs the optional spin_model package).

- On every spin_model example and three small crafted models (an XY triangle, a spin-2 chain, a chain with one
  three-site term), the answer is well formed (the support/1 rules) and every engine's verdict equals the existing
  check it names: ``spinmodel.support`` (ground states), ``evolve.support`` (real time), ``doubled`` +
  ``evolve.support`` on the doubled chain (purification), ``ddmrg.to_chain`` (correction vector).
- The answer and the runs agree: each refusal the answer gives is the one the run raises, before it computes anything
  (``run.excited``, ``excitations.excitations``, ``thermal.cool``, ``thermal.metts``, ``evolve.evolve`` on tenpy and
  itensors). One verdict differs from ``evolve.support`` by design: itensors real-time TDVP on a spin length the
  ITensors backend refuses (``evolve.support`` does not look at S; the run's next check does).
- Infinite cylinders, a file refused as a whole, the command line, and the existing functions' names and defaults."""
import json

import pytest

sm = pytest.importorskip("spin_model")
from dmrg_suite import cli, ddmrg, evolve, provenance, run, spinmodel, tasks, thermal  # noqa: E402
from dmrg_suite import excitations as X  # noqa: E402
from dmrg_suite.backends import Unsupported, get_backend  # noqa: E402
from dmrg_suite.evolve import Evolution  # noqa: E402
from spin_model import examples  # noqa: E402

TASKS = ("ground_state", "spectrum", "thermodynamics", "dynamics", "quench", "classical_order")


def _chain(name, S, N, extra=(), purpose=""):
    terms = [{"exchange": 1.0, "sites": [i, i + 1]} for i in range(N - 1)] + list(extra)
    return {"format": "spin_model/1", "name": name, "energy_unit": "J", "N": N, "S": S, "terms": terms,
            "constant": 0.0, "meta": {"purpose": purpose}}


CRAFTED = {
    "frustrated_xy_triangle": {
        "format": "spin_model/1", "name": "frustrated_xy_triangle", "energy_unit": "J", "N": 3, "S": 0.5,
        "terms": [{"exchange": [1.0, 1.0, 0.0], "sites": p} for p in ([0, 1], [1, 2], [0, 2])], "constant": 0.0},
    "spin2_chain": _chain("spin2_chain", 2, 6, purpose="block2 takes spin 1/2 only, ITensors 1/2 or 1"),
    "three_site_zzz": _chain("three_site_zzz", 0.5, 4, [{"c": 0.3, "ops": [["Sz", 0], ["Sz", 1], ["Sz", 2]]}],
                             purpose="one term on three sites: TEBD refuses it"),
}
MODELS = {**{n: ("example", n) for n in examples.names()}, **{n: ("crafted", n) for n in CRAFTED}}


def _doc(name):
    kind, n = MODELS[name]
    return examples.document(n) if kind == "example" else json.loads(json.dumps(CRAFTED[n]))


def problems(doc) -> list:
    """Every violation of the support/1 rules (empty: well formed): required fields and types, all six tasks, can
    true with an engine and no reason, can false with at least one reason, cost null or {core_hours, memory_gb},
    each engine verdict exactly {can, reason}."""
    bad = []
    if doc.get("schema") != "support/1":
        bad.append(f"schema {doc.get('schema')!r}")
    for k in ("code", "version", "commit", "spin_model_version", "answered_by"):
        if not (isinstance(doc.get(k), str) and doc[k]):
            bad.append(f"{k}: a non-empty string")
    h = doc.get("model_hash")
    if not (isinstance(h, str) and len(h) == 64 and all(c in "0123456789abcdef" for c in h)):
        bad.append(f"model_hash {h!r}")
    t_all = doc.get("tasks", {})
    if list(t_all) != list(TASKS):
        bad.append(f"tasks {list(t_all)}")
    for name, t in t_all.items():
        if not {"can", "engine", "cost", "reasons"} <= set(t):
            bad.append(f"{name}: fields {sorted(t)}")
            continue
        if not isinstance(t["can"], bool) or t["cost"] is not None:
            bad.append(f"{name}: can {t['can']!r}, cost {t['cost']!r}")
        if not all(isinstance(r, str) and r for r in t["reasons"]):
            bad.append(f"{name}: reasons {t['reasons']!r}")
        if t["can"] and (t["reasons"] or not (isinstance(t["engine"], str) and t["engine"])):
            bad.append(f"{name}: can, so an engine and no reasons")
        if not t["can"] and (not t["reasons"] or t["engine"] is not None):
            bad.append(f"{name}: cannot, so reasons and no engine")
        if "approximation" in t and not (isinstance(t["approximation"], str) and t["approximation"]):
            bad.append(f"{name}: approximation {t['approximation']!r}")
        for e, v in t.get("engines", {}).items():
            if not (set(v) == {"can", "reason"} and isinstance(v["can"], bool) and isinstance(v["reason"], str)
                    and (v["reason"] == "") == v["can"]):
                bad.append(f"{name}.engines.{e}: {v!r}")
        if t.get("engines"):
            claiming = [e for e, v in t["engines"].items() if v["can"]]
            if t["can"] != bool(claiming) or (claiming and t["engine"] != claiming[0]):
                bad.append(f"{name}: engine {t['engine']!r} is not the first that can ({claiming})")
    return bad


def _gs_rows(spec):
    return {f"{r['backend']}/{r['symmetry']}": {"can": r["claims"], "reason": r["reason"]}
            for r in spinmodel.support(spec)}


def _purification_today(spec):
    """The path a caller assembling the answer itself takes: thermal.doubled, then evolve.support on the doubled chain."""
    try:
        spec2 = thermal.doubled(spec, 1.0, 0.0)
    except Unsupported:
        return False
    return evolve.support(spec2, thermal.default_cooling(spec).method, "tenpy", True)[0]


def _ddmrg_today(spec):
    try:
        ddmrg.to_chain(spec, "none")
        return True
    except Unsupported:
        return False


def _itensors_refuses(spec):
    try:
        get_backend("itensors").check(spec, "none")
        return None
    except Unsupported as e:
        return str(e)


@pytest.mark.tier0
@pytest.mark.parametrize("name", list(MODELS))
def test_answer_well_formed_and_equal_to_the_existing_checks(name):
    doc = _doc(name)
    spec = spinmodel.load(doc)
    ans = spinmodel.support_answer(doc)
    assert problems(ans) == [], problems(ans)
    sha, dirty = provenance.suite_commit()
    assert (ans["code"], ans["answered_by"], ans["commit"]) == ("dmrg_suite", "native", sha + ("-dirty" if dirty else ""))
    assert ans["model_hash"] == spinmodel.spin_model_hash(spec) == sm.from_dict(doc).hash
    assert ans["spin_model_version"] == sm.__version__
    T = ans["tasks"]
    # ground states: spinmodel.support, row by row, reasons verbatim
    assert T["ground_state"]["engines"] == _gs_rows(spec)
    assert T["ground_state"]["can"] and T["ground_state"]["engine"].startswith("tenpy/")     # tenpy takes any S
    # real time: evolve.support; itensors also the backend's check (its run's next step)
    rt = T["quench"]["engines"]
    assert list(rt) == ["tenpy/tdvp", "tenpy/tebd", "itensors/tdvp"]
    for key, v in rt.items():
        backend, method = key.split("/")
        ok, why = evolve.support(spec, method, backend, False)
        if backend == "itensors" and ok and _itensors_refuses(spec):
            assert v == {"can": False, "reason": _itensors_refuses(spec)}
        else:
            assert v == {"can": ok, "reason": why}
    assert T["dynamics"]["engines"] == {**rt, "ddmrg": T["dynamics"]["engines"]["ddmrg"]}
    assert T["dynamics"]["engines"]["ddmrg"]["can"] == _ddmrg_today(spec)
    # finite temperature: purification as the adapter asks it today; METTS by its own check
    th = T["thermodynamics"]["engines"]
    assert list(th) == ["tenpy/purification", "tenpy/metts"]
    assert th["tenpy/purification"]["can"] == _purification_today(spec)
    assert th["tenpy/metts"]["can"] == evolve.support(spec, thermal.default_metts(spec).method, "tenpy", True)[0]
    # spectrum: excited states share the ground-state check on finite MPS; the ansatz wants an infinite MPS
    sp = T["spectrum"]["engines"]
    for key, v in sp.items():
        if key.endswith("/excited"):
            assert v == _gs_rows(spec)[key.removesuffix("/excited")], key
    assert not sp[tasks.ANSATZ]["can"] and "spec is not infinite" in sp[tasks.ANSATZ]["reason"]
    assert "approximation" not in T["spectrum"]
    assert not T["classical_order"]["can"] and "quantum" in T["classical_order"]["reasons"][0]
    # every task but classical_order runs on a finite spin model of any S on tenpy
    assert all(T[t]["can"] for t in TASKS[:-1]), {t: T[t]["reasons"] for t in TASKS}


@pytest.mark.tier0
def test_refusals_are_the_runs_own():
    """Each refusal in the answer is raised by the run with the same reason, before it computes anything."""
    s2 = spinmodel.load(CRAFTED["spin2_chain"])
    T = spinmodel.support_answer(s2)["tasks"]
    v = T["dynamics"]["engines"]["itensors/tdvp"]
    assert not v["can"] and "S = 1/2 or 1" in v["reason"]
    assert evolve.support(s2, "tdvp", "itensors", False) == (True, "")      # today's evolve.support claims it ...
    with pytest.raises(Unsupported) as e:                                    # ... and the run refuses it
        evolve.evolve(s2, "neel", [0.0, 0.1], Evolution(), backend="itensors", symmetry="none")
    assert str(e.value) == v["reason"]
    assert not T["spectrum"]["engines"]["block2/U1:Sz/excited"]["can"]
    with pytest.raises(Unsupported) as e:
        run.excited(s2, "block2", run.chi_ramp(8), symmetry="U1:Sz")
    assert T["spectrum"]["engines"]["block2/U1:Sz/excited"]["reason"] == f"Unsupported: {e.value}"

    zzz = spinmodel.load(CRAFTED["three_site_zzz"])
    T = spinmodel.support_answer(zzz)["tasks"]
    v = T["quench"]["engines"]["tenpy/tebd"]
    assert not v["can"] and "three or more sites" in v["reason"]
    assert T["quench"]["engine"] == "tenpy/tdvp"
    with pytest.raises(Unsupported) as e:
        evolve.evolve(zzz, "neel", [0.0, 0.1], Evolution(method="tebd"))
    assert str(e.value) == v["reason"]
    ok, why = thermal.engine_support(zzz, "purification", Evolution(method="tebd"))
    assert not ok and "three or more sites" in why
    with pytest.raises(Unsupported) as e:
        thermal.cool(zzz, [0.0, 0.1], Evolution(method="tebd"))
    assert str(e.value) == why

    xxz = spinmodel.load(examples.path("xxz_chain"))
    with pytest.raises(Unsupported, match="excited states are not offered yet"):
        run.check_excited(xxz, "itensors", "U1:Sz")
    with pytest.raises(Unsupported, match="excited states are not offered yet"):
        run.excited(xxz, "itensors", run.chi_ramp(8))
    with pytest.raises(ValueError) as e:
        X.excitations(xxz, None)
    assert spinmodel.support_answer(xxz)["tasks"]["spectrum"]["engines"][tasks.ANSATZ]["reason"] == \
        f"ValueError: {e.value}"


def _infinite_chain():
    return spinmodel.lattice_document("chain", 2, boundary="infinite")


@pytest.mark.tier0
@pytest.mark.parametrize("doc", [_infinite_chain(),
                                 spinmodel.lattice_document("triangular", 2, 4, boundary="infinite", J=(1.0, 0.125))],
                         ids=["chain", "triangular_yc4"])
def test_infinite_mps_answer(doc):
    spec = spinmodel.load(doc)
    assert spec.infinite
    ans = spinmodel.support_answer(doc)
    assert problems(ans) == [], problems(ans)
    T = ans["tasks"]
    assert T["ground_state"]["can"] and T["ground_state"]["engine"] == "tenpy/U1:Sz"        # iDMRG
    assert not any(v["can"] for k, v in T["ground_state"]["engines"].items() if not k.startswith("tenpy/"))
    assert T["spectrum"]["can"] and T["spectrum"]["engine"] == tasks.ANSATZ
    assert T["spectrum"]["approximation"] == tasks.APPROXIMATION[tasks.ANSATZ]
    assert not any(v["can"] for k, v in T["spectrum"]["engines"].items() if k != tasks.ANSATZ)
    for t in ("thermodynamics", "dynamics", "quench", "classical_order"):
        assert not T[t]["can"] and T[t]["reasons"], t
    assert any("finite" in r for r in T["dynamics"]["reasons"])
    # the runs refuse with the same reasons, before computing
    sp = T["spectrum"]["engines"]
    with pytest.raises(Unsupported) as e:
        run.excited(spec, "tenpy", run.chi_ramp(8))
    assert sp["tenpy/U1:Sz/excited"]["reason"] == f"Unsupported: {e.value}"
    with pytest.raises(Unsupported) as e:
        thermal.cool(spec, [0.0, 0.1])
    assert T["thermodynamics"]["engines"]["tenpy/purification"]["reason"] == str(e.value)
    with pytest.raises(Unsupported) as e:
        thermal.metts(spec, 1.0, 1)
    assert T["thermodynamics"]["engines"]["tenpy/metts"]["reason"] == str(e.value)
    with pytest.raises(Unsupported) as e:
        ddmrg.to_chain(spec, "none")
    assert T["dynamics"]["engines"]["ddmrg"]["reason"] == f"Unsupported: {e.value}"
    # a cluster given on the side gives the same answer as the infinite document
    fin = spinmodel.lattice_document("chain", 8, boundary="open")
    assert spinmodel.support_answer(fin, {"L": [2], "bc": "infinite"})["tasks"] == \
        spinmodel.support_answer(_infinite_chain())["tasks"]


@pytest.mark.tier0
def test_file_refused_as_a_whole():
    bad = {"format": "spin_model/1", "name": "not_hermitian", "N": 2, "S": 0.5,
           "terms": [{"c": 1.0, "ops": [["Sp", 0], ["Sz", 1]]}]}
    with pytest.raises(ValueError) as e:
        spinmodel.load(bad)
    ans = spinmodel.support_answer(bad)
    assert problems(ans) == [], problems(ans)
    assert ans["model_hash"] == sm.from_dict(bad).hash
    for t in TASKS[:-1]:
        assert ans["tasks"][t]["reasons"] == [f"dmrg_suite refuses the model file: {type(e.value).__name__}: {e.value}"]
    assert "Hermitian" in ans["tasks"]["ground_state"]["reasons"][0]
    with pytest.raises(ValueError):
        spinmodel.support_answer({"format": "spin_model/1", "name": "no_sites"})          # nothing to hash: raises


@pytest.mark.tier0
def test_command_line(tmp_path, capsys):
    p = tmp_path / "spin2.json"
    p.write_text(json.dumps(CRAFTED["spin2_chain"]))
    cli.main(["support", str(p)])
    assert json.loads(capsys.readouterr().out) == spinmodel.support_answer(str(p))
    q = tmp_path / "chain.json"
    q.write_text(json.dumps(spinmodel.lattice_document("chain", 8, boundary="open")))
    cli.main(["support", str(q), "--cluster", '{"L": [2], "bc": "infinite"}'])
    out = json.loads(capsys.readouterr().out)
    assert out["tasks"]["spectrum"]["engine"] == tasks.ANSATZ and problems(out) == []


@pytest.mark.tier0
def test_existing_names_and_defaults_unchanged():
    nn = spinmodel.load(examples.path("xxz_chain"))
    zzz = spinmodel.load(CRAFTED["three_site_zzz"])
    assert thermal.support is evolve.support                       # thermal.support stays evolve's
    assert thermal.default_metts(nn) == Evolution(method="tebd", order=2, dt=0.05, chi=128)
    assert thermal.default_metts(zzz) == Evolution(method="tdvp", nsite=2, dt=0.05, chi=128)
    assert isinstance(spinmodel.support(nn), list) and set(spinmodel.support(nn)[0]) == {"backend", "symmetry",
                                                                                           "claims", "reason"}
    heis = spinmodel.load(spinmodel.lattice_document("chain", 8))             # Heisenberg: U(1) and SU(2)
    for be, sym in (("tenpy", "U1:Sz"), ("tenpy", "none"), ("block2", "U1:Sz"), ("block2", "SU2")):
        assert run.check_excited(heis, be, sym).name == be
