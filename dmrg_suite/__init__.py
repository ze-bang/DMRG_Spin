"""DMRG_Spin (import name ``dmrg_suite``): one DMRG interface over TeNPy, block2 and ITensorMPS for quantum spin
lattice models.

The path through the library::

    from dmrg_suite import lattice, model, run
    lat = lattice.triangular(4, 4, "cylinder", nshells=2)   # geometry and neighbour shells
    spec = model.j_xxz(lat, J=(1.0, 0.125), Delta=1.0)     # a ModelSpec: terms, declared symmetries, hash
    gs, obs, prov = run.ground_state(spec, "tenpy", run.chi_ramp(256))

``lattice`` builds geometries, ``model`` holds the one model format (ModelSpec) and its symmetry checks, ``run`` runs
checked ground-state searches on a backend, ``ed`` is a small exact diagonalization for checks, and ``provenance``
writes and reads result files. Beyond the ground state: ``infinite``, ``anyons`` and ``excitations`` (infinite
cylinders: correlation lengths, momenta, topological entanglement entropy, the excitation ansatz), ``truncation``
(extrapolation in the discarded weight), ``finite_cyl`` (entanglement and loops on finite cylinders), ``evolve``,
``thermal``, ``dynamics`` and ``ddmrg`` (real time, finite temperature, spectral functions), ``spinmodel`` (model files
of the spin_model package).
"""
__version__ = "1.1.0"      # = pyproject's version; a release is the git tag v<__version__>
