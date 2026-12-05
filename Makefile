PY ?= python
test:            ## tier 0 without the slow rows (what CI runs)
	OMP_NUM_THREADS=2 $(PY) -m pytest -q -m "tier0 and not slow" tests
test-all:        ## tier 0 (with the slow rows) and tier 1, a few minutes on 8 threads
	OMP_NUM_THREADS=8 $(PY) -m pytest -q tests
examples:        ## every example on one thread, each under a minute
	$(PY) examples/run_all.py --threads 1
