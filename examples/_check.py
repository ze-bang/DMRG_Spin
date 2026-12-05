"""Shared by the examples: pick a backend, print the comparison with the exact value, exit 0 (pass), 1 (fail) or
77 (skipped: the backend an example needs is not installed)."""
import argparse
import sys
import time

from dmrg_suite.backends import available_backends

SKIP = 77


def parse(doc, prefer=("tenpy", "block2")):
    p = argparse.ArgumentParser(description=doc.strip().splitlines()[0])
    p.add_argument("--backend", choices=["tenpy", "block2"], help="default: the first installed of " + ", ".join(prefer))
    a = p.parse_args()
    have = available_backends()
    if a.backend is None:
        a.backend = next((b for b in prefer if b in have), None)
    if a.backend is None or a.backend not in have:
        print(f"SKIP: needs {a.backend or ' or '.join(prefer)} installed (pip install physics-tenpy / block2)")
        sys.exit(SKIP)
    a.t0 = time.time()
    return a


def report(title, rows, t0):
    """rows: (label, value, exact, bar). Prints each and exits 0 if every |value - exact| <= bar, else 1."""
    print(title)
    ok = True
    for label, value, exact, bar in rows:
        d = value - exact
        good = abs(d) <= bar
        ok &= good
        print(f"  {label:<28} DMRG {value:+.12f}   exact {exact:+.12f}   diff {d:+.1e}   (bar {bar:.0e}) "
              f"{'PASS' if good else 'FAIL'}")
    print(f"  wall time {time.time() - t0:.1f} s")
    sys.exit(0 if ok else 1)
