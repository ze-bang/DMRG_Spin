"""Tables for RESULTS.md from the JSONL records of tts.py, overhead.py and profile_suite.py.

  python benchmarks/report.py runs/*.jsonl > tables.md
Time to solution is read off the sweep records: the cumulative sweep wall time at the first sweep whose energy is
within the target of the reference energy (the lowest energy any run of that problem reached, unless --ref gives
one). Parallel efficiency at n threads is T(1) / (n T(n)) for the same sweep.
"""
import argparse
import json
import statistics
from collections import defaultdict

p = argparse.ArgumentParser()
p.add_argument("files", nargs="+")
p.add_argument("--ref", action="append", default=[], help="model=energy: reference energy for a model")
p.add_argument("--chain-target", type=float, default=1e-8, help="absolute energy target for chain models")
p.add_argument("--cyl-targets", default="1e-3,1e-4", help="energy-per-site targets for the cylinders")
a = p.parse_args()

recs = []
for f in a.files:
    with open(f) as fh:
        recs += [json.loads(ln) for ln in fh if ln.strip()]
refs = {k: float(v) for k, v in (r.split("=") for r in a.ref)}


def fmt(x, spec=".1f"):
    return "-" if x is None else format(x, spec)


def first_within(r, target):
    for s in r["sweeps"]:
        if s["energy"] - refs[r["model"]] <= target:
            return s["sweep"], s["cum_wall_s"]
    return None, None


T = [r for r in recs if r["record"] == "tts" and r.get("label") != "threads"]
for r in T:
    refs.setdefault(r["model"], min(x["energy"] for x in T if x["model"] == r["model"]))
if T:
    print("## Time to solution\n")
    for model in sorted({r["model"] for r in T}):
        rows = [r for r in T if r["model"] == model]
        N = rows[0]["N"]
        chain = model.startswith("chain")
        targets = [a.chain_target] if chain else [float(x) * N for x in a.cyl_targets.split(",")]
        names = [f"|E - E_ref| <= {a.chain_target:g}"] if chain else \
            [f"(E - E_ref)/N <= {x}" for x in a.cyl_targets.split(",")]
        print(f"### {model} (N = {N}); E_ref = {refs[model]:.10f}\n")
        print("| mode | schedule | threads | sweeps | sweep time (s) | final E - E_ref | max chi | peak memory (GB) "
              "| CPU efficiency | " + " | ".join(f"to {n}: sweep, s" for n in names) + " |")
        print("|" + "---|" * (9 + len(targets)))
        for r in sorted(rows, key=lambda r: (r["mode"], r.get("label", ""))):
            cells = []
            for t in targets:
                k, s = first_within(r, t)
                cells.append("not reached" if k is None else f"{k}, {s:.1f}")
            sched = r.get("label") if r.get("label") not in (None, "", "cyl") else \
                "chi " + ",".join(map(str, r["schedule"]["chi"]))
            print(f"| {r['mode']} | {sched} | {r['threads']} | {len(r['sweeps'])}"
                  f"{' (budget)' if r.get('stopped_early') else ''} | {r['sweep_wall_s']:.1f} | "
                  f"{r['energy'] - refs[model]:.2e} | {max(s['chi'] for s in r['sweeps'])} | "
                  f"{fmt(r.get('peak_rss_gb'))} | {fmt(r.get('cpu_efficiency'), '.2f')} | " + " | ".join(cells) + " |")
        print()

O = [r for r in recs if r["record"] == "overhead"]
if O:
    print("## Overhead against the raw engines\n")
    print("Timed span: model construction to final energy (imports excluded). Median over rounds, (min-max) of the "
          "rounds after it.\n")
    print("| model | mode | threads | chis | raw (s) | suite (s) | overhead | previous suite (s) | its overhead | "
          "E suite - E raw | rounds |")
    print("|" + "---|" * 11)
    groups = defaultdict(lambda: defaultdict(list))
    for r in O:
        arm = r["arm"] if r["arm"] == "raw" else f"suite-{r.get('label') or 'new'}"
        groups[(r["model"], r["mode"], r["threads"], tuple(r["chis"]))][arm].append(r)

    def span(rows):
        """median span and its '(min-max)' text, or (None, '-')"""
        if not rows:
            return None, "-"
        t = [r["span_s"] for r in rows]
        return statistics.median(t), f"{statistics.median(t):.1f} ({min(t):.0f}-{max(t):.0f})"

    for (model, mode, nthr, chis), arms in sorted(groups.items()):
        if not arms["raw"]:
            continue
        (ra, ra_s), (new, new_s), (old, old_s) = span(arms["raw"]), span(arms["suite-new"]), span(arms["suite-old"])
        dE = arms["suite-new"][0]["energy"] - arms["raw"][0]["energy"] if arms["suite-new"] else None
        print(f"| {model} | {mode} | {nthr} | {','.join(map(str, chis))} | {ra_s} | {new_s} | "
              f"{fmt(None if new is None else 100 * (new - ra) / ra, '+.1f')}% | {old_s} | "
              f"{fmt(None if old is None else 100 * (old - ra) / ra, '+.1f')}% | {fmt(dE, '.1e')} | "
              f"{len(arms['raw'])} |")
    print()

S = [r for r in recs if r["record"] == "tts" and r.get("label") == "threads"]
if S:
    print("## Thread scaling\n")
    for model, mode in sorted({(r["model"], r["mode"]) for r in S}):
        rows = sorted((r for r in S if (r["model"], r["mode"]) == (model, mode)), key=lambda r: r["threads"])
        last = rows[0]["sweeps"][-1]["chi"]
        t = {r["threads"]: r["sweeps"][-1]["wall_s"] for r in rows}
        t1 = t.get(1)
        print(f"### {model}, {mode}: wall time of the last sweep (chi {last})\n")
        print("| threads | sweep (s) | speed-up | parallel efficiency | CPU efficiency (whole run) | peak memory (GB) |")
        print("|---|---|---|---|---|---|")
        for r in rows:
            n = r["threads"]
            sp = t1 / t[n] if t1 else None
            print(f"| {n} | {t[n]:.1f} | {fmt(sp, '.1f')} | {fmt(sp / n if sp else None, '.2f')} | "
                  f"{fmt(r.get('cpu_efficiency'), '.2f')} | {fmt(r.get('peak_rss_gb'))} |")
        print()

P = [r for r in recs if r["record"] == "profile"]
if P:
    print("## Time outside the sweeps\n")
    print("| model | mode | chis | ground_state (s) | sweeps (s) | outside sweeps | largest suite functions (own time) |")
    print("|---|---|---|---|---|---|---|")
    for r in P:
        suite = {"provenance.py", "model.py", "lattice.py", "run.py", "tenpy_backend.py", "block2_backend.py",
                 "_threads.py", "ed.py", "__init__.py"}
        own = [f"{x['function']} {x['tottime_s']:.2f} s" for x in r["top_tottime"]
               if x["function"].split(":")[0] in suite][:3]
        print(f"| {r['model']} | {r['mode']} | {','.join(map(str, r['chis']))} | {r['ground_state_total_s']:.1f} | "
              f"{r['sweeps_s']:.1f} | {100 * r['outside_fraction']:.1f}% | {'; '.join(own) or '-'} |")
    print()
