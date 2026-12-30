"""The exam: 10 s clips of LAFAN1 in the scene of the public SONIC release.

    python scripts/evaluate.py [hidden | development] [--jobs 8] [--only walk] [--r_u 1.001] [--out result.json]

hidden = 194 clips of 24 takes that were not used for tuning. Please tune on "development" only (182 clips of 16 other takes).
Every job takes about 0.7 GB of memory; 194 clips take 1 to 4 minutes. The results depend on tiny changes: repeat with --r_u 1.001 and 0.999."""
import argparse, collections, json, os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
from multiprocessing import Pool
from run_mujoco import ROOT, follow


def one(a):
    (motion, start, cls, shift), r_u = a
    x = follow(os.path.join(ROOT, "data", "g1", motion + ".csv"), start, shift=shift, r_u=r_u)
    return motion, start, cls, x["kept"], x["seconds"], x["why"], round(sum(x["ms"][1:]) / max(len(x["ms"]) - 1, 1), 1)


def main():
    p = argparse.ArgumentParser(); p.add_argument("set", nargs="?", default="hidden", choices=("hidden", "development")); p.add_argument("--jobs", type=int, default=8); p.add_argument("--only", help="one class")
    p.add_argument("--r_u", type=float, default=1.0, help="1.001 or 0.999: the same exam, changed by a hair"); p.add_argument("--out"); o = p.parse_args()
    clips = [c for c in json.load(open(os.path.join(ROOT, "benchmark", "clips.json")))[o.set] if o.only in (None, c[2])]; log = []
    from g1_tracker import Body; Body()                                         # compiles the C file once
    with Pool(o.jobs) as pool:
        for x in pool.imap_unordered(one, [(c, o.r_u) for c in clips]):
            log.append(x); print(f"{len(log):4d} {x[0]:26s} {x[1]:4d} s  {'kept' if x[3] else f'lost at {x[4]:.2f} s ({x[5]})'}", flush=True)
    now = {(x[0], x[1]): x for x in log}; old = json.load(open(os.path.join(ROOT, "benchmark", "results.json")))["hidden"] if o.set == "hidden" else []; T = collections.defaultdict(list)
    for m, s, cls, *_ in clips:
        for k in (cls, "all") + (("without falls",) if cls != "fallAndGetUp" else ()): T[k].append((m, s))
    print("\nclips kept        now" + ("   recorded runs   SONIC" if old else "")); rec = {(x[0], x[1]): [y[0] for y in x[3:]] for x in old}
    for k in sorted(T, key=lambda k: (k in ("all", "without falls"), k)):
        print(f"{k:16s} {sum(now[c][3] for c in T[k]):4d}" + (("   " + " ".join(f"{sum(rec[c][i] for c in T[k]):4d}" for i in range(3)) + f"   {sum(rec[c][3] for c in T[k]):5d}") if old else "") + f"   of {len(T[k])}")
    if o.out: json.dump(sorted(log), open(o.out, "w"))


if __name__ == "__main__":
    main()
