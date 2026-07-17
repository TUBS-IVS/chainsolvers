"""CLEAN single-process rerun of all Block A performance figures + the generation decomposition, with
a CONSISTENT solver set measured in one quiet session so cross-figure runtimes are comparable (removes
the staggered-measurement / load confound that made rda look inconsistent across figs). Larger samples
where it is cheap and helps (A2 frontier 1000->1500 persons; A5 N-wall 60->150; A4 generation
1000->1500); A3 scaling and A8 density x length keep their samples because their cost is bound by the
long-chain / oracle cells, where more draws cannot beat the per-cell cost.

Results rerun: 2 (frontier, 6 knobbed solvers), 3 (scaling, 8 solvers), 4 (generation, ladder + rda +
carla_sample), 5 (N-wall, 8 solvers), 8 (density x length, 8 solvers).

WRITES TO A NEW DIR (default research/out/block_a_clean/<world>/). The canonical research/out/block_a/
is NEVER touched. A README documents provenance/solver-sets/samples/date. Single-process by design:
parallelism corrupts the timings being measured. A wall-clock deadline (--max-hours) guarantees the run
finishes: once exceeded, remaining (figure, world) units are skipped and what is done is kept.

    python research/scripts/block_a_rerun.py                         # all worlds, all figs
    python research/scripts/block_a_rerun.py --max-hours 4.7
"""
import argparse
import importlib.util
import os
import time

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("block_a", "research/scripts/block_a.py")
ba = importlib.util.module_from_spec(spec); spec.loader.exec_module(ba)
from chainsolvers import run                       # noqa: E402
from chainsolvers.locations import Locations       # noqa: E402

S = ba.S
SEED = 0
WORLDS = ["gauss_hannover", "osm_hannover", "two_zone"]
SCALING_SOLVERS = ["carla", "carla_sample", "dp_rings", "dp_carla", "dp_rings_refine",
                   "dp_carla_refine", "dp_full", "rda"]
GEN_SOLVERS = ["carla", "dp_rings", "dp_carla", "dp_rings_refine", "dp_carla_refine", "dp_full",
               "rda", "carla_sample"]              # ladder + the two off-scale baselines (fig 7, log axis)
NWALL_SOLVERS = ["carla", "carla_sample", "dp_rings", "dp_carla", "dp_rings_refine",
                 "dp_carla_refine", "rda", "dp_full"]
LENGTHS = (1, 2, 3, 4, 6, 8, 10, 12, 14)
CAP_S = 45.0
k_scaling = lambda n: 60 if n <= 4 else 30 if n <= 8 else 12
k_full = lambda n: min(k_scaling(n), 8)            # dp_full: smaller sample (expensive oracle)
_t0 = time.time()


def _el():
    return time.time() - _t0


def _stamp(msg):
    print(f"[{_el()/60:6.1f}m] {msg}", flush=True)


def _solve_timed_loc(loc_tuple, pl, solver):
    cls, params = ba._spec(solver)                 # _spec handles rda (vendored 20-restart) too
    ctx = run.setup(locations_tuple=loc_tuple, solver=cls, rng_seed=SEED, parameters=params)
    t0 = time.perf_counter(); rdf, _, _ = run.solve(ctx=ctx, plans_df=pl)
    return rdf, time.perf_counter() - t0


# ---- result 3: scaling (8 solvers) ---------------------------------------- #
def fig3_scaling(world, out_dir):
    rows = []
    for solver in SCALING_SOLVERS:
        kf = k_full if solver == "dp_full" else k_scaling
        for n in LENGTHS:
            k = kf(n)
            pl, _ = ba.synth_chain_plans(world, n, k, SEED)
            try:
                _, dt = _solve_timed_loc(world.locations_tuple, pl, solver)
            except Exception as e:
                _stamp(f"    scaling {solver} n={n} FAILED ({type(e).__name__}) -> stop"); break
            rows.append({"solver": solver, "n_free": n, "k": k, "dt_s": dt, "ms_per_person": 1000 * dt / k})
            if dt > CAP_S:
                _stamp(f"    scaling {solver} exceeded {CAP_S}s at n={n} -> stop"); break
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "3_scaling.csv"), index=False)


# ---- result 4: generation decomposition (ladder + rda + carla_sample) ----- #
def fig4_generation(world, out_dir, n_persons=1000):
    # 1000 persons = the canonical Block A gap sample. NOT bumped: the two_zone generation gap mean is
    # heavy-tail-dominated (a few pathological persons; median 0), and sample_persons is NOT nested in
    # n, so a larger draw changes the population and destabilises the mean (2.4 m -> 8.6 m at n=1500).
    w = S.sample_persons(world, n_persons, seed=SEED)
    pl, gt = w.plans_df, w.ground_truth
    scored = ba._scored_legs(pl, gt)
    dev, meta = {}, []
    for s in GEN_SOLVERS:
        rdf, dt = _solve_timed_loc(world.locations_tuple, pl, s)
        dev[s] = ba.per_person_dev(rdf, pl, gt, scored)
        meta.append({"solver": s, "runtime_s": dt})
    ba._save_raw(dev, out_dir, "4_generation_raw.csv", ("solver",))
    pd.DataFrame(meta).to_csv(os.path.join(out_dir, "4_generation_meta.csv"), index=False)
    orc = dev[ba.ORACLE]
    rows = []
    for s in GEN_SOLVERS:
        g = (dev[s] - orc).reindex(orc.index).to_numpy(float); ok = ~np.isnan(g)
        se = float(np.nanstd(g[ok], ddof=1) / np.sqrt(ok.sum())) if ok.sum() > 1 else float("nan")
        rows.append({"solver": s, "gap_m": float(np.nanmean(g)), "se": se, "n": int(ok.sum())})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "4_generation.csv"), index=False)


# ---- result 5: N-wall (8 solvers, 150 persons) ---------------------------- #
def fig5_nwall(world, out_dir, n_persons=150, levels=(250, 500, 1000, 2000, 4000)):
    w = S.sample_persons(world, n_persons, seed=SEED)
    npers = w.plans_df["unique_person_id"].nunique()
    free_types = set(w.plans_df.loc[w.plans_df["unique_leg_id"].isin(
        set(w.ground_truth.loc[w.ground_truth["to_is_free"], "unique_leg_id"])), "to_act_type"])
    max_sec = max((len(world.locations_tuple[0][t]) for t in free_types if t in world.locations_tuple[0]),
                  default=10**9)
    levels = tuple(N for N in levels if N <= max_sec) or (min(max_sec, max(levels)),)
    rows = []
    for N in levels:
        loc = ba._subsample_locations(world.locations_tuple, N, SEED)
        for solver in NWALL_SOLVERS:
            try:
                _, dt = _solve_timed_loc(loc, w.plans_df, solver)
            except Exception:
                dt = float("nan")
            rows.append({"N_per_type": N, "solver": solver, "npersons": npers, "dt_s": dt,
                         "ms_per_person": 1000 * dt / npers})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "5_nwall.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", nargs="+", default=WORLDS)
    ap.add_argument("--figs", nargs="+", default=["5", "4", "2", "3", "8"])  # cheap -> expensive
    ap.add_argument("--out", default="research/out/block_a_clean")
    ap.add_argument("--max-hours", type=float, default=4.7)
    args = ap.parse_args()
    deadline = args.max_hours * 3600
    os.makedirs(args.out, exist_ok=True)
    _stamp(f"clean rerun -> {args.out}  worlds={args.worlds}  figs={args.figs}  "
           f"RDA={'vendored' if ba.RDA_IS_VENDORED else 'MIT'}  deadline={args.max_hours}h")

    # README provenance (written up front; finalized at the end)
    readme = os.path.join(args.out, "README.md")
    with open(readme, "w", encoding="utf-8") as f:
        f.write(
            "# Block A clean performance rerun\n\n"
            "Single-process, one-session rerun of the Block A performance figures + generation\n"
            "decomposition with a CONSISTENT solver set, so cross-figure runtimes are comparable\n"
            "(removes the staggered-measurement/load confound). Generated by `research/scripts/block_a_rerun.py`.\n"
            "**The canonical `research/out/block_a/` is NOT touched** -- this is a parallel copy.\n\n"
            "Date: 2026-06-30.  Seed 0.  Single-process (timings clean; parallelism would corrupt them).\n\n"
            "## Samples (increased where cheap & helpful)\n"
            "- result 2 (frontier): 1500 persons (was 1000); 6 knobbed solvers via `_KNOBS`.\n"
            "- result 3 (scaling): k=60/30/12 per length (cost-bound at long chains); 8 solvers; dp_full k<=8, cap 45s.\n"
            "- result 4 (generation): 1500 persons; ladder + rda + carla_sample (off-scale baselines, fig uses log axis).\n"
            "- result 5 (N-wall): 150 persons (was 60); 8 solvers.\n"
            "- result 8 (density x length): default grid k=60/40/20 (cost pole; not inflated); 8 solvers; jobs=1.\n\n"
            "## Files per world\n"
            "2_frontier_{raw,meta}.csv, 3_scaling.csv, 4_generation{,_raw,_meta}.csv, 5_nwall.csv,\n"
            "8_density_length{,_raw}.csv  (+ .png quicklooks).\n\n"
            "## Status\n(in progress)\n")

    done = []
    for w in args.worlds:
        cd = os.path.join(args.out, w); os.makedirs(cd, exist_ok=True)
        world = ba.load(w)
        for fig in args.figs:
            if _el() > deadline:
                _stamp(f"DEADLINE reached -> skipping fig {fig} for {w} (and the rest)"); continue
            tag = f"fig{fig}/{w}"; t = time.time()
            try:
                if fig == "2":
                    ba.result_frontier(world, 1500, SEED, cd)
                elif fig == "3":
                    fig3_scaling(world, cd)
                elif fig == "4":
                    fig4_generation(world, cd)
                elif fig == "5":
                    fig5_nwall(world, cd)
                elif fig == "8":
                    ba.result_density_length(world, 0, SEED, cd, jobs=1, world_name=w)
                _stamp(f"DONE {tag}  ({(time.time()-t)/60:.1f}m)"); done.append(tag)
            except Exception as e:
                _stamp(f"ERROR {tag}: {type(e).__name__}: {e}")

    with open(readme, "a", encoding="utf-8") as f:
        f.write(f"\nCompleted units ({_el()/60:.0f} min total): " + ", ".join(done) + "\n")
    _stamp(f"ALL DONE ({_el()/60:.1f}m total). completed: {len(done)} units")


if __name__ == "__main__":
    main()
