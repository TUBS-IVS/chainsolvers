"""Append rda (vendored eqasim, n_restarts=20 -- same operating point as A1/A5/A8) to A3 (chain-length
scaling). rda is not a plain registry solver, so it is built via _frontier_spec (CallableSolver +
_MAKE_RDA), exactly as the frontier does. Stopped early once a point blows past the time cap or errors;
where it walls is reported either way. Idempotent (drops any prior rda rows first). Rewrites
research/out/block_a/<world>/3_scaling.csv (gitignored).

    python research/scripts/add_a3_rda.py
    python research/scripts/add_a3_rda.py --worlds gauss_hannover --restarts 20
"""
import argparse
import importlib.util
import time

import pandas as pd

spec = importlib.util.spec_from_file_location("block_a", "research/scripts/block_a.py")
ba = importlib.util.module_from_spec(spec); spec.loader.exec_module(ba)
from chainsolvers import run  # noqa: E402

SEED, B = 0, "research/out/block_a"
LENGTHS = (1, 2, 3, 4, 6, 8, 10, 12, 14)
CAP_S = 45.0
k_scaling = lambda n: 60 if n <= 4 else 30 if n <= 8 else 12          # match result_scaling


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", nargs="+", default=["gauss_hannover", "osm_hannover", "two_zone"])
    ap.add_argument("--restarts", type=int, default=20)                # A1/A5/A8 default operating point
    args = ap.parse_args()
    print(f"RDA = {'vendored eqasim' if ba.RDA_IS_VENDORED else 'MIT remake'}, n_restarts={args.restarts}", flush=True)
    cls, params = ba._frontier_spec("rda", "n_restarts", args.restarts)
    for w in args.worlds:
        world = ba.load(w)
        p = f"{B}/{w}/3_scaling.csv"; df = pd.read_csv(p)
        rows = []
        for n in LENGTHS:
            k = k_scaling(n)
            pl, _ = ba.synth_chain_plans(world, n, k, SEED)
            try:
                ctx = run.setup(locations_tuple=world.locations_tuple, solver=cls, rng_seed=SEED, parameters=params)
                t0 = time.perf_counter(); run.solve(ctx=ctx, plans_df=pl); dt = time.perf_counter() - t0
            except Exception as e:
                print(f"[{w}] rda n={n}: FAILED ({type(e).__name__}: {e}) -> stop", flush=True); break
            rows.append({"solver": "rda", "n_free": n, "k": k, "dt_s": dt, "ms_per_person": 1000 * dt / k})
            print(f"[{w}] rda n={n:2d} k={k:2d}  {1000*dt/k:9.1f} ms/p  (dt {dt:.1f}s)", flush=True)
            if dt > CAP_S:
                print(f"[{w}] rda exceeded {CAP_S}s at n={n} -> stop", flush=True); break
        df = df[df.solver != "rda"]
        pd.concat([df, pd.DataFrame(rows)], ignore_index=True).to_csv(p, index=False)
        print(f"[{w}] appended {len(rows)} rda rows -> {p}", flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
