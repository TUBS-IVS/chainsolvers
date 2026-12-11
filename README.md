# chainsolvers

**chainsolvers** is a Python library for solving *point placement along chains* problems — for example, distributing activities along activity chains to feasible locations. It provides pluggable solver routines, together with configurable **scorers** and **selectors**, to flexibly evaluate and select candidate solutions.

## Quickstart

```python
pip install chainsolvers
```

Use the two-step runner: `setup(...) -> RunnerContext` and `solve(ctx=..., plans_df=...)`.

```python
import chainsolvers as cs
import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)

# 1) Candidate locations
# Provide exactly one of: locations_df, locations_dict, or locations_tuple (these are just different ways of representing
# the same thing)
locations_df = pd.DataFrame([
    # minimal columns: id, act_type, x, y
    # optional: name, potentials (plural, one per possible activity type at this location, set to 0 if not specified)
    {"activities": "work; business; leisure", "id": "1", "x": 15.0, "y": 13.0, "name": "Business Factory"},
    {"activities": "leisure", "id": "2", "x": 10.0, "y": 10.0, "potentials": 100000.0, "name": "Central Park"},
    {"activities": "education; sports", "id": "3", "x": 10.0, "y": 10.0, "potentials": "5000.0; 60", "name": "Big School"},
])

locations_dict = {
    "work": {
        "1": {"coordinates": [15.0, 13.0], "name": "Business Factory"},
    },
    "business": {
        "1": {"coordinates": [15.0, 13.0], "name": "Business Factory"},
    },
    "leisure": {
        "1": {"coordinates": [15.0, 13.0], "name": "Business Factory"},
        "2": {"coordinates": [10.0, 10.0], "potential": 100000.0, "name": "Central Park"}, # potential, singular
    },
    "education": {
        "3": {"coordinates": [10.0, 10.0], "potential": 5000.0, "name": "Big School"},
    },
    "sports": {
        "3": {"coordinates": [10.0, 10.0], "potential": 60.0, "name": "Big School"},
    },
}

locations_tuple = (
    {
        "work":      np.array(["1"], dtype=object),
        "business":  np.array(["1"], dtype=object),
        "leisure":   np.array(["1", "2"], dtype=object),
        "education": np.array(["3"], dtype=object),
        "sports":    np.array(["3"], dtype=object),
    },
    {
        "work":      np.array([[15.0, 13.0]], dtype=float),
        "business":  np.array([[15.0, 13.0]], dtype=float),
        "leisure":   np.array([[15.0, 13.0], [10.0, 10.0]], dtype=float),
        "education": np.array([[10.0, 10.0]], dtype=float),
        "sports":    np.array([[10.0, 10.0]], dtype=float),
    },
    {
        "work":      np.array([0], dtype=float),
        "business":  np.array([0], dtype=float),
        "leisure":   np.array([0, 100000.0], dtype=float),
        "education": np.array([5000.0], dtype=float),
        "sports":    np.array([60.0], dtype=float),
    },
)

# 2) Create a runner context
ctx = cs.setup(
    locations_df=locations_df,  # or locations_dict= or locations_tuple=...
    # --- optional parameters ---
    # solver="carla",           # defaults to "carla"
    # parameters={              # parameters for the solver (uses default values if not specified)
    #     "number_of_branches": 50,
    #     "candidates_complex_case": 100,
    #     "candidates_two_leg_case": 40,
    #     "anchor_strategy": "lower_middle",  # or "upper_middle", "start", "end" (first / last placed activity)
    #     "selection_strategy_complex_case": "top_n_spatial_downsample",
    #     "selection_strategy_two_leg_case": "top_n",
    #     "max_iterations_complex_case": 100,
    # },
    # rng_seed=42,                       # or pass a numpy Generator
    # scorer=cs.Scorer(mode="geometric"),# scoring mode, see "Scoring" below (default: geometric)
    # selector=cs.Selector(),            # uses default selector if not specified
    # progress=tqdm,                     # for progress bars, use your own if you want, no progress bars shown if not specified
    # visualizer=None,                   # "out/maps" creates a default Visualizer(savedir="out/maps"), or pass CustomVisualizer()
    # visualizer_crs=25832,              # source CRS of your coordinates when visualizer is a path (default: EPSG:25832)
)

# 3) Input plans. Minimum required columns:
#    unique_person_id, unique_leg_id, to_act_type, distance_meters, from_x, from_y, to_x, to_y
plans_df = pd.DataFrame([
    {"unique_person_id": "p1", "unique_leg_id": "p1-1", "to_act_type": "work", "distance_meters": 5000,
     "from_x": 10.0, "from_y": 10.0, "to_x": float("nan"), "to_y": float("nan")},
    {"unique_person_id": "p1", "unique_leg_id": "p1-2", "to_act_type": "home", "distance_meters": 4900,
     "from_x": float("nan"), "from_y": float("nan"), "to_x": 300.0, "to_y": 350.4},
])

# 4) Solve
result_df, result_plans, valid = cs.solve(ctx=ctx, plans_df=plans_df)

print(valid)
print(result_df)
print(result_plans)

```

## Returns
A tuple of three elements (in order):
- **`result_df`**: `pandas.DataFrame` (always returned). Placed plans in same df format as input plans.
- **`result_plans`**: `SegmentedPlans` (`frozendict[str, tuple[Segment, ...]]`) or `None`. Results in the internal `SegmentedPlans` (may be useful, else just ignore).
- **`valid`**: `bool`. Whether the output validation succeeded.

## Scoring

Candidate locations are ranked by a **`Scorer`** (higher score = better). It combines two signals:

- **distance deviation** — how far a candidate is from the geometrically ideal point given the leg distances, and
- **potential** — the location's attractiveness/capacity (the `potential(s)` you provide with each location).

Pick which signal(s) drive placement via the `mode` argument, then pass the scorer to `setup`:

```python
import chainsolvers as cs

# Geometry only (default): potentials are ignored.
cs.setup(..., scorer=cs.Scorer(mode="geometric"))

# Potential only: geometry is ignored.
cs.setup(..., scorer=cs.Scorer(mode="potential"))

# Weighted blend of both.
cs.setup(..., scorer=cs.Scorer(mode="combined", pot_weight=1.0, dist_dev_weight=1.0))
```

| mode | score | uses potentials | uses geometry |
|------|-------|:---------------:|:-------------:|
| `"geometric"` *(default)* | `-dist_dev_weight * dist_deviations` | ✗ | ✓ |
| `"potential"` | `pot_weight * potentials` | ✓ | ✗ |
| `"combined"` | `pot_weight * potentials - dist_dev_weight * dist_deviations` | ✓ | ✓ |

> **Note on `combined`:** potentials and distance deviations are on different scales (e.g. arbitrary
> attractiveness units vs. metres), so tune `pot_weight` / `dist_dev_weight` for your data (or pre-scale
> your potentials). Scores are intentionally left un-normalised because the solver sums per-segment scores
> as it recurses; normalising would make them non-additive across the chain.

### Per-activity-type weights

With `activity_weights` the global `pot_weight` / `dist_dev_weight` pair can be overridden per activity type:

```python
cs.setup(..., solver="carla", scorer=cs.Scorer(
    mode="combined", pot_weight=1.0, dist_dev_weight=1.0,
    activity_weights={"shopping": {"pot_weight": 0.5, "dist_dev_weight": 4.0}},
))
```

**Objective.** A segment runs between two fixed locations (e.g. home and work); the solver places every
activity in between. The final score of a placed segment is

```
  sum over placed activities a :  pot_weight(type of a) * attr(potential of a)
- sum over legs l              :  dist_dev_weight(charged type of l) * | straight-line length of l - distance of l |
```

- `pot_weight` belongs to the **activity**: each placed activity uses its own type's weight.
- `dist_dev_weight` belongs to the **leg**: a leg is charged at the weight of its **destination** type if the
  solver places that activity, else (the leg ends at the fixed end of the segment) at the weight of its
  **origin** type. A leg between two fixed locations has no free activity, keeps the global weight and is
  never scored. Example `home -> shop -> leisure -> home`: `home->shop` at shop's weight, `shop->leisure` and
  `leisure->home` at leisure's weight.
- Every leg is charged exactly once. The rule depends only on the segment, not on CARLA's recursion, so the
  same placement gets the same score under every `anchor_strategy` and for any segment length (equal
  mathematically, up to floating-point rounding). One pre-existing exception, only without
  `activity_weights` (None or `{}`), kept so those scores stay bitwise unchanged: when CARLA's ring search for
  an internal anchor finds candidates without widening the rings, the one-leg sides of that anchor are not
  charged (their deviation is below 0.01 m there by construction). With `activity_weights` they are charged.

**What is leg-exact and what is a heuristic.**

- Leg-exact: the score CARLA keeps and sums for a placement (and returns from `solve_segment`), and the
  score of every two-leg step (each of its two legs at its own leg weight), which is what `carla_sample`
  samples from for the last activity placed in a sub-segment.
- Heuristic: for segments of 3+ legs CARLA first picks an internal anchor before its neighbours are placed.
  It ranks (`carla`) or samples (`carla_sample`) anchor candidates by how far they lie outside the
  reachable distance band of each side; that band deviation spans several legs whose split is not known
  yet, so it is charged at the **smallest** `dist_dev_weight` among that side's legs (a lower bound of
  what those legs will be charged; a one-leg side is exact). This only steers candidate selection; the
  kept score is recomputed leg-exactly.
- Without `activity_weights` (`None` or `{}`) all weights are equal and the scores are bitwise the ones of
  the single-weight formula: placements and scores are unchanged.

**Rules for the mapping.**

- Every entry must hold **both** `pot_weight` and `dist_dev_weight` (finite numbers >= 0; no bool or string values).
  Keys are activity type names (non-empty strings, no surrounding whitespace). The scorer keeps a read-only
  copy (nested `frozendict`), so it can be pickled (e.g. sent to worker processes) and deep-copied.
- `setup` raises if a key is not one of your location types (a typo would otherwise never apply).
- Types without an entry use the global pair.
- Only the CARLA family (`carla`, `carla_sample`) applies the overrides. The DP/MILP solvers (`dp_*`, `milp`)
  raise a `ValueError` at setup if the scorer has non-empty `activity_weights`.

### Custom scorers and selectors

You can also pass any object exposing a compatible `score(*, potentials=None, dist_deviations=None)` method,
and likewise a custom `selector`. Two optional keywords carry the per-activity information:

- `act_type` — the type of the activity being placed;
- `deviation_act_types` — with it, `dist_deviations` is a `(k, m)` array with one column per leg (or per
  envelope) deviation, and `deviation_act_types[j]` is the type column `j` is charged at (a tuple of types
  means "the smallest weight among these types"). Without it, the scorer receives the summed 1-D deviation.

An explicit parameter list wins. The solver passes a keyword if your `score` names it as a parameter that
can be passed by keyword (positional-or-keyword or keyword-only), and does not pass it if `score` names it
only positionally or does not name it at all. Only a `score(**kwargs)` that does not name the keyword is asked
for an explicit opt-in, `accepts_act_type = True` / `accepts_deviation_act_types = True`, declared on the class
that defines that `score` (or set on the instance). A forwarding wrapper cannot vouch for its delegate, so
without its own declaration it is called with the legacy keywords. Inherited flags do not count: a subclass of
`cs.Scorer` that overrides `score`, with the old `score(*, potentials, dist_deviations)` signature or with a
`score(**kwargs)` that does not declare the flags itself, is called the old way. `cs.Scorer` itself names both
keywords in its signature. The signature is inspected once per scorer; a `TypeError` raised inside `score` is never
retried. Existing scorers keep working unchanged; they just cannot use per-activity weights. This is logged
once per scorer, at INFO, or at WARNING if the scorer has non-empty `activity_weights`: such a scorer gets the
summed deviation charged at the placed activity's type, which is the recursion-dependent objective.
`cs.Scorer`, `cs.Selector`, and `cs.ScoreMode` are exported from the package.


