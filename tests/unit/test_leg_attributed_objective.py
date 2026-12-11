"""End-to-end checks of the leg-attributed objective of the CARLA family with per-activity weights.

The objective a placement is scored with (README "Per-activity-type weights"):

    sum over placed activities a:  pot_weight(type(a)) * attr(potential(a))
  - sum over legs l:               dist_dev_weight(weight_type(l)) * | ||to(l) - from(l)|| - distance(l) |

where ``weight_type(l)`` is the type of the leg's DESTINATION if the solver places it, else (the leg
ends at the fixed end of the segment) the type of its ORIGIN. The expected values below are computed
from that definition directly, independent of the solver's recursion, so the same fixed placement
must score the same under every anchor strategy and segment length.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chainsolvers import Scorer, Selector, run
from chainsolvers.locations import Locations
from chainsolvers.solvers.carla import Carla, CarlaSample
from chainsolvers.types import Leg

GLOBAL_PAIR = (1.0, 1.0)  # (pot_weight, dist_dev_weight)
WEIGHTS = {
    "shop": {"pot_weight": 0.5, "dist_dev_weight": 4.0},
    "leisure": {"pot_weight": 2.0, "dist_dev_weight": 0.25},
    "errand": {"pot_weight": 1.5, "dist_dev_weight": 1.75},
    # "work" has no entry: the global pair applies
}
# "end" anchors the last placed activity (it crashed on d8d8ae7, see test_end_anchor_strategy_*).
STRATEGIES = ("lower_middle", "upper_middle", "start", "end")
HOME = (0.0, 0.0)
CHAINS = {
    "2-leg": (["shop", "home"], [400.0, 650.0]),
    "3-leg": (["shop", "leisure", "home"], [450.0, 700.0, 600.0]),
    "4-leg": (["shop", "leisure", "errand", "home"], [450.0, 520.0, 610.0, 380.0]),
    "5-leg": (["work", "shop", "leisure", "errand", "home"], [1100.0, 450.0, 520.0, 610.0, 380.0]),
}


def _scorer(attr_transform="linear"):
    return Scorer("combined", pot_weight=GLOBAL_PAIR[0], dist_dev_weight=GLOBAL_PAIR[1],
                  attr_transform=attr_transform,
                  activity_weights=WEIGHTS)


def _pair(act_type):
    entry = WEIGHTS.get(act_type)
    return GLOBAL_PAIR if entry is None else (entry["pot_weight"], entry["dist_dev_weight"])


def _leg_weight_type(types, i):
    """Ruling, written out independently: destination type if free, else origin type."""
    n = len(types)
    return types[i] if i < n - 1 else types[n - 2]


def _attr(p, transform):
    if transform == "linear":
        return p
    if transform == "log":
        return math.log(max(p, 1e-9))
    raise ValueError(transform)


def expected_objective(types, distances, start, end, placed_coords, placed_pots, transform="linear"):
    n = len(distances)
    points = [tuple(start), *[tuple(c) for c in placed_coords], tuple(end)]
    total = 0.0
    for t, p in zip(types[:-1], placed_pots):
        total += _pair(t)[0] * _attr(p, transform)
    for i, d in enumerate(distances):
        dev = abs(math.dist(points[i], points[i + 1]) - d)
        total -= _pair(_leg_weight_type(types, i))[1] * dev
    return total


def _segment(types, distances, start=HOME, end=HOME):
    n = len(distances)
    return tuple(
        Leg(unique_leg_id=f"l{k}", distance=float(distances[k]),
            from_location=np.array(start, dtype=float) if k == 0 else None,
            to_location=np.array(end, dtype=float) if k == n - 1 else None,
            to_act_type=types[k])
        for k in range(n)
    )


def _placed(placed_segment, pot_of_id):
    coords = [leg.to_location for leg in placed_segment[:-1]]
    pots = [pot_of_id[leg.to_act_identifier] for leg in placed_segment[:-1]]
    return coords, pots


# ----------------------------------------------------------------------------------------------
# 1) the same fixed placement gets the same total penalty under every recursion
# ----------------------------------------------------------------------------------------------

FIXED_XY = {"work": (900.0, 650.0), "shop": (300.0, 400.0), "leisure": (700.0, -250.0),
            "errand": (-200.0, 350.0)}
FIXED_POT = {"work": 3.0, "shop": 5.0, "leisure": 2.0, "errand": 7.0}


def _single_candidate_locations():
    return Locations(
        identifiers={t: np.array([f"{t}_0"], dtype=object) for t in FIXED_XY},
        coordinates={t: np.array([xy], dtype=float) for t, xy in FIXED_XY.items()},
        potentials={t: np.array([FIXED_POT[t]]) for t in FIXED_XY},
    )


@pytest.mark.parametrize("transform", ["linear", "log"])
@pytest.mark.parametrize("solver_cls", [Carla, CarlaSample])
@pytest.mark.parametrize("chain", list(CHAINS))
def test_fixed_placement_scores_the_same_under_every_anchor_strategy(solver_cls, chain, transform):
    types, distances = CHAINS[chain]
    pot_of_id = {f"{t}_0": FIXED_POT[t] for t in FIXED_POT}
    scores = {}
    for strategy in STRATEGIES:
        solver = solver_cls(_single_candidate_locations(), _scorer(transform), Selector(),
                            np.random.default_rng(0), anchor_strategy=strategy,
                            candidates_complex_case=1, candidates_two_leg_case=1,
                            number_of_branches=1)
        placed, score = solver.solve_segment(_segment(types, distances))
        assert [leg.to_act_identifier for leg in placed[:-1]] == [f"{t}_0" for t in types[:-1]]
        coords, pots = _placed(placed, pot_of_id)
        expected = expected_objective(types, distances, HOME, HOME, coords, pots, transform)
        assert score == pytest.approx(expected, rel=1e-12, abs=1e-9), strategy
        scores[strategy] = score
    # recursion independence, stated directly
    assert max(scores.values()) - min(scores.values()) < 1e-9, scores


# ----------------------------------------------------------------------------------------------
# 2) for any returned placement, the returned total score IS the objective of that placement
# ----------------------------------------------------------------------------------------------

def _rand_catalog(seed=5, n=120, box=1200.0):
    rng = np.random.default_rng(seed)
    ids, coords, pots = {}, {}, {}
    for t in ("work", "shop", "leisure", "errand"):
        coords[t] = rng.uniform(-box, box, size=(n, 2))
        pots[t] = rng.uniform(0.5, 60.0, size=n)
        ids[t] = np.array([f"{t}_{i}" for i in range(n)], dtype=object)
    return ids, coords, pots


@pytest.mark.parametrize("solver_cls", [Carla, CarlaSample])
@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("chain", list(CHAINS))
def test_returned_score_equals_leg_attributed_objective(solver_cls, strategy, chain):
    types, distances = CHAINS[chain]
    ids, coords, pots = _rand_catalog()
    pot_of_id = {i: p for t in ids for i, p in zip(ids[t], pots[t])}
    solver = solver_cls(Locations(identifiers=ids, coordinates=coords, potentials=pots), _scorer(),
                        Selector(), np.random.default_rng(1), anchor_strategy=strategy)
    placed, score = solver.solve_segment(_segment(types, distances))
    placed_coords, placed_pots = _placed(placed, pot_of_id)
    expected = expected_objective(types, distances, HOME, HOME, placed_coords, placed_pots)
    assert score == pytest.approx(expected, rel=1e-12, abs=1e-9)


# ----------------------------------------------------------------------------------------------
# 3) carla_sample: local candidate probabilities of single steps (not the joint distribution)
# ----------------------------------------------------------------------------------------------

class _RecordingSelector(Selector):
    def __init__(self):
        self.calls = []

    def select(self, scores, num_candidates, strategy="monte_carlo", **kwargs):
        self.calls.append((np.array(scores, dtype=float), strategy,
                           np.array(kwargs.get("coords"), dtype=float)))
        return Selector.select(scores, num_candidates, strategy, **kwargs)


def _softmax(u):
    u = np.asarray(u, dtype=float)
    w = np.exp(u - u.max())
    return w / w.sum()


def _envelope_deviation(coords, center, distances):
    """Distance of each candidate outside the [r_min, r_max] reach of a chain of legs."""
    d = np.asarray(distances, dtype=float)
    r_max = d.sum()
    r_min = max(float(np.max(d - (r_max - d))), 0.0)
    r = np.hypot(coords[:, 0] - center[0], coords[:, 1] - center[1])
    return np.clip(r_min - r, 0, None) + np.clip(r - r_max, 0, None)


def _ring_deviation(coords, center, distance):
    return np.abs(np.hypot(coords[:, 0] - center[0], coords[:, 1] - center[1]) - distance)


@pytest.mark.parametrize("strategy", ["lower_middle", "upper_middle"])
def test_carla_sample_local_step_probabilities(strategy):
    types, distances = CHAINS["3-leg"]          # home -> shop -> leisure -> home
    d0, d1, d2 = distances
    ids, coords, pots = _rand_catalog()
    pot_at = {t: {tuple(c): p for c, p in zip(coords[t], pots[t])} for t in coords}
    sel = _RecordingSelector()
    solver = CarlaSample(Locations(identifiers=ids, coordinates=coords, potentials=pots), _scorer(),
                         sel, np.random.default_rng(3), anchor_strategy=strategy)
    placed, _ = solver.solve_segment(_segment(types, distances))
    shop_xy, leisure_xy = placed[0].to_location, placed[1].to_location
    home = np.array(HOME)
    assert len(sel.calls) == 2 and all(s == "mnl" for _, s, _ in sel.calls)
    (anchor_scores, _, anchor_c), (leaf_scores, _, leaf_c) = sel.calls
    b_shop, b_leis = _pair("shop")[1], _pair("leisure")[1]

    if strategy == "lower_middle":
        # step 1, anchor = shop: start side is the single leg home->shop (leg-exact, shop's beta);
        # end side shop->leisure->home is an envelope: heuristic, smallest beta of its legs
        # (leisure for shop->leisure, leisure for leisure->home as home is fixed).
        pa = np.array([pot_at["shop"][tuple(c)] for c in anchor_c])
        u_anchor = (_pair("shop")[0] * pa - b_shop * _ring_deviation(anchor_c, home, d0)
                    - min(b_leis, b_leis) * _envelope_deviation(anchor_c, home, [d1, d2]))
        # step 2, 2-leg leaf placing leisure between shop and home: both legs leisure's beta
        pl = np.array([pot_at["leisure"][tuple(c)] for c in leaf_c])
        u_leaf = (_pair("leisure")[0] * pl - b_leis * _ring_deviation(leaf_c, shop_xy, d1)
                  - b_leis * _ring_deviation(leaf_c, home, d2))
    else:
        # step 1, anchor = leisure: start side home->shop->leisure is an envelope charged at
        # min(beta_shop, beta_leisure); end side leisure->home is a single leg ending at the fixed
        # home, so it carries the origin's (leisure) beta.
        pa = np.array([pot_at["leisure"][tuple(c)] for c in anchor_c])
        u_anchor = (_pair("leisure")[0] * pa
                    - min(b_shop, b_leis) * _envelope_deviation(anchor_c, home, [d0, d1])
                    - b_leis * _ring_deviation(anchor_c, home, d2))
        # step 2, 2-leg leaf placing shop between home and the placed leisure: home->shop at
        # shop's beta, shop->leisure at LEISURE's beta (its destination is a placed activity).
        ps = np.array([pot_at["shop"][tuple(c)] for c in leaf_c])
        u_leaf = (_pair("shop")[0] * ps - b_shop * _ring_deviation(leaf_c, home, d0)
                  - b_leis * _ring_deviation(leaf_c, leisure_xy, d1))

    np.testing.assert_allclose(_softmax(anchor_scores), _softmax(u_anchor), rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(_softmax(leaf_scores), _softmax(u_leaf), rtol=1e-9, atol=1e-15)


# ----------------------------------------------------------------------------------------------
# 4) no overrides: fixed-seed end-to-end regression against the base commit d8d8ae7
# ----------------------------------------------------------------------------------------------
#
# tests/unit/data/carla_no_override_golden_d8d8ae7.json was produced by running
# _golden_scenario() below with PYTHONPATH pointing at `git archive d8d8ae7 src` (the commit before
# per-activity weights). It pins placements (run.solve) and the bit-exact total score of every
# segment (Carla.solve_segment, float.hex).

GOLDEN = Path(__file__).parent / "data" / "carla_no_override_golden_d8d8ae7.json"
GOLDEN_TYPES = ["work", "shop", "leisure", "errand"]
GOLDEN_SCORERS = {
    "default": dict(mode="combined"),
    "weighted_log1p": dict(mode="combined", pot_weight=0.7, dist_dev_weight=0.3, attr_transform="log1p"),
    "pot_heavy": dict(mode="combined", pot_weight=40.0, dist_dev_weight=0.5),
    "geometric": dict(mode="geometric", dist_dev_weight=2.0),
    # a custom scorer with the old documented signature: the summed-deviation path
    "legacy_custom": "legacy",
}
# "end" crashed on d8d8ae7. "start" recurses unbalanced (30 branches per level is ~30^3 two-leg
# solves on the 5-leg chain), so carla runs it with fewer branches to keep the test fast
# (carla_sample keeps its own default of one branch).
GOLDEN_ANCHORS = {
    "lower_middle": {"anchor_strategy": "lower_middle"},
    "upper_middle": {"anchor_strategy": "upper_middle"},
    "start": {"anchor_strategy": "start", "number_of_branches": 4},
}


class _GoldenLegacyScorer:
    """Custom scorer with the pre-PR documented signature (no act_type, no deviation columns)."""

    def __init__(self):
        self.inner = Scorer("combined", pot_weight=0.7, dist_dev_weight=0.3)

    def score(self, *, potentials=None, dist_deviations=None):
        return self.inner.score(potentials=potentials, dist_deviations=dist_deviations)


def _golden_catalog():
    rng = np.random.default_rng(20261211)
    ids, coords, pots = {}, {}, {}
    for t in GOLDEN_TYPES:
        coords[t] = rng.uniform(-3000.0, 3000.0, size=(80, 2))
        pots[t] = rng.uniform(0.5, 20.0, size=80)
        ids[t] = np.array([f"{t}_{i}" for i in range(80)], dtype=object)
    return ids, coords, pots


def _golden_chain(person, act_types, distances, start, end):
    n = len(distances)
    return [{
        "unique_person_id": person, "unique_leg_id": f"{person}_l{k}", "to_act_type": act_types[k],
        "distance_meters": float(distances[k]),
        "from_x": start[0] if k == 0 else np.nan, "from_y": start[1] if k == 0 else np.nan,
        "to_x": end[0] if k == n - 1 else np.nan, "to_y": end[1] if k == n - 1 else np.nan,
    } for k in range(n)]


def _golden_plans():
    rows = []
    rows += _golden_chain("p2", ["shop", "home"], [900.0, 1100.0], (0.0, 0.0), (0.0, 0.0))
    rows += _golden_chain("p3", ["shop", "leisure", "home"], [800.0, 1200.0, 1000.0],
                          (100.0, -200.0), (100.0, -200.0))
    rows += _golden_chain("p5", ["work", "shop", "leisure", "errand", "home"],
                          [2000.0, 700.0, 900.0, 600.0, 1500.0], (-500.0, 300.0), (-500.0, 300.0))
    rows += _golden_chain("p4", ["leisure", "errand", "shop", "work"],
                          [1200.0, 500.0, 800.0, 1700.0], (0.0, 0.0), (1500.0, 800.0))
    return pd.DataFrame(rows)


def _golden_segments():
    df = _golden_plans()
    out = []
    for pid, g in df.groupby("unique_person_id", sort=True):
        g = g.reset_index(drop=True)
        n = len(g)
        out.append((pid, tuple(
            Leg(unique_leg_id=r.unique_leg_id, distance=float(r.distance_meters),
                from_location=np.array([r.from_x, r.from_y]) if k == 0 else None,
                to_location=np.array([r.to_x, r.to_y]) if k == n - 1 else None,
                to_act_type=r.to_act_type)
            for k, r in g.iterrows()
        )))
    return out


def _golden_scenario(extra_scorer_kwargs=None):
    extra = extra_scorer_kwargs or {}
    out = {}
    for solver in ("carla", "carla_sample"):
        for anchor, parameters in GOLDEN_ANCHORS.items():
            for sname, skw in GOLDEN_SCORERS.items():
                def ctx():
                    scorer = _GoldenLegacyScorer() if skw == "legacy" else Scorer(**skw, **extra)
                    return run.setup(locations_tuple=_golden_catalog(), solver=solver,
                                     parameters={k: v for k, v in parameters.items()
                                                 if solver == "carla" or k != "number_of_branches"},
                                     scorer=scorer, rng_seed=4242)
                rdf, _, valid = run.solve(ctx=ctx(), plans_df=_golden_plans())
                assert valid
                ids = [str(x) for x in rdf.sort_values("unique_leg_id").to_act_identifier.tolist()]
                c = ctx()
                seg_out = {}
                for pid, seg in _golden_segments():
                    placed, score = c.solver.solve_segment(seg)
                    seg_out[pid] = [[str(leg.to_act_identifier) for leg in placed], float(score).hex()]
                out[f"{solver}|{anchor}|{sname}"] = {"ids": ids, "segments": seg_out}
    return out


@pytest.mark.parametrize("activity_weights", [None, {}], ids=["none", "empty"])
def test_no_override_end_to_end_matches_base_commit(activity_weights):
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    kwargs = {} if activity_weights is None else {"activity_weights": activity_weights}
    assert _golden_scenario(kwargs) == golden


if __name__ == "__main__":  # regenerate the golden file (only against the base commit!)
    print(json.dumps(_golden_scenario(), indent=1))


# ----------------------------------------------------------------------------------------------
# 5) the "end" anchor strategy (crashed on d8d8ae7) and unknown strategies
# ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("n_legs", [3, 4, 5, 6])
def test_end_anchor_strategy_anchors_the_last_placed_activity(n_legs):
    solver = Carla(_single_candidate_locations(), _scorer(), Selector(), np.random.default_rng(0),
                   anchor_strategy="end")
    # mirror image of "start" (index 0): the last activity placed by the solver
    assert solver._get_anchor_index(n_legs) == n_legs - 2


def test_unknown_anchor_strategy_is_rejected_at_construction():
    with pytest.raises(ValueError, match="anchor_strategy"):
        Carla(_single_candidate_locations(), _scorer(), Selector(), np.random.default_rng(0),
              anchor_strategy="middle")


# ----------------------------------------------------------------------------------------------
# 6) no-expansion ring hit: one-leg sides are charged on the weighted path, whatever the beta
# ----------------------------------------------------------------------------------------------
#
# The KD-tree ring test and np.hypot need not round identically: a point can be accepted on the
# zero-width ring of radius R around the origin (found without widening, iterations == 0) while
# |hypot(point) - R| is one ulp (2.27e-13 m at ~1030 m). With beta = 1e15 that is a penalty of
# about 227. The reviewer's point is used; R is set one ulp above its hypot here, because whether
# the platform's own hypot lands exactly on the reviewer's R varies (it does in the eqasim env), and
# the ring search outcome is pinned below, so the case does not depend on platform rounding.

BOUNDARY_POINT = np.array([433.7182218093231, 934.0884899637416])
BOUNDARY_RADIUS = float(np.nextafter(np.hypot(*BOUNDARY_POINT), np.inf))


def _boundary_overlap(scorer, monkeypatch):
    locs = Locations(identifiers={"shop": np.array(["shop_0"], dtype=object)},
                     coordinates={"shop": BOUNDARY_POINT[None, :].copy()},
                     potentials={"shop": np.array([3.0])})
    # pin the "found without widening" outcome, independent of the platform's rounding
    monkeypatch.setattr(locs, "get_overlapping_rings_candidates",
                        lambda *a, **k: ((np.array(["shop_0"], dtype=object),
                                          BOUNDARY_POINT[None, :].copy(), np.array([3.0])), 0))
    end = np.array([1500.0, 0.0])
    _, _, _, scores = locs.get_best_overlap_candidates(
        act_type="shop", start_coord=np.array([0.0, 0.0]), end_coord=end,
        distances_start_to_act=np.array([BOUNDARY_RADIUS]),
        distances_act_to_end=np.array([700.0, 900.0]),     # envelope [200, 1600] contains the point
        scorer=scorer, selector=Selector(), selection_strategy="top_n",
        start_leg_act_types=("shop",), end_leg_act_types=("leisure", "leisure"),
    )
    return float(scores[0])


def test_no_expansion_hit_charges_one_leg_side_on_weighted_path(monkeypatch):
    beta = 1e15
    scorer = Scorer("combined", activity_weights={"shop": {"pot_weight": 2.0, "dist_dev_weight": beta}})
    dev = abs(float(np.hypot(*BOUNDARY_POINT)) - BOUNDARY_RADIUS)
    assert dev > 0.0                                   # the premise of the boundary case
    expected = 2.0 * 3.0 - beta * dev                  # the end side has two legs: not charged here
    assert _boundary_overlap(scorer, monkeypatch) == pytest.approx(expected, rel=1e-12)
    assert abs(expected - 6.0) > 100.0                 # the penalty is not negligible at this beta


def test_no_expansion_hit_keeps_the_old_shortcut_without_overrides(monkeypatch):
    # unweighted path: bitwise d8d8ae7, the one-leg side is not charged at iterations == 0
    for aw in (None, {}):
        scorer = Scorer("combined", pot_weight=2.0, dist_dev_weight=1e15, activity_weights=aw)
        assert _boundary_overlap(scorer, monkeypatch) == 6.0
