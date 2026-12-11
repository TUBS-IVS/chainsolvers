import copy
import pickle

import numpy as np
import pandas as pd
import pytest
from frozendict import frozendict

from chainsolvers import Scorer, Selector, run
from chainsolvers.locations import Locations

POTS = np.array([0.0, 1.0, 2.5, 40.0, 1000.0])
DDEV = np.array([0.0, 3.0, 12.5, 100.0, 7.25])
ALL_MODES = ("geometric", "potential", "combined")
ALL_TRANSFORMS = ("linear", "none", "log1p", "log")


class _PinnedBaseScorer:
    """Frozen copy of Scorer.score/_attr from the pinned base commit d8d8ae7
    (``git show d8d8ae7:src/chainsolvers/scoring_selection.py``), the reference for
    "no activity_weights scores exactly as before"."""

    def __init__(self, mode, pot_weight, dist_dev_weight, attr_transform):
        self.mode = mode
        self.pot_weight = float(pot_weight)
        self.dist_dev_weight = float(dist_dev_weight)
        self.attr_transform = str(attr_transform)

    def _attr(self, potentials):
        p = np.asarray(potentials, dtype=float)
        if self.attr_transform in ("linear", "none"):
            return p
        if self.attr_transform == "log":
            return np.log(np.maximum(p, 1e-9))
        return np.log1p(p)

    def score(self, *, potentials=None, dist_deviations=None):
        if self.mode == "geometric":
            return -self.dist_dev_weight * np.asarray(dist_deviations, dtype=float)
        if self.mode == "potential":
            return self.pot_weight * self._attr(potentials)
        return (
            self.pot_weight * self._attr(potentials)
            - self.dist_dev_weight * np.asarray(dist_deviations, dtype=float)
        )


def test_activity_weights_override_globals():
    scorer = Scorer(
        "combined",
        pot_weight=2.0,
        dist_dev_weight=1.0,
        activity_weights={
            "shop": {"pot_weight": 0.5, "dist_dev_weight": 4.0},
            "visit": {"pot_weight": 2.0, "dist_dev_weight": 3.0},
        },
    )
    # type with an entry: its own pair
    np.testing.assert_array_equal(
        scorer.score(potentials=POTS, dist_deviations=DDEV, act_type="shop"),
        0.5 * POTS - 4.0 * DDEV,
    )
    # second type with its own pair (pot_weight happens to equal the global one)
    np.testing.assert_array_equal(
        scorer.score(potentials=POTS, dist_deviations=DDEV, act_type="visit"),
        2.0 * POTS - 3.0 * DDEV,
    )
    # type without an entry and no act_type: global pair
    global_scores = 2.0 * POTS - 1.0 * DDEV
    np.testing.assert_array_equal(
        scorer.score(potentials=POTS, dist_deviations=DDEV, act_type="work"), global_scores
    )
    np.testing.assert_array_equal(
        scorer.score(potentials=POTS, dist_deviations=DDEV), global_scores
    )
    # the override also applies in the single-signal modes
    geo = Scorer("geometric", activity_weights={"shop": {"pot_weight": 1.0, "dist_dev_weight": 4.0}})
    np.testing.assert_array_equal(
        geo.score(dist_deviations=DDEV, act_type="shop"), -4.0 * DDEV
    )
    pot = Scorer("potential", attr_transform="log1p",
                 activity_weights={"shop": {"pot_weight": 3.0, "dist_dev_weight": 1.0}})
    np.testing.assert_array_equal(
        pot.score(potentials=POTS, act_type="shop"), 3.0 * np.log1p(POTS)
    )


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("transform", ALL_TRANSFORMS)
def test_no_activity_weights_is_identical(mode, transform):
    kwargs = dict(pot_weight=1.7, dist_dev_weight=0.3, attr_transform=transform)
    expected = _PinnedBaseScorer(mode, 1.7, 0.3, transform).score(
        potentials=POTS, dist_deviations=DDEV)
    variants = {
        "none": Scorer(mode, **kwargs),
        "none_explicit": Scorer(mode, activity_weights=None, **kwargs),
        "empty": Scorer(mode, activity_weights={}, **kwargs),
        "other_type_only": Scorer(
            mode, activity_weights={"shop": {"pot_weight": 9.0, "dist_dev_weight": 9.0}}, **kwargs
        ),
    }
    for name, scorer in variants.items():
        plain = scorer.score(potentials=POTS, dist_deviations=DDEV)
        with_type = scorer.score(potentials=POTS, dist_deviations=DDEV, act_type="leisure")
        # bitwise equal to the documented formula, to the call without act_type
        assert plain.tobytes() == expected.tobytes(), name
        assert with_type.tobytes() == plain.tobytes(), name


@pytest.mark.parametrize("partial", [{"pot_weight": 1.0}, {"dist_dev_weight": 1.0}])
def test_partial_activity_weight_entry_raises(partial):
    # an entry must hold BOTH weights: no silent fallback to the global value
    with pytest.raises(ValueError, match="both"):
        Scorer(activity_weights={"shop": partial})


_OK = {"pot_weight": 1.0, "dist_dev_weight": 1.0}


@pytest.mark.parametrize("bad_value", [
    -0.1, float("nan"), float("inf"), float("-inf"),
    True, False,            # bool is an int subclass but never a weight
    "0.5", None, [1.0], b"1",
])
@pytest.mark.parametrize("key", ["pot_weight", "dist_dev_weight"])
def test_invalid_weight_values_raise(key, bad_value):
    entry = dict(_OK)
    entry[key] = bad_value
    with pytest.raises(ValueError):
        Scorer(activity_weights={"shop": entry})


@pytest.mark.parametrize("good_value", [0, 0.0, 3, 2.5, np.float64(2.0), np.int64(2)])
def test_numeric_weight_values_accepted(good_value):
    sc = Scorer(activity_weights={"shop": {"pot_weight": good_value, "dist_dev_weight": good_value}})
    assert sc.activity_weights["shop"]["pot_weight"] == float(good_value)


@pytest.mark.parametrize("bad_top", [[("shop", _OK)], "shop", 1.0, ["shop"]])
def test_non_mapping_top_level_raises(bad_top):
    with pytest.raises(ValueError):
        Scorer(activity_weights=bad_top)


@pytest.mark.parametrize("bad_entry", [1.0, "x", None, [("pot_weight", 1.0)], {}])
def test_non_mapping_or_empty_entry_raises(bad_entry):
    with pytest.raises(ValueError):
        Scorer(activity_weights={"shop": bad_entry})


def test_unknown_entry_key_raises():
    with pytest.raises(ValueError):
        Scorer(activity_weights={"shop": {"pot_weigth": 1.0, **_OK}})  # typo'd extra key
    with pytest.raises(ValueError):
        Scorer(activity_weights={"shop": {"pot_weigth": 1.0, "dist_dev_weight": 1.0}})


@pytest.mark.parametrize("bad_key", [None, 1, "", " ", " shop", "shop ", "\tshop", ("shop",)])
def test_activity_type_keys_must_be_clean_non_empty_strings(bad_key):
    with pytest.raises(ValueError):
        Scorer(activity_weights={bad_key: dict(_OK)})


def test_activity_weights_are_read_only_copy():
    src = {"shop": {"pot_weight": 2.0, "dist_dev_weight": 3.0}}
    sc = Scorer(activity_weights=src)
    # later mutation of the caller's dict cannot bypass validation or change the scorer
    src["shop"]["pot_weight"] = -5.0
    src["bad key"] = {"pot_weight": 1.0}
    assert sc.activity_weights["shop"]["pot_weight"] == 2.0
    assert "bad key" not in sc.activity_weights
    # the stored mapping (and every entry) is read-only
    with pytest.raises(TypeError):
        sc.activity_weights["work"] = dict(_OK)
    with pytest.raises(TypeError):
        sc.activity_weights["shop"]["pot_weight"] = -1.0
    with pytest.raises(TypeError):
        del sc.activity_weights["shop"]
    assert isinstance(sc.activity_weights, frozendict)
    assert isinstance(sc.activity_weights["shop"], frozendict)
    assert Scorer().activity_weights == {}


class _RecordingScorer:
    """Delegates to a real Scorer and records the act_type of every score() call."""

    def __init__(self):
        self.inner = Scorer("combined", pot_weight=1.0, dist_dev_weight=1.0)
        self.act_types = []

    def score(self, *, potentials=None, dist_deviations=None, act_type=None):
        self.act_types.append(act_type)
        return self.inner.score(potentials=potentials, dist_deviations=dist_deviations)


def _grid_locations():
    xs, ys = np.meshgrid(np.arange(0.0, 11.0, 1.0), np.arange(-5.0, 6.0, 1.0))
    coords = np.column_stack([xs.ravel(), ys.ravel()]).astype(float)
    ids = np.array([f"s{i}" for i in range(len(coords))], dtype=object)
    pots = np.ones(len(coords))
    return Locations(
        identifiers={"shop": ids},
        coordinates={"shop": coords},
        potentials={"shop": pots},
    )


def test_locations_pass_act_type_to_scorer():
    locs = _grid_locations()
    selector = Selector()
    start = np.array([0.0, 0.0])
    end = np.array([10.0, 0.0])

    rec = _RecordingScorer()
    locs.get_best_circle_intersection_locations(
        act_type="shop", start_coord=start, end_coord=end,
        dist_start_to_act=6.0, dist_act_to_end=6.0,
        min_candidates=4, sel_candidates=1,
        scorer=rec, selector=selector, selection_strategy="top_n",
    )
    assert rec.act_types == ["shop"]

    rec = _RecordingScorer()
    locs.get_best_overlap_candidates(
        act_type="shop", start_coord=start, end_coord=end,
        distances_start_to_act=np.array([4.0, 3.0]),
        distances_act_to_end=np.array([4.0, 3.0]),
        min_candidates=4, sel_candidates=1,
        scorer=rec, selector=selector, selection_strategy="top_n",
    )
    # temp and permanent scores: two calls, both with the segment's act_type
    assert rec.act_types == ["shop", "shop"]


# Every registered solver must be classified: the CARLA family applies per-activity weights,
# the DP/MILP solvers refuse them. A new solver fails test_every_registered_solver_is_classified
# until it is put in one of the lists (and, if it scores, wired to act_type).
ACCEPTING_SOLVERS = ["carla", "carla_sample"]
# carla_plus is an unimplemented stub: it cannot even be set up (its config handling raises) and
# solve() raises NotImplementedError, so it never scores. Re-classify it when it is implemented.
STUB_SOLVERS = ["carla_plus"]
REJECTING_SOLVERS = ["dp_full", "dp_rings", "dp_carla", "dp_rings_refine", "dp_carla_refine",
                     "dp_carla_pot", "dp_sample", "milp"]
_WEIGHTS = {"shop": {"pot_weight": 1.0, "dist_dev_weight": 2.0}}


def _two_type_locations():
    ids = {"shop": np.array(["a", "b"], dtype=object), "work": np.array(["c", "d"], dtype=object)}
    coords = {t: np.array([[1.0, 0.0], [2.0, 0.0]]) for t in ids}
    pots = {t: np.ones(2) for t in ids}
    return ids, coords, pots


def test_every_registered_solver_is_classified():
    lists = [ACCEPTING_SOLVERS, REJECTING_SOLVERS, STUB_SOLVERS]
    assert sum(len(x) for x in lists) == len(set().union(*lists)), "a solver is in two lists"
    assert set(run.SOLVER_REGISTRY) == set().union(*lists)


@pytest.mark.parametrize("solver", REJECTING_SOLVERS)
def test_dp_solvers_reject_activity_weights(solver):
    loc = _two_type_locations()
    with pytest.raises(ValueError, match="CARLA"):
        run.setup(locations_tuple=loc, solver=solver,
                  scorer=Scorer("combined", activity_weights=_WEIGHTS), rng_seed=1)
    # empty / None map keeps today's behaviour: the solver is built
    for ok in (None, {}):
        run.setup(locations_tuple=loc, solver=solver,
                  scorer=Scorer("combined", activity_weights=ok), rng_seed=1)


@pytest.mark.parametrize("solver", ACCEPTING_SOLVERS)
def test_carla_family_accepts_activity_weights(solver):
    run.setup(locations_tuple=_two_type_locations(), solver=solver,
              scorer=Scorer("combined", activity_weights=_WEIGHTS), rng_seed=1)


def test_setup_rejects_activity_weights_for_unknown_location_types():
    weights = {"shop": dict(_OK), "shopp": dict(_OK), "visit": dict(_OK)}
    with pytest.raises(ValueError) as exc:
        run.setup(locations_tuple=_two_type_locations(), solver="carla",
                  scorer=Scorer("combined", activity_weights=weights), rng_seed=1)
    msg = str(exc.value)
    assert "shopp" in msg and "visit" in msg          # the unknown keys
    assert "shop'" in msg and "work" in msg           # the known location types
    # a scorer without activity_weights (or a custom one) is not affected
    run.setup(locations_tuple=_two_type_locations(), solver="carla", rng_seed=1)


# ----------------------------------------------------------------------------------------
# solver level (run.setup / run.solve)
# ----------------------------------------------------------------------------------------

def _typed_grid(pots_by_type):
    xs = np.arange(-10.0, 60.0 + 1e-9, 5.0)
    ys = np.arange(-30.0, 30.0 + 1e-9, 5.0)
    grid = np.array([[x, y] for x in xs for y in ys], dtype=float)
    ids = {t: np.array([f"{t}_{i}" for i in range(len(grid))], dtype=object) for t in pots_by_type}
    coords = {t: grid.copy() for t in pots_by_type}
    pots = {t: np.full(len(grid), float(c)) for t, c in pots_by_type.items()}
    return ids, coords, pots


def _chain(person, act_types, distances, start=(0.0, 0.0), end=(50.0, 0.0)):
    n = len(distances)
    return [{
        "unique_person_id": person, "unique_leg_id": f"{person}_l{k}", "to_act_type": act_types[k],
        "distance_meters": float(distances[k]),
        "from_x": start[0] if k == 0 else np.nan, "from_y": start[1] if k == 0 else np.nan,
        "to_x": end[0] if k == n - 1 else np.nan, "to_y": end[1] if k == n - 1 else np.nan,
    } for k in range(n)]


MIXED_TYPES = ["work", "shop", "leisure", "errand", "hotel"]   # 5 legs, 4 placed activities
POT_OF_TYPE = {"work": 1.0, "shop": 2.0, "leisure": 3.0, "errand": 4.0}
MIXED_DISTANCES = [12.0, 10.0, 11.0, 10.0, 12.0]


class _TypeCheckingScorer:
    """Real Scorer that records (act_type, potentials) of every call. Each location type has a
    constant potential, so the potentials identify the type of the candidates being scored."""

    def __init__(self):
        self.inner = Scorer("combined", pot_weight=1.0, dist_dev_weight=1.0)
        self.calls = []

    def score(self, *, potentials=None, dist_deviations=None, act_type=None):
        self.calls.append((act_type, np.unique(potentials)))
        return self.inner.score(potentials=potentials, dist_deviations=dist_deviations,
                                act_type=act_type)


def test_carla_sample_passes_placed_activity_type_on_mixed_chain():
    scorer = _TypeCheckingScorer()
    ctx = run.setup(locations_tuple=_typed_grid(POT_OF_TYPE), solver="carla_sample",
                    scorer=scorer, rng_seed=7)
    df = pd.DataFrame(_chain("p", MIXED_TYPES, MIXED_DISTANCES))
    rdf, _, valid = run.solve(ctx=ctx, plans_df=df)
    assert valid
    assert len(scorer.calls) >= 4
    for act_type, pots in scorer.calls:
        assert act_type is not None
        assert len(pots) == 1 and pots[0] == POT_OF_TYPE[act_type], (act_type, pots)
    assert {t for t, _ in scorer.calls} == set(POT_OF_TYPE)       # every placed type was scored
    # and the placements really are of the requested types
    placed = rdf.loc[rdf.to_act_identifier.notna(), "to_act_identifier"].str.rsplit("_", n=1).str[0]
    assert list(placed) == MIXED_TYPES[:4]


class _LegacyScorer:
    """README signature: score(*, potentials=None, dist_deviations=None), no act_type."""

    def __init__(self):
        self.inner = Scorer("combined", pot_weight=1.0, dist_dev_weight=1.0)
        self.n_calls = 0

    def score(self, *, potentials=None, dist_deviations=None):
        self.n_calls += 1
        return self.inner.score(potentials=potentials, dist_deviations=dist_deviations)


class _KwargsScorer:
    def __init__(self):
        self.inner = Scorer("combined", pot_weight=1.0, dist_dev_weight=1.0)
        self.act_types = []

    def score(self, **kwargs):
        self.act_types.append(kwargs.get("act_type"))
        return self.inner.score(potentials=kwargs["potentials"],
                                dist_deviations=kwargs["dist_deviations"])


@pytest.mark.parametrize("solver", ["carla", "carla_sample"])
def test_legacy_signature_scorer_still_works(solver):
    df = pd.DataFrame(_chain("p", MIXED_TYPES, MIXED_DISTANCES))
    legacy = _LegacyScorer()
    ctx = run.setup(locations_tuple=_typed_grid(POT_OF_TYPE), solver=solver,
                    scorer=legacy, rng_seed=7)
    rdf_legacy, _, valid = run.solve(ctx=ctx, plans_df=df)
    assert valid and legacy.n_calls >= 4
    # same seed, real Scorer: identical placements (the legacy path changes nothing)
    ctx = run.setup(locations_tuple=_typed_grid(POT_OF_TYPE), solver=solver,
                    scorer=Scorer("combined"), rng_seed=7)
    rdf_ref, _, _ = run.solve(ctx=ctx, plans_df=df)
    assert list(rdf_legacy.to_act_identifier) == list(rdf_ref.to_act_identifier)


def test_var_keyword_only_scorer_is_treated_as_legacy():
    # **kwargs alone is no declaration: an opaque wrapper may forward to a delegate that does not
    # accept act_type, so it is called with the legacy keywords only.
    df = pd.DataFrame(_chain("p", MIXED_TYPES, MIXED_DISTANCES))
    sc = _KwargsScorer()
    ctx = run.setup(locations_tuple=_typed_grid(POT_OF_TYPE), solver="carla", scorer=sc, rng_seed=7)
    _, _, valid = run.solve(ctx=ctx, plans_df=df)
    assert valid and sc.act_types and set(sc.act_types) == {None}


class _ForwardingWrapper:
    """Opaque **kwargs wrapper around a scorer with the old documented signature."""

    def __init__(self, delegate):
        self.delegate = delegate

    def score(self, **kwargs):
        return self.delegate.score(**kwargs)


@pytest.mark.parametrize("solver", ["carla", "carla_sample"])
def test_forwarding_kwargs_wrapper_around_legacy_scorer_still_works(solver):
    df = pd.DataFrame(_chain("p", MIXED_TYPES, MIXED_DISTANCES))
    legacy = _LegacyScorer()
    ctx = run.setup(locations_tuple=_typed_grid(POT_OF_TYPE), solver=solver,
                    scorer=_ForwardingWrapper(legacy), rng_seed=7)
    rdf, _, valid = run.solve(ctx=ctx, plans_df=df)   # no TypeError from the delegate
    assert valid and legacy.n_calls >= 4


class _PositionalOnlyActTypeScorer:
    """act_type exists but is positional-only: it cannot be passed as a keyword."""

    def __init__(self):
        self.inner = Scorer("combined", pot_weight=1.0, dist_dev_weight=1.0)
        self.act_types = []

    def score(self, act_type=None, /, *, potentials=None, dist_deviations=None):
        self.act_types.append(act_type)
        return self.inner.score(potentials=potentials, dist_deviations=dist_deviations)


def test_positional_only_act_type_scorer_is_called_without_act_type():
    df = pd.DataFrame(_chain("p", MIXED_TYPES, MIXED_DISTANCES))
    sc = _PositionalOnlyActTypeScorer()
    ctx = run.setup(locations_tuple=_typed_grid(POT_OF_TYPE), solver="carla", scorer=sc, rng_seed=7)
    _, _, valid = run.solve(ctx=ctx, plans_df=df)
    assert valid and sc.act_types and set(sc.act_types) == {None}


class _OptedInWrapper:
    """**kwargs wrapper that declares it forwards the activity-aware keywords."""

    accepts_act_type = True
    accepts_deviation_act_types = True

    def __init__(self, delegate):
        self.delegate = delegate
        self.seen = []

    def score(self, **kwargs):
        self.seen.append((kwargs.get("act_type"), kwargs.get("deviation_act_types")))
        return self.delegate.score(**kwargs)


@pytest.mark.parametrize("solver", ["carla", "carla_sample"])
def test_opted_in_wrapper_receives_activity_keywords_and_matches_its_delegate(solver):
    df = pd.DataFrame(_chain("p", MIXED_TYPES, MIXED_DISTANCES))
    weights = {"shop": {"pot_weight": 0.5, "dist_dev_weight": 3.0},
               "leisure": {"pot_weight": 2.0, "dist_dev_weight": 0.2}}

    def run_with(scorer):
        ctx = run.setup(locations_tuple=_typed_grid(POT_OF_TYPE), solver=solver, scorer=scorer, rng_seed=7)
        rdf, _, valid = run.solve(ctx=ctx, plans_df=df)
        assert valid
        return list(rdf.to_act_identifier)

    wrapper = _OptedInWrapper(Scorer("combined", activity_weights=weights))
    assert run_with(wrapper) == run_with(Scorer("combined", activity_weights=weights))
    assert wrapper.seen and all(t is not None and d is not None for t, d in wrapper.seen)
    assert {t for t, _ in wrapper.seen} == set(POT_OF_TYPE)


def test_library_scorer_declares_the_activity_keywords():
    assert Scorer.accepts_act_type is True
    assert Scorer.accepts_deviation_act_types is True


class _RaisesTypeErrorScorer:
    def __init__(self):
        self.n_calls = 0

    def score(self, *, potentials=None, dist_deviations=None, act_type=None):
        self.n_calls += 1
        raise TypeError("a real defect inside the scorer")


def test_type_error_inside_scorer_is_not_retried():
    sc = _RaisesTypeErrorScorer()
    ctx = run.setup(locations_tuple=_typed_grid(POT_OF_TYPE), solver="carla", scorer=sc, rng_seed=7)
    with pytest.raises(TypeError, match="real defect"):
        run.solve(ctx=ctx, plans_df=pd.DataFrame(_chain("p", MIXED_TYPES, MIXED_DISTANCES)))
    assert sc.n_calls == 1


# ----------------------------------------------------------------------------------------------
# pickle / deepcopy (finding: MappingProxyType was neither)
# ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("activity_weights", [None, {}, {"shop": {"pot_weight": 0.5, "dist_dev_weight": 4.0},
                                                         "work": {"pot_weight": 2.0, "dist_dev_weight": 0.0}}],
                         ids=["default", "empty", "overrides"])
@pytest.mark.parametrize("roundtrip", [lambda s: pickle.loads(pickle.dumps(s)), copy.deepcopy, copy.copy],
                         ids=["pickle", "deepcopy", "copy"])
def test_scorer_pickle_and_deepcopy_roundtrip(activity_weights, roundtrip):
    sc = Scorer("combined", pot_weight=1.3, dist_dev_weight=0.7, attr_transform="log1p",
                activity_weights=activity_weights)
    back = roundtrip(sc)
    assert back.activity_weights == sc.activity_weights
    assert isinstance(back.activity_weights, frozendict)
    assert all(isinstance(e, frozendict) for e in back.activity_weights.values())
    for t in (None, "shop", "work", "leisure"):
        assert back.score(potentials=POTS, dist_deviations=DDEV, act_type=t).tobytes() == \
            sc.score(potentials=POTS, dist_deviations=DDEV, act_type=t).tobytes()
    with pytest.raises(TypeError):
        back.activity_weights["x"] = {"pot_weight": 1.0, "dist_dev_weight": 1.0}


# ----------------------------------------------------------------------------------------------
# leg-attributed deviations: Scorer.score(dist_deviations=(k, m), deviation_act_types=(m,))
# ----------------------------------------------------------------------------------------------

_LEG_W = {"shop": {"pot_weight": 0.5, "dist_dev_weight": 4.0},
          "leisure": {"pot_weight": 2.0, "dist_dev_weight": 0.25}}
DCOLS = np.column_stack([DDEV, DDEV[::-1] * 1.5])


def test_deviation_columns_are_charged_per_type():
    sc = Scorer("combined", pot_weight=1.0, dist_dev_weight=1.0, activity_weights=_LEG_W)
    got = sc.score(potentials=POTS, dist_deviations=DCOLS, act_type="shop",
                   deviation_act_types=("shop", "leisure"))
    np.testing.assert_allclose(got, 0.5 * POTS - (4.0 * DCOLS[:, 0] + 0.25 * DCOLS[:, 1]), rtol=1e-15)
    # a type without an entry, and None, use the global weight
    got = sc.score(potentials=POTS, dist_deviations=DCOLS, act_type="leisure",
                   deviation_act_types=("work", None))
    np.testing.assert_allclose(got, 2.0 * POTS - (DCOLS[:, 0] + DCOLS[:, 1]), rtol=1e-15)
    # a tuple of types (an envelope shared by several legs) is charged at their smallest weight
    got = sc.score(potentials=POTS, dist_deviations=DCOLS, act_type="shop",
                   deviation_act_types=(("shop", "leisure"), "shop"))
    np.testing.assert_allclose(got, 0.5 * POTS - (0.25 * DCOLS[:, 0] + 4.0 * DCOLS[:, 1]), rtol=1e-15)
    # no column: no deviation term
    got = sc.score(potentials=POTS, dist_deviations=np.zeros((len(POTS), 0)), act_type="shop",
                   deviation_act_types=())
    np.testing.assert_array_equal(got, 0.5 * POTS)
    geo = Scorer("geometric", activity_weights=_LEG_W)
    np.testing.assert_allclose(
        geo.score(dist_deviations=DCOLS, act_type="shop", deviation_act_types=("shop", "leisure")),
        -(4.0 * DCOLS[:, 0] + 0.25 * DCOLS[:, 1]), rtol=1e-15)


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("transform", ALL_TRANSFORMS)
def test_equal_column_weights_are_bitwise_the_single_weight_formula(mode, transform):
    # no overrides (or columns that all resolve to one weight): sum first, then weight, exactly
    # the pinned base formula applied to the summed deviation
    expected = _PinnedBaseScorer(mode, 1.7, 0.3, transform).score(
        potentials=POTS, dist_deviations=np.zeros(len(POTS)) + DCOLS[:, 0] + DCOLS[:, 1])
    for aw in (None, {}, {"shop": {"pot_weight": 9.0, "dist_dev_weight": 9.0}}):
        sc = Scorer(mode, pot_weight=1.7, dist_dev_weight=0.3, attr_transform=transform, activity_weights=aw)
        got = sc.score(potentials=POTS, dist_deviations=DCOLS, act_type="leisure",
                       deviation_act_types=("leisure", ("work", None)))
        assert got.tobytes() == expected.tobytes(), aw


@pytest.mark.parametrize("bad", [
    dict(dist_deviations=DDEV, deviation_act_types=("shop",)),          # 1-D with types
    dict(dist_deviations=DCOLS, deviation_act_types=("shop",)),         # column count mismatch
    dict(dist_deviations=DCOLS, deviation_act_types=("shop", ())),      # empty group
    dict(dist_deviations=DCOLS),                                         # 2-D without types
])
def test_malformed_deviation_columns_raise(bad):
    with pytest.raises(ValueError):
        Scorer("combined", activity_weights=_LEG_W).score(potentials=POTS, act_type="shop", **bad)


def test_scorer_signature_is_inspected_once(monkeypatch):
    import inspect
    from chainsolvers import locations as loc_mod

    calls = []
    real = inspect.signature

    def counting(obj, *a, **k):
        calls.append(obj)
        return real(obj, *a, **k)

    monkeypatch.setattr(loc_mod.inspect, "signature", counting)
    df = pd.DataFrame(_chain("p", MIXED_TYPES, MIXED_DISTANCES))
    legacy = _LegacyScorer()
    ctx = run.setup(locations_tuple=_typed_grid(POT_OF_TYPE), solver="carla", scorer=legacy, rng_seed=7)
    run.solve(ctx=ctx, plans_df=df)
    assert legacy.n_calls > 1
    assert len(calls) == 1


def _rand_catalog(types, n=150, box=60.0, seed=3):
    rng = np.random.default_rng(seed)
    grid = rng.uniform(-box, box, size=(n, 2))
    pots = {t: rng.uniform(0.1, 10.0, size=n) for t in types}
    ids = {t: np.array([f"{t}_{i}" for i in range(n)], dtype=object) for t in types}
    return ids, {t: grid.copy() for t in types}, pots


def test_override_for_one_type_changes_only_that_types_placements():
    # Two independent persons with identical geometry, one places a "work", one a "shop"
    # activity (same candidate coordinates, different random potentials). Deterministic
    # top_n selection: an override for "shop" must move the shop placement and leave the
    # work placement untouched.
    df = pd.DataFrame(_chain("pw", ["work", "home"], [30.0, 30.0])
                      + _chain("ps", ["shop", "home"], [30.0, 30.0]))
    loc = _rand_catalog(["work", "shop"])

    def placed(scorer):
        ctx = run.setup(locations_tuple=loc, solver="carla", scorer=scorer, rng_seed=11)
        rdf, _, valid = run.solve(ctx=ctx, plans_df=df)
        assert valid
        first = rdf[rdf.unique_leg_id.str.endswith("_l0")].set_index("unique_person_id")
        return first.loc["pw", "to_act_identifier"], first.loc["ps", "to_act_identifier"]

    base_work, base_shop = placed(Scorer("combined", pot_weight=1.0, dist_dev_weight=1.0))
    over_work, over_shop = placed(Scorer(
        "combined", pot_weight=1.0, dist_dev_weight=1.0,
        activity_weights={"shop": {"pot_weight": 1000.0, "dist_dev_weight": 1.0}}))
    assert over_work == base_work
    assert over_shop != base_shop


# ----------------------------------------------------------------------------------------------
# an explicit signature wins over the inherited opt-in flag
# ----------------------------------------------------------------------------------------------

class _OldSignatureSubclass(Scorer):
    """Subclass written against d8d8ae7: overrides score with the old documented signature.
    It inherits accepts_act_type / accepts_deviation_act_types = True from Scorer."""

    def score(self, *, potentials=None, dist_deviations=None):
        return super().score(potentials=potentials, dist_deviations=dist_deviations)


class _KwargsSubclass(Scorer):
    """Subclass that forwards **kwargs to Scorer.score and opts in on its own class (inherited
    flags do not count for an overridden **kwargs score)."""

    accepts_act_type = True
    accepts_deviation_act_types = True

    def score(self, **kwargs):
        return super().score(**kwargs)


@pytest.mark.parametrize("solver", ["carla", "carla_sample"])
def test_old_signature_scorer_subclass_is_called_the_old_way(solver):
    df = pd.DataFrame(_chain("p", MIXED_TYPES, MIXED_DISTANCES))

    def run_with(scorer):
        ctx = run.setup(locations_tuple=_typed_grid(POT_OF_TYPE), solver=solver, scorer=scorer, rng_seed=7)
        rdf, _, valid = run.solve(ctx=ctx, plans_df=df)
        assert valid
        return list(rdf.to_act_identifier)

    # worked on d8d8ae7; must neither raise TypeError nor change placements
    assert run_with(_OldSignatureSubclass("combined")) == run_with(Scorer("combined"))


@pytest.mark.parametrize("solver", ["carla", "carla_sample"])
def test_kwargs_scorer_subclass_with_own_opt_in_gets_the_keywords(solver):
    df = pd.DataFrame(_chain("p", MIXED_TYPES, MIXED_DISTANCES))
    weights = {"shop": {"pot_weight": 0.5, "dist_dev_weight": 3.0},
               "leisure": {"pot_weight": 2.0, "dist_dev_weight": 0.2}}

    def run_with(scorer):
        ctx = run.setup(locations_tuple=_typed_grid(POT_OF_TYPE), solver=solver, scorer=scorer, rng_seed=7)
        rdf, _, valid = run.solve(ctx=ctx, plans_df=df)
        assert valid
        return list(rdf.to_act_identifier)

    assert run_with(_KwargsSubclass("combined", activity_weights=weights)) == \
        run_with(Scorer("combined", activity_weights=weights))


def _keyword_log_records(caplog, scorer):
    import logging
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="chainsolvers.locations"):
        ctx = run.setup(locations_tuple=_typed_grid(POT_OF_TYPE), solver="carla", scorer=scorer, rng_seed=7)
        run.solve(ctx=ctx, plans_df=pd.DataFrame(_chain("p", MIXED_TYPES, MIXED_DISTANCES)))
    return [r for r in caplog.records if r.name == "chainsolvers.locations" and "keyword" in r.getMessage()]


def test_legacy_path_with_activity_weights_warns_once(caplog):
    import logging
    sc = _OldSignatureSubclass("combined", activity_weights={"shop": {"pot_weight": 1.0, "dist_dev_weight": 2.0}})
    recs = _keyword_log_records(caplog, sc)
    dev = [r for r in recs if "deviation_act_types" in r.getMessage()]
    assert len(dev) == 1 and dev[0].levelno == logging.WARNING      # once per scorer, many score calls
    assert "recursion-dependent" in dev[0].getMessage()
    # without overrides the same fallback is only INFO
    recs = _keyword_log_records(caplog, _OldSignatureSubclass("combined"))
    assert recs and all(r.levelno == logging.INFO for r in recs)
    # the library Scorer takes both keywords: nothing logged
    assert _keyword_log_records(caplog, Scorer("combined", activity_weights={
        "shop": {"pot_weight": 1.0, "dist_dev_weight": 2.0}})) == []


class _LegacyForwardingSubclass(Scorer):
    """Written against d8d8ae7: a Scorer subclass whose **kwargs score forwards to a delegate with
    the old documented signature. It inherits accepts_* = True but does not declare them itself."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.legacy_delegate = _LegacyScorer()

    def score(self, **kwargs):
        return self.legacy_delegate.score(**kwargs)


@pytest.mark.parametrize("solver", ["carla", "carla_sample"])
def test_legacy_forwarding_scorer_subclass_is_called_the_old_way(solver):
    df = pd.DataFrame(_chain("p", MIXED_TYPES, MIXED_DISTANCES))

    def run_with(scorer):
        ctx = run.setup(locations_tuple=_typed_grid(POT_OF_TYPE), solver=solver, scorer=scorer, rng_seed=7)
        rdf, _, valid = run.solve(ctx=ctx, plans_df=df)
        assert valid
        return list(rdf.to_act_identifier)

    wrapper = _LegacyForwardingSubclass("combined")
    # inherited flags are no opt-in: no TypeError from the delegate, d8d8ae7 placements
    # (Scorer("combined") is pinned to d8d8ae7 by the golden in test_leg_attributed_objective)
    assert run_with(wrapper) == run_with(Scorer("combined"))
    assert wrapper.legacy_delegate.n_calls >= 4


class _InstanceOptInForwarder:
    def __init__(self, delegate):
        self.delegate = delegate
        self.accepts_act_type = True                 # explicit per-instance declaration
        self.accepts_deviation_act_types = True
        self.seen = []

    def score(self, **kwargs):
        self.seen.append(kwargs.get("deviation_act_types"))
        return self.delegate.score(**kwargs)


def test_instance_level_opt_in_counts():
    df = pd.DataFrame(_chain("p", MIXED_TYPES, MIXED_DISTANCES))
    sc = _InstanceOptInForwarder(Scorer("combined"))
    ctx = run.setup(locations_tuple=_typed_grid(POT_OF_TYPE), solver="carla", scorer=sc, rng_seed=7)
    _, _, valid = run.solve(ctx=ctx, plans_df=df)
    assert valid and sc.seen and None not in sc.seen


def test_float32_deviations_are_summed_in_their_own_dtype_as_before():
    """Without overrides the two-leg sum keeps the former float32 addition (review round 3)."""
    import numpy as np
    from chainsolvers.scoring_selection import Scorer, sum_deviation_columns

    dev_start = np.array([249.63739013671875], dtype=np.float32)
    dev_end = np.array([945.9658203125], dtype=np.float32)
    expected = -1.0 * np.asarray(dev_start + dev_end, dtype=float)  # the d8d8ae7 formula
    scorer = Scorer("geometric")
    columns = np.column_stack([dev_start, dev_end])
    got = scorer.score(dist_deviations=columns, deviation_act_types=("shop", "leisure"), act_type="shop")
    assert got.tobytes() == expected.tobytes()
    legacy_sum = sum_deviation_columns([dev_start, dev_end], 1)
    assert legacy_sum.dtype == np.float32
    assert np.asarray(legacy_sum, dtype=float).tobytes() == np.asarray(dev_start + dev_end, dtype=float).tobytes()
