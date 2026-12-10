import numpy as np
import pytest

from chainsolvers import Scorer, Selector
from chainsolvers.locations import Locations

POTS = np.array([0.0, 1.0, 2.5, 40.0, 1000.0])
DDEV = np.array([0.0, 3.0, 12.5, 100.0, 7.25])
ALL_MODES = ("geometric", "potential", "combined")
ALL_TRANSFORMS = ("linear", "log1p", "log")


def _expected(mode, transform, pot_w, dist_w, pots, ddev):
    """Documented Scorer formulas, computed directly (independent of Scorer)."""
    if transform == "linear":
        attr = np.asarray(pots, dtype=float)
    elif transform == "log1p":
        attr = np.log1p(np.asarray(pots, dtype=float))
    else:
        attr = np.log(np.maximum(np.asarray(pots, dtype=float), 1e-9))
    if mode == "geometric":
        return -dist_w * np.asarray(ddev, dtype=float)
    if mode == "potential":
        return pot_w * attr
    return pot_w * attr - dist_w * np.asarray(ddev, dtype=float)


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
    expected = _expected(mode, transform, 1.7, 0.3, POTS, DDEV)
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


def test_invalid_activity_weights_raise():
    with pytest.raises(ValueError):
        Scorer(activity_weights={"shop": {"pot_weigth": 1.0}})  # typo'd key
    with pytest.raises(ValueError):
        Scorer(activity_weights={"shop": {"pot_weight": 1.0, "dist_dev_weight": 1.0, "extra": 2.0}})
    with pytest.raises(ValueError):
        Scorer(activity_weights={"shop": {"pot_weight": 1.0, "dist_dev_weight": -0.1}})
    with pytest.raises(ValueError):
        Scorer(activity_weights={"shop": {"pot_weight": -1.0, "dist_dev_weight": 1.0}})
    with pytest.raises(ValueError):
        Scorer(activity_weights={"shop": {"pot_weight": float("nan"), "dist_dev_weight": 1.0}})
    with pytest.raises(ValueError):
        Scorer(activity_weights={"shop": 1.0})  # entry is not a mapping
    with pytest.raises(ValueError):
        Scorer(activity_weights={"shop": {}})  # empty entry is almost certainly a mistake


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


DP_SOLVERS = ["dp_rings", "dp_carla", "dp_rings_refine", "dp_carla_refine",
              "dp_carla_pot", "dp_full", "milp", "dp_sample"]


@pytest.mark.parametrize("solver", DP_SOLVERS)
def test_dp_solvers_reject_activity_weights(solver):
    from chainsolvers import run

    ids = {"shop": np.array(["a", "b"], dtype=object)}
    coords = {"shop": np.array([[1.0, 0.0], [2.0, 0.0]])}
    pots = {"shop": np.ones(2)}
    weights = {"shop": {"pot_weight": 1.0, "dist_dev_weight": 2.0}}
    with pytest.raises(ValueError, match="CARLA"):
        run.setup(locations_tuple=(ids, coords, pots), solver=solver,
                  scorer=Scorer("combined", activity_weights=weights), rng_seed=1)
    # empty / None map keeps today's behaviour: the solver is built
    for ok in (None, {}):
        run.setup(locations_tuple=(ids, coords, pots), solver=solver,
                  scorer=Scorer("combined", activity_weights=ok), rng_seed=1)


@pytest.mark.parametrize("solver", ["carla", "carla_sample"])
def test_carla_family_accepts_activity_weights(solver):
    from chainsolvers import run

    ids = {"shop": np.array(["a", "b"], dtype=object)}
    coords = {"shop": np.array([[1.0, 0.0], [2.0, 0.0]])}
    pots = {"shop": np.ones(2)}
    weights = {"shop": {"pot_weight": 1.0, "dist_dev_weight": 2.0}}
    run.setup(locations_tuple=(ids, coords, pots), solver=solver,
              scorer=Scorer("combined", activity_weights=weights), rng_seed=1)
