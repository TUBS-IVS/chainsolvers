from __future__ import annotations

from typing import Dict, Tuple, Optional, Any, List, Sequence, Union, Protocol
import numpy as np
from scipy.spatial import cKDTree
import inspect
import math
import logging

from . import helpers as h

logger = logging.getLogger(__name__)


class Locations:
    """
    Spatial index of activity locations split by type.

    Caller provides:
      - identifiers[act_type] -> (n,) array of ids (dtype/object as you use)
      - coordinates[act_type] -> (n,2) float array
      - potentials[act_type]  -> (n,) float array

    Assumes query locations are 1-D float arrays of shape (2,) for single-point methods.
    Batched methods accept (m,2).
    """

    def __init__(
            self,
            identifiers: Dict[str, np.ndarray],
            coordinates: Dict[str, np.ndarray],
            potentials: Dict[str, np.ndarray],
            stats_tracker=None,
    ):
        # basic consistency checks
        keys = set(coordinates.keys())
        if not (set(identifiers.keys()) == set(potentials.keys()) == keys):
            raise ValueError("identifiers/coordinates/potentials must share the same act_type keys")

        for t in keys:
            coords = np.asarray(coordinates[t])
            if coords.ndim != 2 or coords.shape[1] != 2:
                raise ValueError(f"coordinates['{t}'] must be shape (n,2)")
            if len(identifiers[t]) != coords.shape[0] or len(potentials[t]) != coords.shape[0]:
                raise ValueError(f"arrays for '{t}' must have matching length n")

        self.identifiers = identifiers
        self.coordinates = coordinates
        self.potentials = potentials
        self.stats_tracker = stats_tracker
        # id(scorer) -> (scorer, accepts act_type); see _score
        self._scorer_act_type_support: Dict[int, Tuple[Any, bool]] = {}

        self.trees = {}
        for act_type, coords in self.coordinates.items():
            logger.info(f"Constructing spatial index for {act_type} ...")
            self.trees[act_type] = cKDTree(coords)

    def query_closest(
            self,
            act_type: str,
            locations: np.ndarray,
            k: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Find k nearest neighbors of one or more query points.
        Input: (2,), (1,2), or (m,2). Dtype should match tree (e.g., float64).
        Output single → (k,), (k,2), (k,); multi → (m,k), (m,k,2), (m,k).
        Returns (ids, coords, potentials).
        """
        # Match the KD-tree's dtype rather than forcing float64
        coord_dtype = self.coordinates[act_type].dtype
        loc = np.asarray(locations, dtype=coord_dtype)

        # Clamp k to the catalog size
        n = self.identifiers[act_type].shape[0]
        k = min(k, n)

        # KD-tree query: idx can be a python int, scalar, (k,), (m,), or (m,k)
        _, idx = self.trees[act_type].query(loc, k=k)
        idx = np.asarray(idx)  # coerce python int (single point, k=1) to a 0-d array

        # Normalize idx to 2D: (1,1), (1,k), (m,1), or (m,k)
        if np.ndim(idx) == 0:  # scalar (single point, k=1) -> (1,1)
            idx = idx[None, None]
        elif np.ndim(idx) == 1:  # (k,) or (m,) -> (1,k) or (m,1)
            if loc.ndim == 1:  # input was (2,) -> single point
                idx = idx[None, :]  # (1,k)
            else:  # input was (m,2), k=1
                idx = idx[:, None]  # (m,1)

        ids_arr = self.identifiers[act_type]
        coords_arr = self.coordinates[act_type]
        pots_arr = self.potentials[act_type]

        # Gather (np.take is a bit leaner than general fancy indexing)
        ids = np.take(ids_arr, idx, axis=0)
        coords = np.take(coords_arr, idx, axis=0)
        pots = np.take(pots_arr, idx, axis=0)

        # Collapse if it was effectively a single query ((2,) or (1,2))
        single = (loc.ndim == 1) or (loc.ndim == 2 and loc.shape[0] == 1)
        if single:
            return ids[0], coords[0], pots[0]
        return ids, coords, pots

    def query_within_ring(
            self,
            act_type: str,
            loc: np.ndarray,
            radius1: float,
            radius2: float,
            exclude_self: bool = True, # TODO:thread through
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Return candidates within an annulus around `location`.

        Input: (2,) or (1,2).
        Output (single location): ids (k,), coords (k,2), pots (k,).
        Returns None if no candidates.

        Set unsafe=True if `location` is already (2,) float64 (skips copy/shape fix).
        """
        h.assert_point2(loc)

        tree = self.trees[act_type]
        r_outer, r_inner = (radius1, radius2) if radius1 >= radius2 else (radius2, radius1)
        if exclude_self:
            r_inner = max(r_inner, 0.1)

        # Outer candidates (query_ball_point → list[int]; convert to ndarray[intp])
        outer = np.asarray(tree.query_ball_point(loc, r_outer), dtype=np.intp)
        if outer.size == 0:
            return None

        # Filter out points inside inner radius using squared distances
        pts = tree.data[outer]  # (n,2) view
        d2 = np.sum((pts - loc) ** 2, axis=1)  # (n,)
        keep = outer[d2 >= (r_inner * r_inner)]  # (k,)
        if keep.size == 0:
            return None

        ids = self.identifiers[act_type][keep]  # (k,)
        coords = self.coordinates[act_type][keep]  # (k,2)
        pots = self.potentials[act_type][keep]  # (k,)

        return ids, coords, pots

    def query_within_two_overlapping_rings(
            self,
            act_type: str,
            loc1: np.ndarray,
            loc2: np.ndarray,
            r1outer: float,
            r1inner: float,
            r2outer: float,
            r2inner: float,
            exclude_self: bool = True, # TODO:thread through
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Candidates in the overlap of two annuli around `location1` and `location2`.

        Input: location1, location2 as (2,) or (1,2).
        Output (single pair): ids (k,), coords (k,2), pots (k,).
        Returns None if no candidates.

        Set unsafe=True if both locations are already (2,) float64 (skips copy/shape fix).
        """
        h.assert_point2(loc1); h.assert_point2(loc2)

        tree = self.trees[act_type]

        # Guard against swapped inputs
        r1outer, r1inner = (r1outer, r1inner) if r1outer >= r1inner else (r1inner, r1outer)
        r2outer, r2inner = (r2outer, r2inner) if r2outer >= r2inner else (r2inner, r2outer)

        # Choose base = smaller outer radius to reduce candidates
        if r1outer <= r2outer:
            base_loc, other_loc = loc1, loc2
            r_ob, r_ib, r_oo, r_io = r1outer, r1inner, r2outer, r2inner
        else:
            base_loc, other_loc = loc2, loc1
            r_ob, r_ib, r_oo, r_io = r2outer, r2inner, r1outer, r1inner

        if exclude_self:
            r_io = max(r_io, 0.1)
            r_ib = max(r_ib, 0.1)

        # Outer candidates within base outer radius
        cand = np.asarray(tree.query_ball_point(base_loc, r_ob), dtype=np.intp)
        if cand.size == 0:
            return None

        pts = tree.data[cand]  # (n,2) view

        # Precompute squared radii
        r_ib2 = r_ib * r_ib
        r_oo2 = r_oo * r_oo
        r_io2 = r_io * r_io

        # Squared distances to base_loc (component-wise to avoid (n,2) temps)
        dx = pts[:, 0] - base_loc[0]
        dy = pts[:, 1] - base_loc[1]
        d2_base = dx * dx + dy * dy

        # Squared distances to other_loc (reuse dx, dy)
        dx = pts[:, 0] - other_loc[0]
        dy = pts[:, 1] - other_loc[1]
        d2_other = dx * dx + dy * dy

        # Overlap of annuli:
        # base annulus: d2_base in [r_ib^2, r_ob^2]  (outer bound already enforced by query_ball_point)
        # other annulus: d2_other in [r_io^2, r_oo^2]
        mask = (d2_base >= r_ib2) & (d2_other <= r_oo2) & (d2_other >= r_io2)
        if not mask.any():
            return None

        keep = cand[mask]  # (k,)
        ids = self.identifiers[act_type][keep]  # (k,)
        coords = self.coordinates[act_type][keep]  # (k,2)
        pots = self.potentials[act_type][keep]  # (k,)
        return ids, coords, pots

    def sample(self, act_type: str, rng, ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Uniform random sample from all locations of a given type.
        Output (single sample): id (1,), coord (1,2).

        :param rng: numpy Generator or random.Random
                (must support .integers or .randint)
        """
        n = len(self.coordinates[act_type])
        if hasattr(rng, "integers"):
            i = int(rng.integers(0, n))
        else:
            i = rng.randint(0, n - 1)

        ids = self.identifiers[act_type][i:i + 1]  # (1,)
        coords = self.coordinates[act_type][i:i + 1]  # (1,2)
        pots = self.potentials[act_type][i:i + 1]  # (1,)

        return ids, coords, pots

    # ---- Search helpers with retries ----

    def get_ring_candidates(
            self,
            act_type: str,
            center: np.ndarray,
            radius_outer: float,
            radius_inner: float,
            max_iterations: int = 20,
            min_candidates: int = 10,
            restrict_angle: bool = False,
            direction_point: Optional[np.ndarray] = None,
            angle_range: float = math.pi / 1.5,
            unsafe: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Iteratively expand radii until enough candidates are found.

        Input center: (2,) or (1,2).
        Output (single center): ids (k,), coords (k,2), pots (k,).
        Raises if not enough candidates after max_iterations.

        If unsafe=True, `center` (and `direction_point`, if provided) must already be (2,) float64.
        """
        if unsafe:
            c = center  # must be (2,) float64
            dp = direction_point if (restrict_angle and direction_point is not None) else None
        else:
            c = h.to_point_1d(center)
            dp = h.to_point_1d(direction_point) if (restrict_angle and direction_point is not None) else None

        i = 0
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                f"Finding candidates for type {act_type} within a ring around {c} "
                f"with radii {radius_outer} (outer) and {radius_inner} (inner)."
            )

        best: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        stale = 0
        while True:
            cand = self.query_within_ring(act_type, c, radius_outer, radius_inner)  # already (2,) float64
            if cand is not None:
                ids, coords, pots = cand  # ids:(k,), coords:(k,2), pots:(k,)
                if restrict_angle and ids.size:
                    mask = h.is_within_angle(coords, c, dp, angle_range)
                    ids, coords, pots = ids[mask], coords[mask], pots[mask]

                if ids.size >= min_candidates:
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(f"Found {ids.size} candidates.")
                    if self.stats_tracker:
                        self.stats_tracker.log(f"Find_ring_candidates: Iterations for {act_type}", i)
                    return ids, coords, pots
                # Track the largest set seen; expansion may not reach min_candidates if the
                # type has fewer locations than requested (e.g. a rare activity type).
                if best is None or ids.size > best[0].shape[0]:
                    best, stale = (ids, coords, pots), 0
                else:
                    stale += 1
            else:
                stale += 1

            if stale >= 3 and best is not None:
                return best

            radius_outer, radius_inner = h.spread_radii(radius_outer, radius_inner, iteration=i, first_step=20)
            i += 1
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"Iteration {i}. Increasing radii to {radius_outer} (outer) and {radius_inner} (inner).")
            if i > max_iterations:
                if best is not None:
                    return best
                raise ValueError(f"Not enough candidates found after {max_iterations} iterations.")

    def get_overlapping_rings_candidates(
            self,
            act_type: str,
            location1: np.ndarray,
            location2: np.ndarray,
            r1outer: float,
            r1inner: float,
            r2outer: float,
            r2inner: float,
            min_candidates: int = 1,
            max_iterations: int = 15,
            unsafe: bool = False,
    ) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], int]:
        """
        Iteratively expand two annuli until enough overlap candidates are found.

        Input: location1, location2 as (2,) or (1,2).
        Output (single pair): ids (k,), coords (k,2), pots (k,).
        Returns ((ids, coords, pots), iterations_used).

        Set unsafe=True if both locations are already (2,) float64 (skips copy/shape fix in the called function).
        """
        i = 0
        best: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        stale = 0
        while True:
            cand = self.query_within_two_overlapping_rings(
                act_type, location1, location2,
                r1outer, r1inner, r2outer, r2inner,
            )
            if cand is not None:
                ids, coords, pots = cand  # ids: (k,), coords: (k,2), pots: (k,)
                m = ids.shape[0]
                if m >= min_candidates:
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(f"Found {m} candidates after {i} iterations.")
                    if self.stats_tracker:
                        self.stats_tracker.log(f"Find_overlapping_ring_candidates: Iterations for {act_type}", i)
                    return (ids, coords, pots), i
                # Track the largest set seen; detect when expansion stops helping.
                if best is None or m > best[0].shape[0]:
                    best, stale = cand, 0
                else:
                    stale += 1
            else:
                stale += 1

            # Expanding the rings no longer adds candidates (e.g. min_candidates exceeds
            # the reachable count once self-coinciding anchors are excluded): return best.
            if stale >= 3 and best is not None:
                return best, i

            # Expand both annuli and try again
            r1outer, r1inner = h.spread_radii(r1outer, r1inner, iteration=i, first_step=50)
            r2outer, r2inner = h.spread_radii(r2outer, r2inner, iteration=i, first_step=50)
            i += 1

            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    f"Iteration {i}. Increasing radii to "
                    f"[{r1outer:.3f}, {r1inner:.3f}] and [{r2outer:.3f}, {r2inner:.3f}]."
                )
            if i > max_iterations:
                if best is not None:
                    return best, i
                raise RuntimeError(f"Not enough candidates found after {max_iterations} iterations.")

    def get_circle_intersection_candidates(
            self,
            start_coord: np.ndarray,
            end_coord: np.ndarray,
            act_type: str,
            distance_start_to_act: float,
            distance_act_to_end: float,
            num_candidates: int,
            unsafe: bool = False,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Nearest candidates for up to two circle intersections.

        Input: start_coord, end_coord as (2,) or (1,2).
        Output: ids (L,), coords (L,2), pots (L,), where L = k if one intersection,
                else 2*k (top-k per intersection concatenated; no dedupe/rerank).
        Returns None if no valid intersections and only_return_valid=True.
        Raises RuntimeError if no intersections/fallbacks and only_return_valid=False.

        If `unsafe=True`, this assumes float64 for input points
        """
        # only_return_valid=True so we can DETECT non-intersection (too far apart, or one circle
        # inside the other -- |d1-d2| > |SE| or d1+d2 < |SE|) rather than silently getting a
        # degenerate projected point.
        p1, p2 = h.get_circle_intersections(
            start_coord, distance_start_to_act, end_coord, distance_act_to_end,
            only_return_valid=True,
        )

        # DEGENERATE: the circles do not truly intersect. The single projected point is an unreliable
        # candidate source -- sometimes it sits right on the optimal facility, sometimes (a lopsided
        # chain: close anchors, far stop) its nearest facility is catastrophically far from realizing
        # (d1, d2). So UNION the facilities nearest the projection with overlapping-ring (annulus)
        # candidates over both anchors and let the scorer pick. This is MONOTONE -- never worse than
        # either source alone -- so it fixes the lopsided blow-up without regressing the cases where
        # the projection happens to land on the optimum.
        if p1 is None and p2 is None:
            pf, _ = h.get_circle_intersections(start_coord, distance_start_to_act,
                                               end_coord, distance_act_to_end)  # projected point
            ip, cp, pp = self.query_closest(act_type, pf, num_candidates)
            ids, coords, pots = np.atleast_1d(ip), np.atleast_2d(cp), np.atleast_1d(pp)
            try:
                (ir, cr, pr), _ = self.get_overlapping_rings_candidates(
                    act_type, start_coord, end_coord,
                    distance_start_to_act, distance_start_to_act,
                    distance_act_to_end, distance_act_to_end,
                    min_candidates=num_candidates, unsafe=unsafe)
                ids = np.concatenate([ids, ir]); coords = np.vstack([coords, cr]); pots = np.concatenate([pots, pr])
            except RuntimeError:
                pass  # rings found nothing; keep the projection candidates alone
            return ids, coords, pots

        # single intersection → direct call; returns (k,), (k,2), (k,)
        if p2 is None or p1 is None:
            pt = p1 if p1 is not None else p2
            ids, coords, pots = self.query_closest(act_type, pt, num_candidates)
            return ids, coords, pots

        # two intersections → one batched call, then flatten to (2*k,), (2*k,2), (2*k,)
        qp = np.empty((2, 2), dtype=np.float64)
        qp[0] = p1
        qp[1] = p2

        ids, coords, pots = self.query_closest(act_type, qp, num_candidates)  # ids:(2,k), coords:(2,k,2), pots:(2,k)

        # Concatenate per-intersection results (views if contiguous)
        return ids.reshape(-1), coords.reshape(-1, 2), pots.reshape(-1)

    def _score(self, scorer, *, potentials, dist_deviations, act_type):
        """Call ``scorer.score``, passing ``act_type`` only if the scorer's ``score`` accepts it.

        Scorers written to the documented ``score(*, potentials=None, dist_deviations=None)``
        signature keep working (they just cannot use per-activity weights); a ``score`` with an
        ``act_type`` parameter or ``**kwargs`` receives the activity type. The signature is
        inspected once per scorer object and the result cached.
        """
        entry = self._scorer_act_type_support.get(id(scorer))
        if entry is None:
            try:
                params = inspect.signature(scorer.score).parameters
                accepts = "act_type" in params or any(
                    p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
            except (TypeError, ValueError):
                accepts = False
            if not accepts:
                logger.info(
                    "[Locations] %s.score() does not accept 'act_type': calling it without the "
                    "activity type (per-activity weights cannot apply to this scorer).",
                    type(scorer).__name__,
                )
            # keep a reference to the scorer so its id() cannot be reused while cached
            entry = self._scorer_act_type_support[id(scorer)] = (scorer, accepts)
        if entry[1]:
            return scorer.score(potentials=potentials, dist_deviations=dist_deviations, act_type=act_type)
        return scorer.score(potentials=potentials, dist_deviations=dist_deviations)

    def get_best_circle_intersection_locations(
            self, *,
            act_type: str,
            start_coord: np.ndarray,  # (2,)
            end_coord: np.ndarray,  # (2,)
            dist_start_to_act: float,
            dist_act_to_end: float,
            min_candidates: int = 5,
            sel_candidates: int = 1,
            scorer=None,  # score(*, potentials:(k,), dist_deviations:(k,)[, act_type:str]) -> (k,)
            selector=None,  # select(scores:(k,), num_candidates:int, strategy:str, coords:ndarray|None, rng:Generator|None) -> (n,)
            selection_strategy: str = "top_n",
            near_eps: float = 1.0,
            rng: np.random.Generator | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Choose up to `sel_candidates` best activity locations from circle intersections or annulus fallback.

        Returns ids (m,), coords (m, 2), pots (m,), scores (m,)
        where m = min(sel_candidates, number_of_candidates_found).
        """
        if sel_candidates < 1:
            raise ValueError("sel_candidates must be >= 1")
        if min_candidates < sel_candidates:
            logger.warning(
                f"min_candidates ({min_candidates}) is smaller than sel_candidates ({sel_candidates}). "
                f"This will result in fewer candidates being selected."
            )

        # Candidate generation (ids:(k,), coords:(k,2), pots:(k,))
        dx = start_coord[0] - end_coord[0]
        dy = start_coord[1] - end_coord[1]
        near = (dx * dx + dy * dy) < (near_eps * near_eps)

        if near: # Fallback to annulus
            # Initial spread
            r_outer, r_inner = h.spread_radii(dist_start_to_act, dist_act_to_end, spread_to=40)
            ids, coords, pots = self.get_ring_candidates(
                act_type, start_coord, r_outer, r_inner, min_candidates=min_candidates, unsafe=True
            )
        else: # Circle intersections
            ids, coords, pots = self.get_circle_intersection_candidates(
                start_coord, end_coord, act_type, dist_start_to_act, dist_act_to_end,
                min_candidates, unsafe=True
            )

        if ids is None or ids.size == 0:
            raise RuntimeError("No candidates produced by generator.")

        # Distance deviations (k,)
        ddev = (
                h.get_distance_deviations(coords, start_coord, dist_start_to_act) +
                h.get_distance_deviations(coords, end_coord, dist_act_to_end)
        )

        # Scores (k,)
        scores = self._score(scorer, potentials=pots, dist_deviations=ddev, act_type=act_type).astype(float, copy=False)
        sel_idx = selector.select(scores, sel_candidates, selection_strategy, coords=coords, rng=rng)

        # Slice and return
        return ids[sel_idx], coords[sel_idx], pots[sel_idx], scores[sel_idx]

    def get_best_overlap_candidates(
            self,
            *,
            act_type: str,
            start_coord: np.ndarray,  # (2,)
            end_coord: np.ndarray,  # (2,)
            distances_start_to_act: np.ndarray,  # (p,)
            distances_act_to_end: np.ndarray,  # (q,)
            min_candidates: int = 1,
            sel_candidates: int = 1,
            max_iterations: Optional[int] = None,
            selection_strategy: Optional[str] = None,
            scorer=None,  # score(*, potentials:(k,), dist_deviations:(k,)[, act_type:str]) -> scores:(k,)
            selector=None,
            rng: np.random.Generator | None = None,
            # selector.select(scores:(k,), num_candidates:int, strategy:str, coords:(k,2), rng) -> idx:(n,)
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Overlapping rings → candidates → score → select.
        Min_candidates: minimum number of candidates to find and score.
        Sel_candidates: number of candidates to select and return.
        Returns (ids (n,), coords (n,2), pots (n,), scores (n,)).

        Two distance-deviation arrays are computed, on purpose:

        - ``temp_deviations`` — an *abstract* deviation that measures how far each
          candidate sits outside the [r_min, r_max] envelope on either side. This
          reflects the full multi-leg sub-chain bounds and is only used *locally*
          to rank/select candidates at this recursion level, then discarded.
        - ``permanent_deviations`` — the *concrete* deviation, populated only for a
          side whose sub-chain is a single leg (i.e. an actual leaf placement with a
          known target distance). This is the value returned to the caller. CARLA
          sums the returned scores as it recurses, so counting only leaf-leg
          deviations here avoids double-counting the same geometric error once the
          recursion descends and re-measures that leg directly.

        Both arrays are scored with the injected `scorer`; selection uses the temp
        scores (richer local signal) while the returned scores come from the
        permanent deviations (additive across levels).
        """

        # Envelope radii: (max, min) for each side (API expects outer, inner)
        r1_min, r1_max = h.get_min_max_distance(distances_start_to_act)
        r2_min, r2_max = h.get_min_max_distance(distances_act_to_end)
        r1outer, r1inner = r1_max, r1_min
        r2outer, r2inner = r2_max, r2_min

        # Rings query (k,), (k,2), (k,)
        (cand_ids, cand_coords, cand_pots), iterations = self.get_overlapping_rings_candidates(
            act_type,
            start_coord, end_coord,
            r1outer, r1inner, r2outer, r2inner,
            min_candidates=min_candidates,
            max_iterations=max_iterations,
        )

        k = 0 if cand_ids is None else cand_ids.size
        if k == 0:
            raise RuntimeError("No overlapping-rings candidates found.")

        # Deviations
        # Temp: Any deviation, even abstract deviation, at this level - for selection heuristics, then thrown away.
        # Permanent: only the lowest-level side(s) to avoid double counting (!!) when scores are added up by caller
        permanent_deviations = np.zeros(k, dtype=float)
        temp_deviations = np.zeros(k, dtype=float)
        if iterations > 0:
            if len(distances_start_to_act) == 1:
                permanent_deviations += h.get_distance_deviations(cand_coords, start_coord, distances_start_to_act[0])
            if len(distances_act_to_end) == 1:
                permanent_deviations += h.get_distance_deviations(cand_coords, end_coord, distances_act_to_end[0])

            temp_deviations += h.get_abstract_distance_deviations(cand_coords, start_coord, r1_min, r1_max)
            temp_deviations += h.get_abstract_distance_deviations(cand_coords, end_coord, r2_min, r2_max)

        else:
            # Sanity check
            temp_deviations += h.get_abstract_distance_deviations(cand_coords, start_coord, r1_min, r1_max)
            temp_deviations += h.get_abstract_distance_deviations(cand_coords, end_coord, r2_min, r2_max)
            if np.any(temp_deviations > 0.01):
                raise ValueError("Total deviations should be zero in no-iteration case.")

        temp_scores = self._score(scorer, potentials=cand_pots, dist_deviations=temp_deviations, act_type=act_type)
        scores = self._score(scorer, potentials=cand_pots, dist_deviations=permanent_deviations, act_type=act_type)

        sel_idx = selector.select(
            scores=temp_scores, # use temp scores for heuristics
            num_candidates=sel_candidates,
            strategy=selection_strategy,
            coords=cand_coords,  # some strategies may use spatial layout
            rng=rng,
        )

        return cand_ids[sel_idx], cand_coords[sel_idx], cand_pots[sel_idx], scores[sel_idx]
