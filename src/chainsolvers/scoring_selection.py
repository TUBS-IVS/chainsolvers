import numpy as np
import logging
import numbers
from collections.abc import Mapping
from enum import Enum
from types import MappingProxyType

from . import helpers as h

logger = logging.getLogger(__name__)

"""
Scoring and selection assumes the general layout of several equal-len np arrs, holding e.g. ids, coords, potentials;
though it is agnostic about what they actually hold as long as they are equal-len np arrays.
The Selector thus just returns indices.
"""


class ScoreMode(str, Enum):
    """Which signals a :class:`Scorer` turns into a score."""
    GEOMETRIC = "geometric"   # distance deviation only (potentials ignored)
    POTENTIAL = "potential"   # location potential only (geometry ignored)
    COMBINED = "combined"     # weighted blend of both


class Scorer:
    """
    Turn candidate attributes into a 1-D score array where **higher is better**.

    The `mode` selects which signals contribute:

    - ``"geometric"`` (default): only distance deviation matters; potentials are
      ignored. ``score = -dist_dev_weight * dist_deviations``. With the default
      weight (1.0) this is exactly ``-dist_deviations`` — the historical behaviour,
      so existing runs are unaffected.
    - ``"potential"``: only location potential matters; geometry is ignored.
      ``score = pot_weight * potentials``.
    - ``"combined"``: weighted blend,
      ``score = pot_weight * potentials - dist_dev_weight * dist_deviations``.

    Note: in ``"combined"`` mode potentials and distance deviations live on
    different scales (e.g. arbitrary attractiveness units vs. metres), so pick
    `pot_weight`/`dist_dev_weight` accordingly (or pre-scale potentials upstream).
    Scores are intentionally left un-normalised: CARLA sums per-segment scores as
    it recurses, so normalising here would make scores non-additive across levels.

    Configure once and hand to :func:`chainsolvers.setup`, e.g.::

        cs.setup(..., scorer=cs.Scorer(mode="potential"))

    Parameters
    ----------
    activity_weights : mapping, optional
        Per-activity-type overrides of the global weights, ``{act_type: {"pot_weight": w,
        "dist_dev_weight": w}}``. Every entry must hold both keys (no partial entries, so no
        silent fallback to the global value). Keys are activity type names (non-empty strings
        without surrounding whitespace); values are real numbers >= 0 and finite (no bool, no
        strings). A missing or unknown key, a non-mapping entry or any invalid key or value
        raises ``ValueError``. The mapping is stored as a read-only copy (``MappingProxyType``).
        ``run.setup`` additionally rejects types that are not location types. The override applies only
        when :meth:`score` is called with that ``act_type``; for ``act_type=None`` or a type
        without an entry the global pair applies, so a scorer without ``activity_weights``
        scores exactly as before. Only the CARLA family applies the overrides; the DP solvers
        (``dp.py``) refuse a scorer with non-empty ``activity_weights`` at construction.
    """

    _WEIGHT_KEYS = ("pot_weight", "dist_dev_weight")

    def __init__(
        self,
        mode: "str | ScoreMode" = ScoreMode.GEOMETRIC,
        *,
        pot_weight: float = 1.0,
        dist_dev_weight: float = 1.0,
        attr_transform: str = "linear",
        activity_weights: "Mapping[str, Mapping[str, float]] | None" = None,
    ):
        self.mode = ScoreMode(mode)
        self.pot_weight = float(pot_weight)
        self.dist_dev_weight = float(dist_dev_weight)
        # attractiveness form applied to potentials in POTENTIAL/COMBINED modes: "linear" (raw P,
        # the historical default), "log1p" (= log(1+P), the calibrated-MNL form), or "log".
        self.attr_transform = str(attr_transform)
        # validated, read-only copy: {act_type: {"pot_weight": float, "dist_dev_weight": float}}
        self.activity_weights = self._validate_activity_weights(activity_weights)

    @classmethod
    def _validate_activity_weights(cls, activity_weights) -> Mapping:
        if activity_weights is None:
            return MappingProxyType({})
        if not isinstance(activity_weights, Mapping):
            raise ValueError("activity_weights must be a mapping {act_type: {weight_name: value}}.")
        out: dict = {}
        for act_type, entry in activity_weights.items():
            if not isinstance(act_type, str) or not act_type or act_type != act_type.strip():
                raise ValueError(
                    f"activity_weights keys must be non-empty strings without surrounding "
                    f"whitespace (activity type names), got {act_type!r}."
                )
            if not isinstance(entry, Mapping):
                raise ValueError(
                    f"activity_weights[{act_type!r}] must be a mapping holding both "
                    f"{cls._WEIGHT_KEYS}, got {entry!r}."
                )
            unknown = sorted(str(k) for k in entry if k not in cls._WEIGHT_KEYS)
            if unknown:
                raise ValueError(
                    f"activity_weights[{act_type!r}] has unknown key(s) {unknown}; "
                    f"allowed keys are {cls._WEIGHT_KEYS}."
                )
            missing = [k for k in cls._WEIGHT_KEYS if k not in entry]
            if missing:
                raise ValueError(
                    f"activity_weights[{act_type!r}] must hold both {cls._WEIGHT_KEYS}; "
                    f"missing {missing}."
                )
            clean = {}
            for key, value in entry.items():
                # bool is an int subclass but never a meaningful weight; strings are not parsed
                if isinstance(value, bool) or not isinstance(value, numbers.Real):
                    raise ValueError(
                        f"activity_weights[{act_type!r}][{key!r}] must be a real number "
                        f"(not bool or str), got {value!r}."
                    )
                w = float(value)
                if not np.isfinite(w) or w < 0.0:
                    raise ValueError(
                        f"activity_weights[{act_type!r}][{key!r}] must be finite and >= 0, got {value!r}."
                    )
                clean[key] = w
            out[act_type] = MappingProxyType(clean)
        return MappingProxyType(out)

    def _weights_for(self, act_type: "str | None") -> "tuple[float, float]":
        """(pot_weight, dist_dev_weight) for ``act_type``: its override where given, else the global pair."""
        override = self.activity_weights.get(act_type) if act_type is not None else None
        if override is None:
            return self.pot_weight, self.dist_dev_weight
        return override["pot_weight"], override["dist_dev_weight"]

    def _attr(self, potentials: np.ndarray) -> np.ndarray:
        p = np.asarray(potentials, dtype=float)
        if self.attr_transform in ("linear", "none"):
            return p
        if self.attr_transform == "log":
            return np.log(np.maximum(p, 1e-9))
        return np.log1p(p)

    def score(
        self,
        *,
        potentials: np.ndarray | None = None,
        dist_deviations: np.ndarray | None = None,
        act_type: str | None = None,
    ) -> np.ndarray:
        """Return raw (non-normalized) scores, 1-D (k,), higher = better.

        `act_type` selects the per-activity weights from ``activity_weights``; without it, or
        for a type without an entry, the global weights apply.
        """
        pot_weight, dist_dev_weight = self._weights_for(act_type)

        if self.mode is ScoreMode.GEOMETRIC:
            if dist_deviations is None:
                raise ValueError("Geometric scoring requires dist_deviations.")
            return -dist_dev_weight * np.asarray(dist_deviations, dtype=float)

        if self.mode is ScoreMode.POTENTIAL:
            if potentials is None:
                raise ValueError("Potential scoring requires potentials.")
            return pot_weight * self._attr(potentials)

        # ScoreMode.COMBINED
        if potentials is None or dist_deviations is None:
            raise ValueError("Combined scoring requires both potentials and dist_deviations.")
        return (
            pot_weight * self._attr(potentials)
            - dist_dev_weight * np.asarray(dist_deviations, dtype=float)
        )


class Selector:
    # ---------- normalization helpers ----------
    @staticmethod
    def _log_nonfinite(scores: np.ndarray, where: str) -> None:
        bad = ~np.isfinite(scores)
        if bad.any():
            n_bad = int(bad.sum())
            # show up to 3 examples to avoid log spam
            ex = scores[bad][:3]
            logger.debug(
                f"[Selector:{where}] Detected {n_bad} non-finite score(s) "
                f"(e.g., {ex}). Treating them as missing."
            )

    @staticmethod
    def _normalized_weights(scores: np.ndarray, where: str) -> np.ndarray:
        """
        Shift+scale to [0,1] for probabilities/cutoffs.
        Non-finite -> NaN -> weight 0. If degenerate, return uniform.
        """
        s = np.asarray(scores, dtype=float)
        if logger.isEnabledFor(logging.DEBUG):
            Selector._log_nonfinite(s, where=where)

        # mark non-finite as NaN and ignore in nanmin/nanmax
        s = s.copy()
        s[~np.isfinite(s)] = np.nan

        smin = np.nanmin(s) if np.isnan(s).sum() < s.size else np.nan
        smax = np.nanmax(s) if np.isnan(s).sum() < s.size else np.nan

        if not np.isfinite(smin) or not np.isfinite(smax):
            # all were non-finite -> uniform
            return np.full(s.size, 1.0 / s.size)

        span = smax - smin
        if not np.isfinite(span) or span <= 0.0:
            # all equal finite values -> uniform
            return np.full(s.size, 1.0 / s.size)

        w = (s - smin) / span                 # affine map to [0,1]
        w[~np.isfinite(w)] = 0.0              # NaNs (from non-finite inputs) -> 0 weight
        tot = w.sum()
        if not np.isfinite(tot) or tot <= 0.0:
            return np.full(s.size, 1.0 / s.size)
        return w / tot

    @staticmethod
    def _normalized_nonneg(scores: np.ndarray, where: str) -> np.ndarray:
        """
        Shift+scale to [0,1] but NOT renormalized to sum=1 (useful for cutoffs).
        Non-finite -> 0.
        """
        s = np.asarray(scores, dtype=float)
        if logger.isEnabledFor(logging.DEBUG):
            Selector._log_nonfinite(s, where=where)
        s = s.copy()
        finite = np.isfinite(s)
        if not finite.any():
            return np.zeros_like(s)

        smin = np.nanmin(s)
        smax = np.nanmax(s)
        span = smax - smin
        if not np.isfinite(span) or span <= 0.0:
            out = np.zeros_like(s)
            out[finite] = 1.0   # all equal -> treat as equal 1.0
            return out

        out = np.zeros_like(s)
        out[finite] = (s[finite] - smin) / span
        # non-finite remain 0
        return out

    # ---------- selection ----------
    @staticmethod
    def select(
        scores: np.ndarray,
        num_candidates: int,
        strategy: str = "monte_carlo",
        *,
        coords: np.ndarray | None = None,
        top_portion: float = 0.5,
        num_cells_x: int | None = None,
        num_cells_y: int | None = None,
        temperature: float = 1.0,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """
        Returns indices (n,) of selected candidates.
        - Scorer may emit any real values (neg/pos, finite/non-finite).
        - This method normalizes safely for probability-based steps and for cutoffs.
        """
        scores = np.asarray(scores, dtype=float)
        assert scores.ndim == 1 and scores.size > 0

        if num_candidates >= scores.size:
            idx = np.arange(scores.size, dtype=np.intp)
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"Wanted {num_candidates} >= {scores.size}. Selecting all.")
            return idx

        if rng is None:
            rng = np.random.default_rng()

        if strategy == "monte_carlo":
            # shift+scale -> probs
            p = Selector._normalized_weights(scores, where="monte_carlo")
            idx = rng.choice(scores.size, size=num_candidates, p=p, replace=False)

        elif strategy == "top_n":
            # pure ranking uses raw scores (normalization not needed)
            idx = np.argpartition(scores, -num_candidates)[-num_candidates:]
            idx = idx[np.argsort(scores[idx])[::-1]]

        elif strategy == "mixed":
            num_top = int(np.ceil(num_candidates * top_portion))
            num_mc  = num_candidates - num_top

            top_idx = np.argpartition(scores, -num_top)[-num_top:]
            top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

            if num_mc > 0:
                rest = np.setdiff1d(np.arange(scores.size, dtype=np.intp), top_idx, assume_unique=False)
                if rest.size > 0:
                    p = Selector._normalized_weights(scores[rest], where="mixed_rest")
                    mc_idx = rng.choice(rest, size=num_mc, p=p, replace=False)
                    idx = np.concatenate([top_idx[:num_top], mc_idx])
                else:
                    idx = top_idx[:num_candidates]
            else:
                idx = top_idx[:num_candidates]

        elif strategy == "mnl":
            # Proper MNL / softmax draw: p ∝ exp(score / temperature). Scores are
            # utilities (higher = better), so this is the canonical discrete-choice
            # probability. Unlike "monte_carlo" (which samples from an affine min-max
            # rescale of the scores), this follows the choice model itself -- use it
            # when the sampled distribution must match the model, not just be "weighted".
            # NOTE: with CARLA's deviation-based scores this is a *soft-argmin* (samples
            # around the observed distance), so it stays input-conditioned; it does not
            # by itself reproduce a calibrated free-leg distance distribution.
            s = np.asarray(scores, dtype=float).copy()
            finite = np.isfinite(s)
            if not finite.any():
                p = np.full(s.size, 1.0 / s.size)
            else:
                s[~finite] = -np.inf
                s = s - s[finite].max()                 # stability; shift cancels in softmax
                w = np.exp(s / max(float(temperature), 1e-12))
                w[~np.isfinite(w)] = 0.0
                tot = w.sum()
                p = w / tot if (np.isfinite(tot) and tot > 0.0) else np.full(s.size, 1.0 / s.size)
            idx = rng.choice(scores.size, size=num_candidates, p=p, replace=False)

        elif strategy == "spatial_downsample":
            assert coords is not None, "coords required for spatial_downsample"
            if num_cells_x is None:
                num_cells_x = max(1, int(np.sqrt(num_candidates)) + 1)
            if num_cells_y is None:
                num_cells_y = num_cells_x
            keep = h.even_spatial_downsample(coords, num_cells_x, num_cells_y)
            idx = np.asarray(keep[:num_candidates], dtype=np.intp)

        elif strategy == "top_n_spatial_downsample":
            assert coords is not None, "coords required for top_n_spatial_downsample"

            # Use shifted+scaled [0,1] for cutoff/ties (robust to all-negative/all-positive/NaN/inf)
            safe = Selector._normalized_nonneg(scores, where="top_n_spatial_downsample")
            sorted_idx = np.argsort(safe)[::-1]

            if num_candidates >= sorted_idx.size:
                return sorted_idx.astype(np.intp, copy=False)

            cutoff = safe[sorted_idx[num_candidates - 1]]
            strictly_better = sorted_idx[safe[sorted_idx] > cutoff]
            ties_at_cutoff  = np.flatnonzero(safe == cutoff)

            need = num_candidates - strictly_better.size
            if need <= 0:
                idx = strictly_better[:num_candidates]
            else:
                num_cells = max(1, int(np.sqrt(need)) + 1)
                keep = h.even_spatial_downsample(coords[ties_at_cutoff], num_cells, num_cells)
                idx = np.concatenate([strictly_better, ties_at_cutoff[np.asarray(keep[:need], dtype=int)]])

        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        return np.asarray(idx, dtype=np.intp)
