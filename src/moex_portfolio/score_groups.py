"""Cross-sectional score diagnostics and tie-safe rules for consumers of the API."""

import math
from collections import Counter
from collections.abc import Iterable


class ScoreGroups:
    """One date and horizon. Results follow the caller's order, independent of ticker."""

    def __init__(self, scores: Iterable[float]):
        self._scores = tuple(scores)
        if not self._scores or not all(map(math.isfinite, self._scores)):
            raise ValueError("Expected a nonempty slice of finite scores")
        self._counts = Counter(self._scores)

    @property
    def distinct_scores(self) -> int:
        return len(self._counts)

    @property
    def constant_score(self) -> bool:
        return self.distinct_scores == 1

    @property
    def tied_fraction(self) -> float:
        tied = sum(n for n in self._counts.values() if n > 1)
        return tied / len(self._scores)

    def top_k_shares(self, k: int) -> tuple[float, ...] | None:
        """Split k selection slots across ties. A flat slice has no selection."""
        if type(k) is not int or not 1 <= k <= len(self._scores):
            raise ValueError("k must be an integer from 1 to the slice size")
        if self.constant_score:
            return None
        shares = {}
        remaining = k
        for score in sorted(self._counts, reverse=True):
            size = self._counts[score]
            slots = min(remaining, size)
            shares[score] = slots / size
            remaining -= slots
        return tuple(shares[s] for s in self._scores)

    def z_scores(self) -> tuple[float, ...]:
        """Population z-scores for the HRP tilt. Zero means a neutral multiplier."""
        n = len(self._scores)
        if self.constant_score:
            return (0.0,) * n
        # Shift and rescale first to retain small differences and avoid overflow.
        low, high = min(self._counts), max(self._counts)
        middle = low / 2 + high / 2
        scale = max(high - middle, middle - low)
        values = [(s - middle) / scale for s in self._scores]
        mean = math.fsum(values) / n
        std = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / n)
        return tuple((v - mean) / std for v in values)
