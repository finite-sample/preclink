"""Hungarian algorithm for optimal assignment."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


class HungarianDecision:
    """Optimal assignment using maximum-weight bipartite matching.

    Maximizes total matching score while ensuring each record is matched
    at most once. Leaving a record unmatched contributes zero to the total.

    Implementation note:
        Uses scipy.optimize.linear_sum_assignment which internally implements
        the Jonker-Volgenant algorithm (since scipy 1.4.0), an improvement
        over the original Hungarian algorithm with better worst-case complexity.
        See: https://doi.org/10.1007/BF02278710
    """

    def decide(self, scored_pairs: pd.DataFrame) -> pd.DataFrame:
        """Select optimal matches using Hungarian algorithm.

        Args:
            scored_pairs: DataFrame with 'left_index', 'right_index', and 'score'.

        Returns:
            DataFrame with optimal matches.
        """
        if scored_pairs.empty:
            return scored_pairs

        left, left_ids = pd.factorize(scored_pairs["left_index"], sort=False)
        right, right_ids = pd.factorize(scored_pairs["right_index"], sort=False)
        scores = scored_pairs["score"].to_numpy(dtype=float)
        if not np.isfinite(scores).all():
            raise ValueError("Assignment scores must be finite.")

        # Any partial matching can be completed using zero-weight cells.
        # Only cells backed by an eligible input row become output links.
        weights = np.zeros((len(left_ids), len(right_ids)))
        source_rows: dict[tuple[int, int], int] = {}
        for pos, (i, j, score) in enumerate(zip(left, right, scores, strict=True)):
            if i < 0 or j < 0 or score < 0:
                continue
            if (i, j) not in source_rows or score > weights[i, j]:
                weights[i, j] = score
                source_rows[i, j] = pos

        rows, cols = linear_sum_assignment(weights, maximize=True)
        selected = [
            source_rows[pair]
            for pair in zip(rows, cols, strict=True)
            if pair in source_rows
        ]
        return scored_pairs.iloc[selected]
