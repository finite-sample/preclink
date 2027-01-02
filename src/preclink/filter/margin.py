"""Margin-based ambiguity filtering."""

from typing import TYPE_CHECKING

from preclink._typing import as_series, column, rows

if TYPE_CHECKING:
    import pandas as pd


class MarginFilter:
    """Remove ambiguous matches based on score margin.

    For each left record, removes the best match if the margin to the
    second-best match is below the threshold. Reciprocal mode requires
    unique, sufficiently separated first choices on both sides.
    """

    def __init__(self, margin: float, *, reciprocal: bool = False) -> None:
        """Initialize margin filter.

        Args:
            margin: Minimum acceptable margin.
            reciprocal: Compare with every rival for either endpoint.
        """
        self.margin = margin
        self.reciprocal = reciprocal

    def filter(self, pairs: pd.DataFrame) -> pd.DataFrame:
        """Remove ambiguous matches.

        Args:
            pairs: Scored pairs with left_index and score. Reciprocal mode
                also needs right_index and the full set of rivals.

        Returns:
            Filtered DataFrame with unambiguous matches.
        """
        if pairs.empty:
            return pairs

        if self.reciprocal:
            scores = column(pairs, "score")
            keep = scores.notna()
            # Both directions must see the original competition. A rejected
            # first choice must never promote a second choice on the other side.
            for endpoint in ("left_index", "right_index"):
                ids = column(pairs, endpoint)
                best = scores.groupby(ids).transform("max")
                first = scores.eq(best)
                unique = first.groupby(ids).transform("sum").eq(1)
                runner_up = as_series(scores.mask(first).groupby(ids).transform("max"))
                keep &= (
                    first
                    & unique
                    & (runner_up.isna() | (scores >= runner_up + self.margin))
                )
            return rows(pairs, keep).copy()

        keep_indices = []

        for left_idx in column(pairs, "left_index").unique():
            left_pairs = rows(
                pairs, column(pairs, "left_index") == left_idx
            ).sort_values("score", ascending=False)

            if len(left_pairs) == 1:
                keep_indices.append(left_pairs.index[0])
            elif len(left_pairs) >= 2:
                best_score = column(left_pairs, "score").iloc[0]
                second_score = column(left_pairs, "score").iloc[1]

                if best_score - second_score >= self.margin:
                    keep_indices.append(left_pairs.index[0])

        return pairs.loc[keep_indices].copy()
