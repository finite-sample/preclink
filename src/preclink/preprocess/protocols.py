"""Protocols for preprocessing operations."""

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    import pandas as pd


@runtime_checkable
class Preprocessor(Protocol):
    """Protocol for preprocessing operations."""

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess a DataFrame.

        Args:
            df: Input DataFrame.

        Returns:
            Preprocessed DataFrame.
        """
        ...
