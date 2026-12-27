"""Tests for the pipeline builder and executor."""

import pandas as pd
import pytest

from preclink import ExactComparison, Pipeline, StringComparison
from preclink.core.pipeline import PipelineBuilder
from preclink.core.result import LinkageResult


class TestPipelineBuilder:
    def test_fluent_interface(self):
        builder = PipelineBuilder()
        result = (
            builder.preprocess(lowercase=True)
            .block(on="state")
            .score(comparisons=[StringComparison("name")])
            .filter(min_score=0.5)
            .decide(method="hungarian")
        )
        assert result is builder

    def test_build_requires_score(self):
        builder = PipelineBuilder()
        with pytest.raises(ValueError, match="Score configuration"):
            builder.build()

    def test_build_with_minimum_config(self):
        pipeline = (
            PipelineBuilder().score(comparisons=[StringComparison("name")]).build()
        )
        assert pipeline is not None


class TestPipeline:
    def test_basic_linkage(self, sample_left_df, sample_right_df):
        result = (
            Pipeline()
            .preprocess(lowercase=True)
            .block(on="state")
            .score(
                comparisons=[
                    StringComparison("first_name"),
                    StringComparison("last_name"),
                ]
            )
            .filter(min_score=0.7)
            .decide(method="hungarian")
            .build()
            .link(sample_left_df, sample_right_df)
        )

        assert isinstance(result, LinkageResult)
        assert isinstance(result.matches, pd.DataFrame)
        assert result.diagnostics is not None

    def test_exact_matching(self, exact_match_left, exact_match_right):
        result = (
            Pipeline()
            .score(
                comparisons=[
                    ExactComparison("name"),
                    ExactComparison("city"),
                ]
            )
            .filter(min_score=1.0)
            .decide(method="hungarian")
            .build()
            .link(exact_match_left, exact_match_right)
        )

        assert len(result.matches) == 2

    def test_no_matches(self, no_match_left, no_match_right):
        result = (
            Pipeline()
            .block(on="state")
            .score(comparisons=[StringComparison("name")])
            .filter(min_score=0.9)
            .decide(method="hungarian")
            .build()
            .link(no_match_left, no_match_right)
        )

        assert len(result.matches) == 0

    def test_with_crosswalk(self):
        left = pd.DataFrame(
            {
                "name": ["Alice"],
                "state": ["California"],
            }
        )
        right = pd.DataFrame(
            {
                "name": ["Alice"],
                "state": ["CA"],
            }
        )

        result = (
            Pipeline()
            .block(on="state", crosswalk={"California": "CA"})
            .score(comparisons=[StringComparison("name")])
            .filter(min_score=0.9)
            .decide(method="hungarian")
            .build()
            .link(left, right)
        )

        assert len(result.matches) == 1

    def test_different_decision_methods(self, sample_left_df, sample_right_df):
        for method in ["hungarian", "greedy", "row_sequential"]:
            result = (
                Pipeline()
                .block(on="state")
                .score(comparisons=[StringComparison("first_name")])
                .filter(min_score=0.5)
                .decide(method=method)
                .build()
                .link(sample_left_df, sample_right_df)
            )
            assert isinstance(result, LinkageResult)

    def test_margin_filter(self, sample_left_df, sample_right_df):
        result = (
            Pipeline()
            .block(on="state")
            .score(comparisons=[StringComparison("first_name")])
            .filter(min_score=0.5, margin=0.1)
            .decide(method="hungarian")
            .build()
            .link(sample_left_df, sample_right_df)
        )

        assert isinstance(result, LinkageResult)


class TestLinkageResult:
    def test_inspect(self, sample_left_df, sample_right_df):
        result = (
            Pipeline()
            .block(on="state")
            .score(comparisons=[StringComparison("first_name")])
            .filter(min_score=0.5)
            .decide(method="hungarian")
            .build()
            .link(sample_left_df, sample_right_df)
        )

        report = result.inspect()
        assert report.diagnostics is not None
        summary = report.summary()
        assert "Linkage Report" in summary

    def test_merge_left(self, exact_match_left, exact_match_right):
        result = (
            Pipeline()
            .score(comparisons=[ExactComparison("name")])
            .filter(min_score=1.0)
            .decide(method="hungarian")
            .build()
            .link(exact_match_left, exact_match_right)
        )

        merged = result.merge_left()
        assert len(merged) == len(exact_match_left)

    def test_merge_right(self, exact_match_left, exact_match_right):
        result = (
            Pipeline()
            .score(comparisons=[ExactComparison("name")])
            .filter(min_score=1.0)
            .decide(method="hungarian")
            .build()
            .link(exact_match_left, exact_match_right)
        )

        merged = result.merge_right()
        assert len(merged) == len(exact_match_right)


def test_reciprocal_margin_sees_rivals_below_cutoff():
    left = pd.DataFrame({"name": ["abcde"]})
    right = pd.DataFrame({"name": ["abcde", "abcdf"]})

    def link(a, b, reciprocal):
        return (
            Pipeline()
            .score([StringComparison("name", algorithm="levenshtein")])
            .filter(min_score=0.9, margin=0.25, reciprocal=reciprocal)
            .build()
            .link(a, b)
            .matches
        )

    assert len(link(left, right, False)) == 1
    assert link(left, right, True).empty
    assert link(right, left, True).empty


def test_reciprocal_blocks_ties_and_never_promotes_an_alternative():
    from preclink import MarginFilter

    pairs = pd.DataFrame(
        {
            "left_index": [1, 2, 2, 3, 4, 5],
            "right_index": [10, 10, 20, 30, 30, 40],
            "score": [0.98, 0.96, 0.99, 0.95, 0.95, 0.92],
        }
    )
    # 2 prefers 20, but it is still 1's close competitor for 10.
    result = MarginFilter(0.04, reciprocal=True).filter(pairs)
    assert result.index.tolist() == [5]
    for swapped in (
        pairs,
        pairs.rename(
            columns={"left_index": "right_index", "right_index": "left_index"}
        ),
    ):
        assert MarginFilter(0, reciprocal=True).filter(swapped).index.tolist() == [
            0,
            2,
            5,
        ]
