"""Regression checks for fold-specific question selection preparation.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import pandas as pd
import pytest

from adaptive_self_assessment.components.selector import (
    QuestionSelector,
    SelectionStrategy,
    compute_importance_order,
    compute_redundancy_matrix,
    prepare_selection,
)


@pytest.fixture
def training_data():
    return pd.DataFrame({
        "q1": [0, 0, 1, 1, 2, 2],
        "q2": [0, 1, 0, 1, 0, 1],
        "q3": [2, 2, 1, 1, 0, 0],
        "overall": [0, 0, 1, 1, 2, 2],
    })


@pytest.mark.parametrize("strategy", [
    SelectionStrategy.RANDOM,
    SelectionStrategy.RUBRIC_BASED_MAXREV,
    SelectionStrategy.RUBRIC_BASED_MRMR,
    SelectionStrategy.INTER_ITEM_RELEVANCE_ALL,
    SelectionStrategy.INTER_ITEM_RELEVANCE_UNANSWERED,
    SelectionStrategy.INTER_ITEM_MRMR_UNANSWERED,
])
def test_prepare_selection_preserves_existing_statistics(training_data, strategy):
    columns = ["q1", "q2", "q3"]
    prepared = prepare_selection(training_data, columns, "overall", strategy)
    if strategy == SelectionStrategy.RANDOM:
        assert prepared.importance_order is None
        assert prepared.redundancy is None
    elif strategy in {
        SelectionStrategy.RUBRIC_BASED_MAXREV,
        SelectionStrategy.RUBRIC_BASED_MRMR,
        SelectionStrategy.INTER_ITEM_RELEVANCE_ALL,
    }:
        assert prepared.importance_order == compute_importance_order(
            training_data, columns, "overall", strategy
        )
        assert prepared.redundancy is None
    else:
        pd.testing.assert_frame_equal(
            prepared.redundancy, compute_redundancy_matrix(training_data, columns)
        )
        assert prepared.importance_order is None

    selector = QuestionSelector(
        strategy=strategy,
        seed=42,
        importance_order=prepared.importance_order,
        redundancy=prepared.redundancy,
    )
    assert selector.select(columns, A=[]) in columns
