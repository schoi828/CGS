"""Synthetic metric conventions used in the released experiment runner."""
import pytest

from cgs.metrics import boundary_f1, evaluate_document, pk, window_diff


@pytest.mark.parametrize("boundaries,n", [([0], 10), ([0, 5], 10), ([], 0), ([0, 3, 9], 12)])
def test_matching_segmentation_has_zero_window_error(boundaries, n):
    assert pk(boundaries, boundaries, n) == 0
    assert window_diff(boundaries, boundaries, n) == 0


def test_pk_default_uses_floor_half_reference_mean_length():
    # Mean length 5 yields k=2 rather than rounding 2.5 upward.
    assert pk([0, 5], [0, 6], 10) == pk([0, 5], [0, 6], 10, k=2)
    assert window_diff([0, 5], [0, 6], 10) == window_diff([0, 5], [0, 6], 10, k=2)


def test_boundary_f1_matches_each_reference_at_most_once():
    assert boundary_f1([0, 5], [0, 4, 6]) == {
        "precision": .5, "recall": 1., "f1": .6667,
    }


def test_empty_reference_convention_is_preserved():
    assert boundary_f1([], [])["f1"] == 1
    assert boundary_f1([], [0])["f1"] == 0
    assert boundary_f1([0], [0])["f1"] == 1


def test_document_metrics_return_the_existing_precision():
    result = evaluate_document([0, 5], [0, 6], 10)
    assert result == {"pk": .25, "wd": .25, "precision": 1., "recall": 1., "f1": 1., "b": .75}
