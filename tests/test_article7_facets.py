"""Offline checks for article-7 facet ablation design."""

import pytest

from scripts.analyze_article7_facets import subset_cards, subset_names


def test_factorial_design_contains_each_singleton_pair_and_full_set() -> None:
    subsets = subset_names()
    assert list(subsets) == ["none", "f1", "f2", "f3", "f1+f2", "f1+f3", "f2+f3", "f1+f2+f3"]
    assert len({indices for indices in subsets.values()}) == 8


def test_subset_cards_preserves_baseline_and_selects_only_requested_facets() -> None:
    base = [object(), object()]
    facets = [object(), object(), object()]
    result = subset_cards(base, facets, (1, 3))
    assert result == [base[0], base[1], facets[0], facets[2]]
    assert all(result[i] is base[i] for i in range(2))
    with pytest.raises(ValueError):
        subset_cards(base, facets, (1, 1))
    with pytest.raises(ValueError):
        subset_cards(base, facets, (4,))
