import pytest

from podgoai.record.tc1_benchmark import (
    DEFAULT_BUDGET,
    STRATEGIES,
    Surface,
    benchmark,
    run_case,
)


def test_synthetic_benchmark_is_deterministic_and_within_shared_budgets():
    surface = Surface(
        "test_coupled",
        tone_optimum=0.58,
        level_optimum=0.46,
        coupling=0.2,
        curvature=0.1,
        noise=0.001,
    )
    first = benchmark((surface,))
    second = benchmark((surface,))

    assert [row["strategy"] for row in first] == list(STRATEGIES)
    assert first == second
    for row in first:
        assert row["hardware_measured"] is False
        assert row["unique_parameter_evaluations"] <= DEFAULT_BUDGET["max_parameter_evaluations"]
        assert row["new_b_renders"] <= DEFAULT_BUDGET["max_new_b_renders"]
        assert row["new_b_renders"] == row["unique_parameter_evaluations"] * 3


def test_benchmark_rejects_unknown_search_strategy():
    with pytest.raises(ValueError, match="unknown strategy"):
        run_case(Surface("linear", 0.6, 0.4), "not-a-strategy")
