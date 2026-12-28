"""Compare the sorted-count implementation with the original sklearn loop."""

import warnings

import numpy as np
import pytest
import torch

from edansa.metrics import F1_Score_with_Optimal_Threshold


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape", [(43,), (43, 3)])
@pytest.mark.parametrize("thresholds", [
    np.arange(0, 1, 0.001),
    [0.0, 0.1, 0.5, 0.50000001, 0.9, 1.0],
    np.array([0.9, 0.1, 0.5, 0.5], dtype=np.float32),
])
def test_matches_sklearn(dtype, shape, thresholds):
    generator = torch.Generator().manual_seed(42)
    logits = torch.randn(shape, generator=generator, dtype=dtype)
    targets = torch.randint(0, 2, shape, generator=generator)
    metric = F1_Score_with_Optimal_Threshold(thresholds=thresholds)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        expected = metric._compute_thresholds_reference(logits, targets)
    actual = metric._compute_fn_with_optimal_threshold(logits, targets)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_threshold_boundaries_follow_numpy_scalar_comparisons(dtype):
    # Include scalar thresholds on either side of a float32 representable
    # probability, where NumPy 1 and 2 can promote comparisons differently.
    logits = torch.tensor([-4., -1., 0., 1., 4.], dtype=dtype)
    targets = torch.tensor([0, 1, 1, 0, 1])
    p = float(1 / (1 + np.exp(-np.array([1.], dtype=np.float32)))[0])
    thresholds = np.array([p - 1e-9, p, p + 1e-9, 0.5 + 1e-9])
    for t in thresholds:
        metric = F1_Score_with_Optimal_Threshold(thresholds=[t])
        np.testing.assert_allclose(
            metric._compute_fn_with_optimal_threshold(logits, targets),
            metric._compute_thresholds_reference(logits, targets),
            rtol=0, atol=1e-15,
        )


@pytest.mark.parametrize("targets", [[0, 0, 0], [1, 1, 1], [0, 1, 0]])
def test_degenerate_classes_and_nan_logits(targets):
    logits = torch.tensor([float("nan"), float("inf"), float("-inf")])
    targets = torch.tensor(targets)
    metric = F1_Score_with_Optimal_Threshold(thresholds=[-1., 0., 0.5, 1., 2.])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        expected = metric._compute_thresholds_reference(logits, targets)
    np.testing.assert_allclose(
        metric._compute_fn_with_optimal_threshold(logits, targets),
        expected, rtol=0, atol=1e-15,
    )


def test_nonbinary_targets_use_reference_error():
    metric = F1_Score_with_Optimal_Threshold(thresholds=[0.5])
    logits = torch.tensor([0., 1., -1.])
    targets = torch.tensor([0, 1, 2])
    with pytest.raises(ValueError):
        metric._compute_fn_with_optimal_threshold(logits, targets)


def test_ignite_metric_integration():
    metric = F1_Score_with_Optimal_Threshold(thresholds=[0.25, 0.5, 0.75])
    logits = torch.tensor([[0., 1.], [1., -1.], [-1., 0.]])
    targets = torch.tensor([[1, 1], [1, 0], [0, 1]])
    metric.update((logits, targets))
    np.testing.assert_allclose(
        metric.compute(), metric._compute_thresholds_reference(logits, targets),
        rtol=0, atol=1e-15,
    )
