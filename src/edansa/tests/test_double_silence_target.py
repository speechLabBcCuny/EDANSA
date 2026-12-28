from unittest.mock import patch

import pytest
import torch

from edansa.datasets import AugmentingAudioDataset


@pytest.fixture(params=("cpu", "cuda:0"))
def sil_dataset(request):
    if request.param.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    device = torch.device(request.param)
    x = torch.tensor(
        [
            [[1.0, 1.0, 1.0, 1.0]],
            [[3.0, 3.0, 3.0, 3.0]],
            [[5.0, 5.0, 5.0, 5.0]],
            [[7.0, 7.0, 7.0, 7.0]],
        ],
        device=device,
    )
    y = torch.tensor(
        [
            [1.0, 0.0, 0.0],  # Sil-only
            [1.0, 0.0, 0.0],  # Sil-only
            [0.0, 0.0, 0.0],  # natural all-zero
            [0.0, 1.0, 0.0],  # another active label
        ],
        device=device,
    )
    return AugmentingAudioDataset(
        x,
        y,
        mono=True,
        non_associative_labels=[0],
        device=device,
    )


@pytest.mark.parametrize("coin", (0.2, 0.8))
@pytest.mark.parametrize("ids", ((0, 1), (1, 0)))
def test_two_silence_only_inputs_keep_silence_target(sil_dataset, coin, ids):
    dataset = sil_dataset
    left_x = dataset.get_x(ids[0])
    right_x = dataset.get_x(ids[1])
    source_y = dataset.y.clone()
    merge_draw = torch.tensor([0.5], device=dataset.device)
    coin_draw = torch.tensor([coin], device=dataset.device)

    with patch("torch.rand", side_effect=(merge_draw, coin_draw)) as rand:
        merged_x, merged_y = dataset.merge_samples(*ids)

    assert rand.call_count == 2
    assert torch.allclose(merged_x, (left_x + right_x) / 2)
    assert torch.equal(merged_y, torch.tensor([1.0, 0.0, 0.0], device=dataset.device))
    assert torch.equal(dataset.y, source_y)


@pytest.mark.parametrize(
    ("ids", "coin", "expected_x_index", "expected_y"),
    (
        ((0, 2), 0.2, 0, (1.0, 0.0, 0.0)),
        ((0, 2), 0.8, None, (0.0, 0.0, 0.0)),
        ((0, 3), 0.2, 0, (1.0, 0.0, 0.0)),
        ((0, 3), 0.8, None, (0.0, 1.0, 0.0)),
    ),
)
def test_single_silence_and_other_inputs_keep_existing_behavior(
        sil_dataset, ids, coin, expected_x_index, expected_y):
    dataset = sil_dataset
    left_x = dataset.get_x(ids[0])
    right_x = dataset.get_x(ids[1])
    merge_draw = torch.tensor([0.5], device=dataset.device)
    coin_draw = torch.tensor([coin], device=dataset.device)

    with patch("torch.rand", side_effect=(merge_draw, coin_draw)):
        merged_x, merged_y = dataset.merge_samples(*ids)

    if expected_x_index is None:
        expected_x = (left_x + right_x) / 2
    else:
        expected_x = dataset.get_x(expected_x_index)
    assert torch.allclose(merged_x, expected_x)
    assert torch.equal(
        merged_y,
        torch.tensor(expected_y, device=dataset.device),
    )


def test_two_natural_all_zero_inputs_remain_zero(sil_dataset):
    dataset = sil_dataset
    left_x = dataset.get_x(2)
    right_x = dataset.get_x(2)
    merge_draw = torch.tensor([0.5], device=dataset.device)

    with patch("torch.rand", return_value=merge_draw) as rand:
        merged_x, merged_y = dataset.merge_samples(2, 2)

    assert rand.call_count == 1
    assert torch.allclose(merged_x, (left_x + right_x) / 2)
    assert torch.equal(merged_y, torch.zeros(3, device=dataset.device))


def test_silence_with_another_label_still_uses_coin(sil_dataset):
    dataset = sil_dataset
    dataset.y[1, 1] = 1
    draw = torch.tensor([0.8], device=dataset.device)
    with patch("torch.rand", return_value=draw):
        _, merged_y = dataset.merge_samples(0, 1)

    assert torch.equal(merged_y, torch.tensor([0., 1., 0.], device=dataset.device))
