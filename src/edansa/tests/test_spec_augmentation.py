"""Regression tests for SpecAugment masking and configuration."""

import math

import pytest
import torch

from edansa import modelarchs, runargs


def test_drop_stripes_uses_frequency_and_time_axes(monkeypatch):
    """dim 1 masks frequency and dim 2 masks time for (C, F, T) tensors."""
    def fixed_randint(*args, **kwargs):
        # One stripe of width one, starting at index one.
        return torch.tensor([1])

    monkeypatch.setattr(torch, 'randint', fixed_randint)

    frequency = torch.ones(1, 4, 5)
    time = torch.ones(1, 4, 5)
    frequency_out = modelarchs.DropStripes(1, 3, 1)(frequency)
    time_out = modelarchs.DropStripes(2, 3, 1)(time)

    assert frequency_out.shape == (1, 4, 5)
    assert torch.all(frequency_out[:, 1:2, :] == 0)
    assert torch.all(frequency_out[:, :1, :] == 1)
    assert torch.all(time_out[:, :, 1:2] == 0)
    assert torch.all(time_out[:, :, :1] == 1)


def test_drop_stripes_preserves_tensor_and_tuple_inputs(monkeypatch):
    monkeypatch.setattr(torch, 'randint', lambda *args, **kwargs: torch.tensor([0]))
    augmenter = modelarchs.DropStripes(1, 2, 1)
    tensor = torch.ones(1, 3, 4)
    label = torch.tensor([1.0])

    tensor_result = augmenter(tensor)
    tuple_result = augmenter((tensor.clone(), label))

    assert isinstance(tensor_result, torch.Tensor)
    assert isinstance(tuple_result, tuple)
    assert tuple_result[1] is label


def test_spec_augmentation_probability_gates_both_masks_once(monkeypatch):
    calls = []

    def record_transform(self, feature, total_width):
        calls.append(self.dim)

    monkeypatch.setattr(modelarchs.DropStripes, 'transform_slice',
                        record_transform)
    monkeypatch.setattr(torch, 'rand', lambda shape: torch.tensor(0.25))
    augmenter = modelarchs.SpecAugmentation(4, 1, 3, 1, probability=0.5)
    label = torch.tensor([1.0])

    result = augmenter((torch.ones(1, 4, 5), label))

    assert calls == [1, 2]
    assert result[1] is label


def test_spec_augmentation_probability_can_skip_without_masking(monkeypatch):
    calls = []

    def record_transform(self, feature, total_width):
        calls.append(self.dim)

    monkeypatch.setattr(modelarchs.DropStripes, 'transform_slice',
                        record_transform)
    monkeypatch.setattr(torch, 'rand', lambda shape: torch.tensor(0.75))
    augmenter = modelarchs.SpecAugmentation(4, 1, 3, 1, probability=0.5)
    source = (torch.ones(1, 4, 5), torch.tensor([1.0]))

    result = augmenter(source)

    assert calls == []
    assert result is source


@pytest.mark.parametrize('value', [float('nan'), -0.01, 1.01, True, 'half'])
def test_spec_augmentation_rejects_invalid_probability(value):
    expected = TypeError if isinstance(value, (bool, str)) else ValueError
    with pytest.raises(expected, match='probability'):
        modelarchs.SpecAugmentation(4, 1, 3, 1, probability=value)


def test_probability_endpoints_do_not_draw_gate(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError('endpoint must not draw a gate')

    monkeypatch.setattr(torch, 'rand', fail)
    source = torch.ones(1, 4, 5)
    assert modelarchs.SpecAugmentation(4, 0, 3, 0,
                                      probability=0.0)(source) is source
    # With zero stripe counts this also exercises the always-apply endpoint
    # without introducing an unrelated randint draw.
    assert modelarchs.SpecAugmentation(4, 0, 3, 0,
                                      probability=1.0)(source) is source


def test_probability_cli_and_default():
    parser = runargs.get_parser()
    assert parser.parse_args([]).spec_augment_probability is None
    assert math.isclose(
        parser.parse_args(['--spec_augment_probability', '0.25']).
        spec_augment_probability, 0.25)


@pytest.mark.parametrize('value', ['nan', '-0.1', '1.1'])
def test_probability_cli_rejects_invalid_values(value):
    with pytest.raises(SystemExit):
        runargs.get_parser().parse_args(['--spec_augment_probability', value])
