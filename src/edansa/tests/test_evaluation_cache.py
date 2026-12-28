import importlib.util
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from torchvision.transforms import Compose

from edansa.datasets import audioDataset, AugmentingAudioDataset
from edansa import evaluation_cache
from edansa.evaluation_cache import cache_evaluation_datasets, FeatureCache
from edansa.modelarchs import WaveToTensor


@pytest.fixture
def evaluation_data():
    generator = torch.Generator().manual_seed(7)
    waves = torch.randn(4, 1, 8192, generator=generator)
    labels = torch.tensor([[0., 1.], [1., 0.], [1., 1.], [0., 0.]])
    transform = Compose([WaveToTensor(12, 48000, torch.device('cpu'), 'logmel')])
    return {
        split: audioDataset(waves, labels, transform=transform)
        for split in ('val', 'test')
    }


def test_cache_matches_features_labels_order_and_rng(evaluation_data):
    cached = cache_evaluation_datasets(evaluation_data, 1000000)
    assert cached['val'].cache is cached['test'].cache
    for split in ('val', 'test'):
        # A new shuffled loader uses the same sampler and global RNG draws.
        def read(dataset):
            torch.manual_seed(123)
            batches = list(torch.utils.data.DataLoader(
                dataset, batch_size=2, shuffle=True, num_workers=0))
            return batches, torch.get_rng_state()

        expected, expected_rng = read(evaluation_data[split])
        for _ in range(2):
            actual, actual_rng = read(cached[split])
            assert torch.equal(expected_rng, actual_rng)
            for (x1, y1), (x2, y2) in zip(expected, actual):
                assert torch.equal(x1, x2)
                assert torch.equal(y1, y2)
    assert cached['val'].cache.used_bytes > 0


def test_hits_skip_transform_and_splits_do_not_alias(evaluation_data, monkeypatch):
    evaluation_data['test'].X = evaluation_data['val'].X.flip(0)
    expected = {k: ds[0][0] for k, ds in evaluation_data.items()}
    assert not torch.equal(expected['val'], expected['test'])
    cached = cache_evaluation_datasets(evaluation_data, 1000000)
    original = WaveToTensor.__call__
    calls = []

    def counted(transform, sample):
        calls.append(transform)
        return original(transform, sample)

    monkeypatch.setattr(WaveToTensor, '__call__', counted)
    for _ in range(2):
        for split in ('val', 'test'):
            assert torch.equal(cached[split][0][0], expected[split])
    assert len(calls) == 2


def test_shared_cap_and_mutation_protection(evaluation_data):
    expected, _ = evaluation_data['val'][0]
    size = expected.numel() * expected.element_size()
    cached = cache_evaluation_datasets(evaluation_data, size)
    first, _ = cached['val'][0]
    first.zero_()
    second, _ = cached['val'][0]
    assert torch.equal(second, expected)
    second.zero_()
    assert torch.equal(cached['val'][0][0], expected)
    cached['test'][0]  # The shared budget is already full.
    cache = cached['val'].cache
    assert cache.used_bytes == size
    assert set(cache._features) == {('val', 0)}
    assert torch.equal(cached['test'][0][0], expected)
    assert cache.used_bytes == size


def test_disabled_and_invalid_settings(evaluation_data):
    assert cache_evaluation_datasets(evaluation_data, 0) is evaluation_data
    for invalid in (-1, 1.5, True, '1024'):
        with pytest.raises((TypeError, ValueError)):
            cache_evaluation_datasets(evaluation_data, invalid)
    cache = FeatureCache(1)
    cache.put('large', torch.ones(2))
    assert cache.used_bytes == 0
    assert cache.get('large') is None


@pytest.mark.parametrize('free, required, expected', [
    (8 * 2**30, 1000, 1000),
    (8 * 2**30, 4 * 2**30, 2 * 2**30),
    (2**30 + 100, 1000, 100),
    (2**30, 1000, 0),
    (0, 1000, 0),
])
def test_auto_budget_uses_free_memory_on_selected_gpu(
        monkeypatch, free, required, expected):
    calls = []

    def memory_info(device):
        calls.append(device)
        return free, 16 * 2**30

    monkeypatch.setattr(torch.cuda, 'mem_get_info', memory_info)
    device = torch.device('cuda:1')
    assert evaluation_cache._auto_budget(device, required) == expected
    assert calls == [device]
    assert evaluation_cache._auto_budget(torch.device('cpu'), required) == 0
    assert calls == [device]


@pytest.mark.parametrize('splits', [('val',), ('test',), ('val', 'test')])
def test_auto_sizes_lazily_for_present_splits(evaluation_data, monkeypatch, splits):
    calls = []

    def budget(device, required):
        calls.append((device, required))
        return required

    monkeypatch.setattr(evaluation_cache, '_auto_budget', budget)
    data = {split: evaluation_data[split] for split in splits}
    cached = cache_evaluation_datasets(data, 'auto')
    assert not calls
    cache = cached[splits[0]].cache
    if len(splits) == 2:
        assert cached[splits[1]].cache is cache
    feature, _ = cached[splits[0]][0]
    size = feature.numel() * feature.element_size()
    assert calls == [(feature.device, size * sum(map(len, data.values())))]
    assert cache.max_bytes == size * sum(map(len, data.values()))
    for split in splits:
        for index in range(len(data[split])):
            expected = data[split][index]
            for _ in range(2):
                actual = cached[split][index]
                assert torch.equal(actual[0], expected[0])
                assert torch.equal(actual[1], expected[1])
    assert len(calls) == 1
    assert cache.used_bytes == cache.max_bytes


def test_auto_on_cpu_disables_storage_and_preserves_numeric_budget(evaluation_data):
    cached = cache_evaluation_datasets(evaluation_data, 'auto')
    expected = evaluation_data['val'][0]
    for _ in range(2):
        actual = cached['val'][0]
        assert torch.equal(actual[0], expected[0])
        assert torch.equal(actual[1], expected[1])
    assert cached['val'].cache.used_bytes == 0
    assert cached['val'].cache.max_bytes == 0
    fixed = cache_evaluation_datasets(evaluation_data, 1234)
    assert fixed['val'].cache.max_bytes == 1234


def test_auto_releases_features_after_allocation_failure(evaluation_data, monkeypatch):
    monkeypatch.setattr(evaluation_cache, '_auto_budget', lambda device, size: size)
    cached = cache_evaluation_datasets(evaluation_data, 'auto')
    cached['val'][0]
    cache = cached['val'].cache
    assert cache.used_bytes > 0

    def fail_storage(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError('simulated allocation failure')

    monkeypatch.setattr(FeatureCache, 'put', fail_storage)
    actual = cached['test'][0]
    expected = evaluation_data['test'][0]
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])
    assert cache.used_bytes == cache.max_bytes == 0
    assert cache.get(('val', 0)) is None
    cached['val'][1]  # Subsequent reads still work with storage disabled.


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_auto_cuda_shared_cache_matches_uncached(evaluation_data):
    device = torch.device('cuda:0')
    if torch.cuda.mem_get_info(device)[0] < 2 * 2**30:
        pytest.skip('Less than 2 GiB of free CUDA memory')
    transform = Compose([WaveToTensor(12, 48000, device, 'logmel')])
    data = {
        split: audioDataset(ds.X, ds.y, transform=transform, device=device)
        for split, ds in evaluation_data.items()
    }
    cached = cache_evaluation_datasets(data, 'auto')
    for split, dataset in data.items():
        for index in range(len(dataset)):
            expected = dataset[index]
            for _ in range(2):
                actual = cached[split][index]
                assert actual[0].device == device
                assert torch.equal(actual[0], expected[0])
                assert torch.equal(actual[1], expected[1])
    cache = cached['val'].cache
    assert cache is cached['test'].cache
    assert cache.used_bytes == cache.max_bytes > 0


def test_reject_stochastic_or_reference_datasets(evaluation_data):
    dataset = evaluation_data['val']
    dataset.transform.transforms.append(lambda sample: sample)
    with pytest.raises(ValueError, match='deterministic'):
        cache_evaluation_datasets(evaluation_data, 1024)
    dataset.transform.transforms.pop()
    dataset.data_by_reference = True
    with pytest.raises(ValueError, match='in-memory'):
        cache_evaluation_datasets(evaluation_data, 1024)


def test_training_dataset_untouched(evaluation_data):
    train = AugmentingAudioDataset.__new__(AugmentingAudioDataset)
    evaluation_data['train'] = train
    cached = cache_evaluation_datasets(evaluation_data, 1024)
    assert cached['train'] is train
    with pytest.raises(IndexError):
        cached['val'][len(cached['val'])]


def test_no_random_draws_on_hits(evaluation_data):
    cached = cache_evaluation_datasets(evaluation_data, 1000000)['val']
    cached[0]
    random.seed(12)
    np.random.seed(12)
    torch.manual_seed(12)
    state = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    cached[0]
    assert random.getstate() == state[0]
    after = np.random.get_state()
    assert after[0] == state[1][0]
    assert np.array_equal(after[1], state[1][1])
    assert after[2:] == state[1][2:]
    assert torch.equal(torch.get_rng_state(), state[2])


def test_augment_runner_wires_only_evaluation_splits(monkeypatch, evaluation_data):
    folder = Path(__file__).resolve().parents[3] / 'runs' / 'augment'
    monkeypatch.syspath_prepend(str(folder))
    spec = importlib.util.spec_from_file_location('augment_runner', folder / 'run.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    data = evaluation_data['val']
    config = {
        'max_mel_len': 12, 'sampling_rate': 48000, 'device': torch.device('cpu'),
        'arch': {'feature_method': 'logmel'}, 'mono': True,
        'augmentations': {
            'spec_augmenter': True, 'random_mergev2': False,
            'AddGaussianNoise': False, 'gauss_max_amplitude': 0.015,
        },
    }

    def build():
        return runner.get_datasets(config, data.X, data.X, data.X,
                                   data.y, data.y, data.y)

    original = build()
    config['eval_feature_cache_max_bytes'] = 1000000
    cached = build()
    assert type(cached['train']) is type(original['train'])
    for split in ('val', 'test'):
        expected = original[split][0]
        assert torch.equal(cached[split][0][0], expected[0])
        assert torch.equal(cached[split][0][1], expected[1])
        assert torch.equal(cached[split][0][0], expected[0])
