"""Tests for optional GPU-resident training waveforms."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def runner(monkeypatch):
    runner_dir = Path(__file__).resolve().parents[3] / 'runs' / 'augment'
    monkeypatch.syspath_prepend(str(runner_dir))
    spec = importlib.util.spec_from_file_location(
        'augment_training_runner', runner_dir / 'run.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def test_gpu_audio_is_disabled_by_default(runner):
    samples = [torch.ones(1, 8)]
    config = {'device': torch.device('cpu')}
    assert runner._preload_training_audio(samples, config) is samples
    assert samples[0].device.type == 'cpu'


@pytest.mark.parametrize('value', [1, 'true', None])
def test_gpu_audio_requires_boolean(runner, value):
    with pytest.raises(TypeError, match='train_audio_on_gpu'):
        runner._preload_training_audio(
            [torch.ones(1, 8)],
            {'device': torch.device('cpu'), 'train_audio_on_gpu': value})


def test_gpu_audio_rejects_cpu_and_disk_backed_data(runner):
    with pytest.raises(ValueError, match='CUDA'):
        runner._preload_training_audio(
            [torch.ones(1, 8)],
            {'device': torch.device('cpu'), 'train_audio_on_gpu': True})

    with pytest.raises(ValueError, match='dataset_in_memory'):
        runner._preload_training_audio(
            [torch.ones(1, 8)],
            {'device': torch.device('cuda:0'),
             'train_audio_on_gpu': True},
            data_by_reference=True)

    with pytest.raises(ValueError, match='RecordingsDataset'):
        runner._preload_training_audio(
            torch.utils.data.TensorDataset(torch.ones(1, 8)),
            {'device': torch.device('cuda:0'),
             'train_audio_on_gpu': True})


def test_preload_rejects_raw_recordings_before_loading(runner):
    with pytest.raises(ValueError, match='RecordingsDataset'):
        runner.get_datasets({'train_audio_on_gpu': True}, [], [], [], [], [], [])


def test_preload_oom_keeps_original_audio(runner, monkeypatch):
    def fail(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError('out of memory')

    samples = [torch.ones(1, 8)]
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch, 'as_tensor', fail)
    with pytest.raises(torch.cuda.OutOfMemoryError, match='train_audio_on_gpu'):
        runner._preload_training_audio(
            samples, {'device': torch.device('cuda'), 'train_audio_on_gpu': True})
    assert samples[0].device.type == 'cpu'


def test_gpu_audio_cli_parsing(runner):
    parser = runner.runargs.get_parser()
    assert parser.parse_args([]).train_audio_on_gpu is None
    assert parser.parse_args(['--train_audio_on_gpu']).train_audio_on_gpu is True
    assert parser.parse_args(
        ['--train_audio_on_gpu', 'false']).train_audio_on_gpu is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_gpu_audio_preserves_float32_samples_and_dataset_reads(runner):
    originals = [
        torch.arange(16, dtype=torch.float32).reshape(1, 16),
        np.arange(16, dtype=np.float32).reshape(1, 16),
    ]
    expected = [torch.as_tensor(sample).clone() for sample in originals]
    config = {'device': torch.device('cuda:0'), 'train_audio_on_gpu': True}
    moved = runner._preload_training_audio(originals, config)

    assert moved is not originals
    assert originals[0].device.type == 'cpu'
    assert all(sample.device == config['device'] for sample in moved)
    assert all(torch.equal(sample.cpu(), target)
               for sample, target in zip(moved, expected))

    dataset = runner.datasets.AugmentingAudioDataset(
        moved,
        torch.zeros(2, 1, device=config['device']),
        transform=None,
        data_by_reference=False,
        device=config['device'],
        xdtype=torch.float32,
        mono=True,
    )
    assert torch.equal(dataset.get_x(0).cpu(), expected[0])
    assert torch.equal(dataset.get_x(1).cpu(), expected[1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_preload_is_train_only_and_preserves_augmentation(runner):
    import random

    config = dict(runner.runconfigs.default_config, device=torch.device('cuda:0'))
    x = torch.randn(4, 1, 480000)
    y = torch.zeros(4, config['category_count'])
    y[:, 0] = 1
    y[0, -1] = 1

    def make(enabled):
        return runner.get_datasets(dict(config, train_audio_on_gpu=enabled),
                                   x, x, x, y, y, y, non_associative_labels=[8])

    cpu_source, gpu_source = make(False), make(True)
    assert gpu_source['train'].X.is_cuda
    assert gpu_source['val'].X is gpu_source['test'].X is x

    def sample(ds):
        random.seed(42)
        torch.manual_seed(42)
        return [ds['train'][i] for i in range(len(x))]

    state = random.getstate()
    try:
        with torch.random.fork_rng():
            for a, b in zip(sample(cpu_source), sample(gpu_source)):
                assert torch.equal(a[0], b[0])
                assert torch.equal(a[1], b[1])
    finally:
        random.setstate(state)
    assert torch.equal(gpu_source['train'].X.cpu(), x)
