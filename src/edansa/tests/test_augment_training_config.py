"""Regression test for the default augment training configuration."""

import importlib.util
from pathlib import Path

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


def test_default_config_builds_mono_training_dataset(runner, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    config = runner.runutils.setup(dict(runner.runconfigs.default_config,
                                       debug=False, wandb_mode='disabled'))
    assert config['run_id']
    assert config['device'] == torch.device('cpu')
    # Simulate W&B's serialized values and a sweep override.
    logged = dict(config, device='cpu', audio_dtype='torch.float32', batch_size=2)
    config = runner._training_config(logged)
    assert config['device'] == torch.device('cpu')
    assert config['audio_dtype'] == torch.float32
    assert config['batch_size'] == 2
    assert logged['audio_dtype'] == 'torch.float32'
    waves = torch.zeros(2, 1, 48000 * 10)
    labels = torch.zeros(2, config['category_count'])
    datasets = runner.get_datasets(config, waves, waves, waves, labels, labels,
                                  labels, audio_dtype=config['audio_dtype'])

    assert config['mono'] is True
    assert datasets['train'].mono is True
    assert len(datasets['train']) == 2


def test_resume_keeps_run_id_and_typed_settings(runner, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    config = dict(runner.runconfigs.default_config, debug=False,
                  run_id_2resume='resume42', checkpointfile_2resume='model.pt')
    restored = runner._training_config(runner.runutils.setup(config))
    assert restored['run_id'] == 'resume42'
    assert restored['device'] == torch.device('cpu')
    assert restored['audio_dtype'] == torch.float32


def test_invalid_serialized_dtype_is_rejected(runner):
    with pytest.raises(ValueError, match='Invalid audio_dtype'):
        runner._training_config({'device': 'cpu', 'audio_dtype': 'torch.zeros'})


def test_spec_augment_probability_only_affects_training(runner):
    config = dict(runner.runconfigs.default_config, device=torch.device('cpu'))
    assert config['spec_augment_probability'] == 1.0
    config['spec_augment_probability'] = 0.375
    train, evaluate, _ = runner.get_transforms(config)
    mask = train.transforms[-1]
    assert isinstance(mask, runner.modelarchs.SpecAugmentation)
    assert mask.probability == 0.375
    assert (mask.freq_dropper.dim, mask.freq_dropper.drop_width) == (1, 8)
    assert (mask.time_dropper.dim, mask.time_dropper.drop_width) == (2, 64)
    assert train.transforms[:-1] == evaluate.transforms

    config['augmentations'] = dict(config['augmentations'], spec_augmenter=False)
    train, evaluate, _ = runner.get_transforms(config)
    assert train.transforms == evaluate.transforms
