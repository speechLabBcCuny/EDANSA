"""Tests for the optional CUDA BF16 training forward pass."""

from unittest.mock import Mock

import pytest
import torch
from ignite.metrics import Loss

from edansa import runargs, runutils


def test_fp32_is_the_default_and_cli_can_select_bf16():
    assert runutils._training_precision({}, torch.device('cpu')) == 'fp32'
    args = runargs.get_parser().parse_args(['--training_precision', 'bf16'])
    assert args.training_precision == 'bf16'


@pytest.mark.parametrize('precision', ['float32', 'fp16', '', None, True])
def test_unknown_training_precision_is_rejected(precision):
    with pytest.raises(ValueError, match='training_precision'):
        runutils._training_precision({'training_precision': precision},
                                     torch.device('cpu'))


def test_bf16_requires_cuda():
    with pytest.raises(ValueError, match='CUDA'):
        runutils._training_precision({'training_precision': 'bf16'},
                                     torch.device('cpu'))


@pytest.mark.parametrize('precision', ['fp32', 'bf16'])
def test_trainer_precision_and_fp32_evaluation(tmp_path, precision):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if precision == 'bf16':
        if device.type != 'cuda' or not torch.cuda.is_bf16_supported(
                including_emulation=False):
            pytest.skip('native CUDA BF16 is unavailable')

    model = torch.nn.Linear(3, 1).to(device)
    forwards = []
    model.register_forward_hook(
        lambda module, inputs, output: forwards.append(
            (module.training, output.dtype)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    criterion = torch.nn.BCEWithLogitsLoss()
    loss_dtypes = []
    criterion.register_forward_pre_hook(
        lambda module, inputs: loss_dtypes.append(inputs[0].dtype))
    batch = (torch.ones(8, 3, device=device), torch.ones(8, 1, device=device))
    before = model.weight.detach().clone()
    logger = Mock()
    logger.run.settings.mode = 'disabled'
    logger.run.resumed = False
    config = dict(training_precision=precision, run_id='trial', epochs=1,
                  checkpoint_every_Nth_epoch=1, checkpoint_metric='val_loss',
                  patience=-1)
    loaders = {key: [batch] for key in ('train', 'val', 'test')}
    runutils.run(model, loaders, optimizer, criterion, {'loss': Loss(criterion)},
                 device, config, 'trial', checkpoints_dir=tmp_path,
                 wandb_logger_ins=logger, taxo_names=['label'])

    dtype = torch.bfloat16 if precision == 'bf16' else torch.float32
    assert forwards == [(True, dtype)] + [(False, torch.float32)] * 3
    assert loss_dtypes == [torch.float32] * 4
    assert model.weight.dtype == torch.float32
    assert not torch.equal(before, model.weight.detach())
    assert optimizer.state[model.weight]['exp_avg'].dtype == torch.float32
