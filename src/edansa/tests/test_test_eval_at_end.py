"""Test final-only evaluation through the actual Ignite trainer."""

from unittest.mock import Mock

import pandas as pd
import pytest
import torch
from ignite.metrics import Loss

from edansa import runargs, runutils


def test_test_schedule_cli():
    parser = runargs.get_parser()
    flag = '--test_eval_at_end_only'
    assert parser.parse_args([]).test_eval_at_end_only is None
    assert parser.parse_args([flag]).test_eval_at_end_only is True
    assert parser.parse_args([flag, 'false']).test_eval_at_end_only is False


def _run(tmp_path, options, with_test=True):
    config = dict(epochs=5, run_id='trial', checkpoint_every_Nth_epoch=5,
                  checkpoint_metric='val_loss', patience=-1)
    config.update(options)
    logger = Mock()
    logger.run.settings.mode = 'disabled'
    logger.run.resumed = False
    model = torch.nn.Linear(1, 1)
    # Constant validation loss triggers Ignite early stopping with patience=2.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    loss = torch.nn.MSELoss()
    batch = (torch.ones(2, 1), torch.zeros(2, 1))
    loaders = {'train': [batch], 'val': [batch]}
    if with_test:
        loaders['test'] = [batch]
    runutils.run(model, loaders, optimizer, loss, {'loss': Loss(loss)},
                 torch.device('cpu'), config, 'trial', checkpoints_dir=tmp_path,
                 wandb_logger_ins=logger, taxo_names=['label'])


@pytest.mark.parametrize('options,with_test,epochs,test_epochs', [
    ({}, True, 5, [1, 2, 3, 4, 5]),
    ({'test_eval_at_end_only': False}, True, 5, [1, 2, 3, 4, 5]),
    ({'test_eval_at_end_only': True}, True, 5, [5]),
    ({'test_eval_at_end_only': True, 'patience': 2}, True, 3, [3]),
    ({'test_eval_at_end_only': True}, False, 5, []),
    ({'test_eval_at_end_only': True, 'epochs': 1}, True, 1, [1]),
])
def test_test_schedule(tmp_path, options, with_test, epochs, test_epochs):
    _run(tmp_path, options, with_test)
    output = tmp_path / 'trial'
    assert len(list(output.glob('all_predictions_epoch_*.csv'))) == epochs
    for epoch in range(1, epochs + 1):
        path = output / f'all_predictions_epoch_{epoch}.csv'
        splits = pd.read_csv(path)['set'].tolist()
        assert splits.count('val') == splits.count('train') == 2
        assert splits.count('test') == (2 if epoch in test_epochs else 0)


def test_rejects_non_boolean(tmp_path):
    with pytest.raises(TypeError, match='test_eval_at_end_only'):
        _run(tmp_path, {'test_eval_at_end_only': 'false'})
