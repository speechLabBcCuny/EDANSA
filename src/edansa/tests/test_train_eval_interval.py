"""Schedule only the additional pass over the training set."""

from unittest.mock import Mock

import pandas as pd
import pytest
import torch
from ignite.metrics import Loss

from edansa import runargs, runutils


@pytest.mark.parametrize('interval', [0, -1, 1.5, True, False, '2', None])
def test_invalid_train_interval(interval):
    with pytest.raises(ValueError, match='positive integer'):
        runutils._train_eval_every_n_epochs(
            {'train_eval_every_n_epochs': interval})


def test_train_interval_cli():
    parser = runargs.get_parser()
    assert parser.parse_args([]).train_eval_every_n_epochs is None
    assert parser.parse_args(
        ['--train_eval_every_n_epochs', '5']).train_eval_every_n_epochs == 5


@pytest.mark.parametrize('options,expected', [
    ({}, [1, 2, 3, 4, 5]),
    ({'train_eval_every_n_epochs': 1}, [1, 2, 3, 4, 5]),
    ({'train_eval_every_n_epochs': 2}, [2, 4]),
    ({'train_eval_every_n_epochs': 10}, []),
    ({'RecordingsDataset': {'active': True}}, []),
])
def test_train_schedule(tmp_path, options, expected):
    config = dict(epochs=5, run_id='trial', checkpoint_every_Nth_epoch=5,
                  checkpoint_metric='val_loss', patience=-1, **options)
    logger = Mock()
    logger.run.settings.mode = 'disabled'
    logger.run.resumed = False
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loss = torch.nn.MSELoss()
    batch = (torch.ones(2, 1), torch.zeros(2, 1))
    loaders = {name: [batch] for name in ('train', 'val', 'test')}
    runutils.run(model, loaders, optimizer, loss, {'loss': Loss(loss)},
                 torch.device('cpu'), config, 'trial', checkpoints_dir=tmp_path,
                 wandb_logger_ins=logger, taxo_names=['label'])

    # A skipped epoch must not re-export a previous evaluator's predictions.
    for epoch in range(1, 6):
        path = tmp_path / 'trial' / f'all_predictions_epoch_{epoch}.csv'
        splits = pd.read_csv(path)['set'].tolist()
        assert splits.count('val') == splits.count('test') == 2
        assert splits.count('train') == (2 if epoch in expected else 0)
