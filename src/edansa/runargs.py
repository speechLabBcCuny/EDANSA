""" command line args for running experiments
"""

import argparse
import math


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def probability(v):
    """Parse a finite probability in the inclusive range [0, 1]."""
    try:
        value = float(v)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            'probability must be a number between 0 and 1') from exc
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(
            'probability must be finite and between 0 and 1')
    return value


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--debug',
        help=
        'runs a debug run with a small number of epochs and a small number of samples',
        action='store_true')
    parser.add_argument('--project_name', type=str, help='project name')
    parser.add_argument('--dataset_name_v', type=str, help='dataset name')
    parser.add_argument('--batch_size', type=int, help='batch size')
    parser.add_argument('--epochs', type=int, help='number of epochs')
    parser.add_argument(
        '--spec_augment_probability',
        type=probability,
        help=('probability of applying both SpecAugment masks per training '
              'sample (default: 1.0)'))
    parser.add_argument(
        '--training_precision',
        choices=['fp32', 'bf16'],
        help='training forward precision (default: fp32)')
    parser.add_argument(
        '--train_eval_every_n_epochs',
        type=int,
        help='evaluate the training set every Nth epoch (default: 1)')
    parser.add_argument('--patience',
                        type=int,
                        help='patience for early stopping')
    parser.add_argument('--learning_rate', type=float, help='learning rate')
    parser.add_argument('--device', type=int, help='device')
    parser.add_argument('--run_id_2resume', type=str, help='run id to resume')
    parser.add_argument('--checkpointfile_2resume',
                        type=str,
                        help='checkpoint file to resume')
    parser.add_argument('--checkpoint_every_Nth_epoch',
                        type=int,
                        help='checkpoint every Nth epoch')
    parser.add_argument(
        '--test_eval_at_end_only',
        nargs='?',
        const=True,
        type=str2bool,
        default=None,
        help=('evaluate test only on final weights. This changes evaluation '
              'timing and may change random-number consumption'))
    parser.add_argument('--weight_decay', type=float, help='weight decay')
    parser.add_argument('--run-name', type=str, help='Name of the WandB run')
    parser.add_argument('--dataset_csv_path', type=str, help='dataset csv path')
    parser.add_argument('--dataset_in_memory',
                        type=str2bool,
                        help='dataset in memory',
                        default=None)
    parser.add_argument(
        '--train_audio_on_gpu',
        nargs='?',
        const=True,
        type=str2bool,
        default=None,
        help=('preload in-memory training waveforms on the configured CUDA '
              'device (default: false)'))
    parser.add_argument('--wandb_mode',
                        type=str,
                        help='wandb mode',
                        default=None,
                        choices=['online', 'offline', 'disabled'])

    return parser
